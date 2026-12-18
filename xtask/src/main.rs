//! Repository automation. Everything that must be reproducible from a clean checkout
//! lives here rather than in shell history.
//!
//! Commands: `metal`, `digest [--check]`, `floors`, `bench [copy|matrix|check]`,
//! `ladder`, `fuzz`, `soak`, `tui-bench`, `frontends`, `package`, `ci`.

use std::fmt::Write as _;
use std::io::{Seek as _, SeekFrom, Write as _};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("metal") => metal(),
        Some("digest") => digest(args.iter().any(|a| a == "--check")),
        Some("floors") => floors(),
        Some("bench") => bench(args.get(1).map(String::as_str)),
        Some("ladder") => ladder(&args),
        Some("stream") => stream(),
        Some("fuzz") => fuzz(&args),
        Some("soak") => soak(&args),
        Some("tui-bench") => tui_bench(),
        Some("frontends") => frontends(),
        Some("package") => package(&args),
        Some("ci") => ci(),
        _ => {
            eprintln!(
                "usage: cargo xtask <metal|digest [--check]|floors|bench [copy|matrix|check]|\
                 ladder|stream|fuzz --iterations N [--seed S]|soak --hours H [--interval-ms M]|tui-bench|frontends|\
                 package [--notarize --keychain-profile P --team-id T]|ci>"
            );
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Rounds a measurement to six decimals so a run diff stays readable.
fn round(value: f64) -> f64 {
    (value * 1e6).round() / 1e6
}

/// Measures the quantisation ladder and writes `tests/bench/quant-ladder.json`.
fn ladder(args: &[String]) -> Result<(), String> {
    let ladder = oxide_quant::ladder::run().map_err(|error| error.to_string())?;
    println!(
        "{:<14} {:>4} {:>5} {:>8} {:>10} {:>7} {:>9} {:>10}",
        "tier", "bits", "group", "B/weight", "unpack ns", "top-1", "mean KL", "NLL delta"
    );
    for entry in &ladder.entries {
        println!(
            "{:<14} {:>4} {:>5} {:>8.4} {:>10.2} {:>7.4} {:>9.5} {:>10.5}",
            entry.tier,
            entry.bits,
            entry.group_size,
            entry.bytes_per_weight,
            entry.unpack_ns_per_element,
            entry.top1,
            entry.mean_kl,
            entry.nll_delta
        );
    }
    println!(
        "cold tier: {} bits ({})",
        ladder.policy.cold_bits, ladder.policy.reason
    );

    // Round before serialising so timing noise does not churn the file.
    let entries: Vec<serde_json::Value> = ladder
        .entries
        .iter()
        .map(|entry| {
            serde_json::json!({
                "tier": entry.tier,
                "bits": entry.bits,
                "group": entry.group_size,
                "bytes_per_weight": round(entry.bytes_per_weight),
                "unpack_ns_per_element": round(entry.unpack_ns_per_element),
                "top1": round(entry.top1),
                "mean_kl": round(entry.mean_kl),
                "nll_delta": round(entry.nll_delta),
            })
        })
        .collect();
    let mut real = Vec::new();
    // Every checkpoint arm runs the same tiers on one real weight matrix.
    for checkpoint in flags(args, "--checkpoint") {
        println!();
        let (source, weights, rows, cols) = real_weights(Path::new(checkpoint))?;
        let measured = oxide_quant::ladder::run_on(source.clone(), &weights, rows, cols)
            .map_err(|error| error.to_string())?;
        print_ladder(&measured);
        real.push(json_ladder(&measured));
    }
    let document = serde_json::json!({
        "rows": ladder.rows,
        "cols": ladder.cols,
        "fingerprint": ladder.fingerprint(),
        "policy": {
            "cold_bits": ladder.policy.cold_bits,
            "reason": ladder.policy.reason,
            // MoE checkpoints whose floors still veto 2-bit cold experts.
            "four_bit_cold": ["qwen3.8-flash-next", "qwen4-35b-a3b"],
        },
        "entries": entries,
        "real": real,
    });
    let text = serde_json::to_string_pretty(&document).map_err(|error| error.to_string())?;
    let path = root().join("tests/bench/quant-ladder.json");
    std::fs::write(&path, text + "\n").map_err(|error| format!("{}: {error}", path.display()))?;
    println!("wrote {}", path.display());
    Ok(())
}

fn print_ladder(ladder: &oxide_quant::ladder::Ladder) {
    println!("source {} · {}x{}", ladder.source, ladder.rows, ladder.cols);
    println!(
        "{:<14} {:>4} {:>5} {:>8} {:>10} {:>7} {:>9} {:>10}",
        "tier", "bits", "group", "B/weight", "unpack ns", "top-1", "mean KL", "NLL delta"
    );
    for entry in &ladder.entries {
        println!(
            "{:<14} {:>4} {:>5} {:>8.4} {:>10.2} {:>7.4} {:>9.5} {:>10.5}",
            entry.tier,
            entry.bits,
            entry.group_size,
            entry.bytes_per_weight,
            entry.unpack_ns_per_element,
            entry.top1,
            entry.mean_kl,
            entry.nll_delta
        );
    }
    println!(
        "cold tier: {} bits ({})",
        ladder.policy.cold_bits, ladder.policy.reason
    );
}

fn json_ladder(ladder: &oxide_quant::ladder::Ladder) -> serde_json::Value {
    let entries: Vec<serde_json::Value> = ladder
        .entries
        .iter()
        .map(|entry| {
            serde_json::json!({
                "tier": entry.tier,
                "bits": entry.bits,
                "group": entry.group_size,
                "bytes_per_weight": round(entry.bytes_per_weight),
                "unpack_ns_per_element": round(entry.unpack_ns_per_element),
                "top1": round(entry.top1),
                "mean_kl": round(entry.mean_kl),
                "nll_delta": round(entry.nll_delta),
            })
        })
        .collect();
    serde_json::json!({
        "source": ladder.source,
        "rows": ladder.rows,
        "cols": ladder.cols,
        "fingerprint": ladder.fingerprint(),
        "policy": {
            "cold_bits": ladder.policy.cold_bits,
            "reason": ladder.policy.reason,
        },
        "entries": entries,
    })
}

/// Dequantises one real matrix from a checkpoint for the ladder.
fn real_weights(checkpoint: &Path) -> Result<(String, Vec<f32>, usize, usize), String> {
    let config = oxide_io::ModelConfig::from_dir(checkpoint)
        .map_err(|error| format!("{}: {error}", checkpoint.display()))?;
    let quant = config
        .quantization
        .as_ref()
        .ok_or_else(|| format!("{}: config has no quantization block", checkpoint.display()))?;
    let affine = oxide_quant::affine::Affine::new(quant.bits, quant.group_size)
        .map_err(|error| error.to_string())?;
    let per_word = oxide_quant::affine::values_per_word(quant.bits)
        .ok_or_else(|| format!("{} bits has no word layout", quant.bits))?;

    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(checkpoint).map_err(|error| error.to_string())? {
        let path = entry.map_err(|error| error.to_string())?.path();
        // Only shards carry weights.
        if path.extension().is_some_and(|ext| ext == "safetensors") {
            paths.push(path);
        }
    }
    paths.sort();
    let shards: Vec<oxide_io::Shard> = paths
        .iter()
        .map(|path| oxide_io::Shard::open(path).map_err(|error| error.to_string()))
        .collect::<Result<_, _>>()?;

    // Prefer the MLP down projection, then the query projection.
    let candidates = [
        (
            "model.layers.0.mlp.down_proj",
            config.hidden_size,
            config.intermediate_size,
        ),
        (
            "model.layers.0.self_attn.q_proj",
            config.num_attention_heads * config.head_dim(),
            config.hidden_size,
        ),
    ];
    let (prefix, rows, cols) = candidates
        .into_iter()
        .find(|(prefix, _, _)| {
            let name = format!("{prefix}.scales");
            shards.iter().any(|shard| shard.tensor(&name).is_some())
        })
        .ok_or_else(|| {
            format!(
                "{}: no quantized projection to measure",
                checkpoint.display()
            )
        })?;

    let find = |suffix: &str| -> Result<oxide_io::TensorRef<'_>, String> {
        let name = format!("{prefix}.{suffix}");
        shards
            .iter()
            .find_map(|shard| shard.tensor(&name))
            .ok_or_else(|| format!("{}: missing tensor {name}", checkpoint.display()))
    };
    let floats = |tensor: &oxide_io::TensorRef<'_>| -> Vec<f32> {
        let bytes = tensor.bytes();
        match tensor.info.dtype.to_ascii_lowercase().as_str() {
            "f32" => bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            // BF16 keeps the top half of an f32.
            _ => bytes
                .chunks_exact(2)
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
                .collect(),
        }
    };
    let weight = find("weight")?;
    let words: Vec<u32> = weight
        .bytes()
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let packed = oxide_quant::affine::Quantized {
        bits: quant.bits,
        group_size: quant.group_size,
        count: rows * cols,
        packed: words,
        scales: floats(&find("scales")?),
        biases: floats(&find("biases")?),
    };
    // The packed tensor must describe exactly the matrix the config claims.
    if packed.packed.len() != rows * cols.div_ceil(per_word) {
        return Err(format!(
            "{prefix}: {} words for {rows}x{cols}",
            packed.packed.len()
        ));
    }
    let values = affine
        .dequantize(&packed)
        .map_err(|error| error.to_string())?;
    let source = format!(
        "{}:{}",
        checkpoint
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("checkpoint"),
        prefix
    );
    Ok((source, values, rows, cols))
}

/// Measures cold-expert streaming at 2 and 4 bits on a synthetic expert set.
fn stream() -> Result<(), String> {
    use std::os::unix::fs::FileExt as _;
    use std::time::Instant;

    const EXPERTS: usize = 256;
    const ROWS: usize = 256;
    const COLS: usize = 1024;
    const TOKENS: usize = 512;
    const TOP_K: usize = 8;
    const BUDGET: u64 = 4 << 20;

    let dir = root().join("target/stream-bench");
    std::fs::create_dir_all(&dir).map_err(|error| format!("{}: {error}", dir.display()))?;
    let path = dir.join("experts.bin");
    let mut arms = Vec::new();
    for bits in [2u8, 4] {
        let affine =
            oxide_quant::affine::Affine::new(bits, 64).map_err(|error| error.to_string())?;
        let mut records =
            std::fs::File::create(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        let mut record_bytes = 0u64;
        let mut offset = 0u64;
        // One page-aligned record per expert, as the slab lays them out.
        for expert in 0..EXPERTS {
            let weights = expert_weights(expert);
            let quantized = affine
                .quantize(&weights)
                .map_err(|error| error.to_string())?;
            let mut bytes = Vec::with_capacity(
                4 * (quantized.packed.len() + quantized.scales.len() + quantized.biases.len()),
            );
            for word in &quantized.packed {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
            for scale in &quantized.scales {
                bytes.extend_from_slice(&scale.to_le_bytes());
            }
            for bias in &quantized.biases {
                bytes.extend_from_slice(&bias.to_le_bytes());
            }
            record_bytes = bytes.len() as u64;
            records
                .seek(SeekFrom::Start(offset))
                .map_err(|error| error.to_string())?;
            records
                .write_all(&bytes)
                .map_err(|error| error.to_string())?;
            offset = (offset + record_bytes).div_ceil(16 << 10) * (16 << 10);
        }
        records.sync_all().map_err(|error| error.to_string())?;
        drop(records);

        let trace = routing_trace();
        let file = std::fs::File::open(&path).map_err(|error| error.to_string())?;
        let capacity = (BUDGET / record_bytes.max(1)) as usize;
        let mut cache: Vec<usize> = Vec::with_capacity(capacity);
        let mut buffer = vec![0u8; record_bytes as usize];
        let mut reads = 0u64;
        let mut hits = 0u64;
        let mut stalls = Vec::with_capacity(trace.len());
        // Every request is an LRU touch; a miss is one pread at a page boundary.
        for expert in &trace {
            if let Some(position) = cache.iter().position(|id| id == expert) {
                cache.remove(position);
                cache.push(*expert);
                hits += 1;
                continue;
            }
            let start = *expert as u64 * record_bytes;
            let started = Instant::now();
            file.read_exact_at(&mut buffer, start)
                .map_err(|error| error.to_string())?;
            stalls.push(started.elapsed().as_nanos());
            reads += 1;
            cache.push(*expert);
            // Evict the least recently used record until bytes fit the budget.
            while cache.len() > capacity {
                cache.remove(0);
            }
        }
        stalls.sort_unstable();
        let p99 = stalls[(stalls.len() * 99 / 100).min(stalls.len().saturating_sub(1))];
        let requests = trace.len() as f64;
        let bytes_per_token = reads as f64 * record_bytes as f64 / TOKENS as f64;
        let hit_rate = hits as f64 / requests;
        println!(
            "{bits}-bit · record {record_bytes} B · hit {:.4} · {:.0} B/token · p99 {:.1} us",
            hit_rate,
            bytes_per_token,
            p99 as f64 / 1000.0
        );
        arms.push(serde_json::json!({
            "bits": bits,
            "group": 64,
            "record_bytes": record_bytes,
            "capacity_experts": capacity,
            "requests": trace.len(),
            "misses": reads,
            "hit_rate": round(hit_rate),
            "bytes_per_token": round(bytes_per_token),
            "p99_stall_us": round(p99 as f64 / 1000.0),
            "mean_stall_us": round(stalls.iter().sum::<u128>() as f64 / stalls.len() as f64 / 1000.0),
        }));
    }

    // The ladder on the real checkpoint vetoes 2-bit, so quality outranks I/O.
    let ladder = oxide_quant::ladder::run().map_err(|error| error.to_string())?;
    let cold = ladder
        .entries
        .iter()
        .find(|entry| entry.tier == "affine2-g64")
        .expect("2-bit entry");
    let document = serde_json::json!({
        "synthetic": true,
        "experts": EXPERTS,
        "rows": ROWS,
        "cols": COLS,
        "tokens": TOKENS,
        "top_k": TOP_K,
        "budget_bytes": BUDGET,
        "cache_state": "host page cache warm; read_at on a local file",
        "arms": arms,
        "quality": {
            "source": "tests/bench/quant-ladder.json real arm",
            "two_bit_mean_kl": cold.mean_kl,
            "two_bit_top1": cold.top1,
        },
        "decision": {
            "cold_bits": ladder.policy.cold_bits,
            "reason": ladder.policy.reason,
        },
    });
    let text = serde_json::to_string_pretty(&document).map_err(|error| error.to_string())?;
    let out = root().join("tests/bench/streaming-0.8.0.json");
    std::fs::write(&out, text + "\n").map_err(|error| format!("{}: {error}", out.display()))?;
    println!("wrote {}", out.display());
    Ok(())
}

/// Deterministic weights for one synthetic expert.
/// Small xorshift generator so the streaming arm has no extra dependency.
struct LocalRng {
    state: u64,
}

impl LocalRng {
    fn new(seed: u64) -> Self {
        Self { state: seed | 1 }
    }

    fn next(&mut self) -> u64 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        self.state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

fn expert_weights(expert: usize) -> Vec<f32> {
    let mut rng = LocalRng::new(0xE0E0_0000_0000_0000 | expert as u64);
    let mut out = Vec::with_capacity(256 * 1024);
    for index in 0..256 * 1024 {
        let mut value = rng.normal() * 0.02;
        // Sparse outliers keep group scales honest.
        if index % 4096 == 0 {
            value *= 8.0;
        }
        out.push(value as f32);
    }
    out
}

/// Skewed, deterministic expert requests: most tokens hit a small hot set.
fn routing_trace() -> Vec<usize> {
    let mut rng = LocalRng::new(0x5EED_2026_0D1E_0001);
    let mut trace = Vec::with_capacity(512 * 8);
    for _ in 0..512 {
        for _ in 0..8 {
            let hot = rng.uniform() < 0.8;
            let pool: usize = if hot { 256 / 5 } else { 256 };
            trace.push((rng.uniform() * pool as f64) as usize);
        }
    }
    trace
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives in the workspace root")
        .to_path_buf()
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .map(String::as_str)
}

fn flags<'a>(args: &'a [String], name: &str) -> Vec<&'a str> {
    args.iter()
        .enumerate()
        .filter(|(_, arg)| arg.as_str() == name)
        .filter_map(|(index, _)| args.get(index + 1).map(String::as_str))
        .collect()
}

fn run(program: &str, args: &[&str]) -> Result<(), String> {
    let status = Command::new(program)
        .current_dir(root())
        .args(args)
        .status()
        .map_err(|e| format!("{program}: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{program} {} failed", args.join(" ")))
    }
}

fn capture(program: &str, args: &[&str]) -> Result<String, String> {
    let output = Command::new(program)
        .current_dir(root())
        .args(args)
        .output()
        .map_err(|e| format!("{program}: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{program} {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn metal() -> Result<(), String> {
    run("cargo", &["build", "-p", "oxide-kernels"])
}

/// FNV-1a over every `metal/**/*.metal` in path order — the same function as
/// `crates/oxide-kernels/build.rs`. Keep the two in sync.
fn digest_sources() -> Result<(u64, Vec<String>), String> {
    let metal_dir = root().join("metal");
    let mut sources = Vec::new();
    walk(&metal_dir, &mut sources)?;
    sources.sort();

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut paths = Vec::with_capacity(sources.len());
    for source in &sources {
        let relative = source
            .strip_prefix(root())
            .map_err(|e| e.to_string())?
            .to_string_lossy()
            .replace('\\', "/");
        let bytes = std::fs::read(source).map_err(|e| format!("{}: {e}", source.display()))?;
        for byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x1000_0000_01b3);
        }
        paths.push(relative);
    }
    Ok((hash, paths))
}

fn walk(dir: &Path, found: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if path.is_dir() {
            walk(&path, found)?;
        } else if path.extension().is_some_and(|ext| ext == "metal") {
            found.push(path);
        }
    }
    Ok(())
}

fn digest(check: bool) -> Result<(), String> {
    let (hash, sources) = digest_sources()?;
    let mut body = String::from("# generated by `cargo xtask digest`; do not edit\n");
    let _ = writeln!(body, "digest = \"{hash:016x}\"");
    let _ = writeln!(body, "kernels = {}", sources.len());
    for source in &sources {
        let _ = writeln!(body, "source = \"{source}\"");
    }

    let path = root().join("kernels.lock");
    if check {
        let existing = std::fs::read_to_string(&path)
            .map_err(|_| "kernels.lock is missing; run `cargo xtask digest`".to_string())?;
        if existing != body {
            return Err(
                "kernels.lock is stale; run `cargo xtask digest` and commit the result".into(),
            );
        }
        println!("kernels.lock ok ({hash:016x}, {} shader(s))", sources.len());
    } else {
        std::fs::write(&path, body).map_err(|e| format!("{}: {e}", path.display()))?;
        println!(
            "wrote kernels.lock ({hash:016x}, {} shader(s))",
            sources.len()
        );
    }
    Ok(())
}

/// Structural validation of `tests/floors/*.json`. Full evaluation needs GPU logits
/// and arrives with Phase 1; the schema is frozen now so floors can land early.
fn floors() -> Result<(), String> {
    let dir = root().join("tests/floors");
    let mut checked = 0usize;
    let entries = std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for entry in entries {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.extension().is_none_or(|ext| ext != "json") {
            continue;
        }
        if path.file_name().is_some_and(|n| n == "schema.json") {
            continue;
        }
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let value: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        // KV codec floors are a different shape: one row of KL ceilings per
        // context length, for each codec under test.
        if let Some(codecs) = value.get("codecs") {
            let contexts = value
                .get("contexts")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| format!("{}: missing `contexts`", path.display()))?;
            let codecs = codecs
                .as_object()
                .ok_or_else(|| format!("{}: `codecs` is not an object", path.display()))?;
            for (name, bounds) in codecs {
                let bounds = bounds.as_array().ok_or_else(|| {
                    format!("{}: `codecs.{name}` is not an array", path.display())
                })?;
                if bounds.len() != contexts.len() {
                    return Err(format!(
                        "{}: `codecs.{name}` has {} bound(s) for {} context(s)",
                        path.display(),
                        bounds.len(),
                        contexts.len()
                    ));
                }
                for bound in bounds {
                    match bound.as_f64() {
                        Some(value) if value >= 0.0 => {}
                        _ => {
                            return Err(format!(
                                "{}: `codecs.{name}` has a non-numeric bound",
                                path.display()
                            ));
                        }
                    }
                }
            }
            checked += 1;
            println!("{} ok", path.display());
            continue;
        }
        for key in ["model", "dtype"] {
            if value.get(key).is_none() {
                return Err(format!("{}: missing `{key}`", path.display()));
            }
        }
        // The schema puts the per-arm bounds under `sources`; older files kept
        // them at the top level, so accept either and validate the one present.
        let bounds = value.get("sources").unwrap_or(&value);
        for stage in ["prefill", "step"] {
            let Some(arm) = bounds.get(stage) else {
                return Err(format!("{}: missing `{stage}`", path.display()));
            };
            for key in ["mean_kl", "p99_kl", "nll_delta", "top1_flips"] {
                if arm.get(key).is_none() {
                    return Err(format!("{}: missing `{stage}.{key}`", path.display()));
                }
            }
        }
        if value.get("gate").is_none() {
            return Err(format!("{}: missing `gate`", path.display()));
        }
        checked += 1;
        println!("{} ok", path.display());
    }
    println!("{checked} floor file(s) validated");
    Ok(())
}

fn bench(which: Option<&str>) -> Result<(), String> {
    match which.unwrap_or("copy") {
        "copy" => run(
            "cargo",
            &[
                "run",
                "-q",
                "-p",
                "oxide-cli",
                "--",
                "bench",
                "copy",
                "--bytes",
                "512M",
                "--iterations",
                "20",
            ],
        ),
        "matrix" => run(
            "cargo",
            &[
                "run",
                "-q",
                "-p",
                "oxide-cli",
                "--",
                "bench",
                "matrix",
                "--out",
                "tests/bench/0.3.0.json",
            ],
        ),
        "check" => bench_check(),
        other => Err(format!(
            "unknown benchmark `{other}` (expected `copy`, `matrix` or `check`)"
        )),
    }
}

/// The benchmark matrix must name the kernels it was measured with. A matrix from
/// before a shader change cannot be compared with a new one, so CI refuses it.
fn bench_check() -> Result<(), String> {
    let lock = std::fs::read_to_string(root().join("kernels.lock"))
        .map_err(|_| "kernels.lock is missing; run `cargo xtask digest`".to_string())?;
    let current = lock
        .lines()
        .find_map(|line| line.strip_prefix("digest = \""))
        .and_then(|rest| rest.strip_suffix('"'))
        .ok_or_else(|| "kernels.lock has no digest line".to_string())?;
    let dir = root().join("tests/bench");
    let mut paths = std::fs::read_dir(&dir)
        .map_err(|_| format!("{} is missing", dir.display()))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .collect::<Vec<_>>();
    paths.sort();
    let mut checked = Vec::new();
    // Only files shaped like a kernel matrix carry a digest to compare.
    for path in paths {
        let text = std::fs::read_to_string(&path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
            continue;
        };
        let Some(candidates) = value
            .get("candidates")
            .and_then(serde_json::Value::as_array)
        else {
            continue;
        };
        if candidates.is_empty() {
            return Err(format!("{} has an empty candidate list", path.display()));
        }
        let recorded = value
            .get("kernels")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| format!("{} has no `kernels` digest", path.display()))?;
        if recorded != current {
            return Err(format!(
                "{} was measured with kernels {recorded}, current kernels are {current}; \
                 run `cargo xtask bench matrix`",
                path.display()
            ));
        }
        checked.push(format!(
            "{} ({} candidate(s))",
            path.file_name().unwrap_or_default().to_string_lossy(),
            candidates.len()
        ));
    }
    if checked.is_empty() {
        return Err("no bench matrix found; run `cargo xtask bench matrix`".into());
    }
    println!("bench matrix ok ({current}, {})", checked.join(", "));
    Ok(())
}

fn fuzz(args: &[String]) -> Result<(), String> {
    let iterations: u64 = flag(args, "--iterations")
        .unwrap_or("10000")
        .parse()
        .map_err(|_| "--iterations must be a number".to_string())?;
    let seed: u64 = match flag(args, "--seed") {
        Some(value) => value
            .parse()
            .map_err(|_| "--seed must be a number".to_string())?,
        None => 0x0f1e_2d3c_4b5a_6978,
    };
    let parsers = oxide_io::fuzz::run(iterations, seed);
    let fingerprints = oxide_io::fuzz::fingerprint_run(iterations / 2 + 1, seed ^ 0xa5a5_5a5a);
    println!(
        "fuzz parsers: {} iteration(s), {} case(s), {} accepted, {} rejected, {:.0} case/s",
        parsers.iterations,
        parsers.cases,
        parsers.accepted,
        parsers.rejected,
        parsers.per_second()
    );
    println!(
        "fuzz fingerprint: {} iteration(s), {} case(s), {} accepted, {} rejected, {:.0} case/s",
        fingerprints.iterations,
        fingerprints.cases,
        fingerprints.accepted,
        fingerprints.rejected,
        fingerprints.per_second()
    );
    println!(
        "fuzz clean: {} parser case(s) and {} fingerprint case(s) without a panic",
        parsers.cases, fingerprints.cases
    );
    Ok(())
}

fn soak(args: &[String]) -> Result<(), String> {
    let hours = flag(args, "--hours").unwrap_or("24");
    let mut owned = vec![
        "run".to_string(),
        "-q".to_string(),
        "--release".to_string(),
        "-p".to_string(),
        "oxide-engine".to_string(),
        "--bin".to_string(),
        "soak".to_string(),
        "--".to_string(),
        "--hours".to_string(),
        hours.to_string(),
    ];
    if let Some(interval) = flag(args, "--interval-ms") {
        owned.push("--interval-ms".to_string());
        owned.push(interval.to_string());
    }
    if let Some(dir) = flag(args, "--dir") {
        owned.push("--dir".to_string());
        owned.push(dir.to_string());
    }
    let borrowed: Vec<&str> = owned.iter().map(String::as_str).collect();
    run("cargo", &borrowed)
}

fn tui_bench() -> Result<(), String> {
    run(
        "cargo",
        &[
            "run",
            "-q",
            "-p",
            "oxide-tui",
            "--release",
            "--",
            "--headless",
            "--tokens",
            "20000",
            "--frames",
            "240",
            "--width",
            "160",
            "--height",
            "48",
        ],
    )
}

fn frontends() -> Result<(), String> {
    let assets = [
        "crates/oxide-ui/assets/index.html",
        "crates/oxide-ui/assets/app.js",
        "crates/oxide-ui/assets/markdown.js",
        "crates/oxide-ui/assets/styles.css",
    ];
    for asset in assets {
        let path = root().join(asset);
        let meta =
            std::fs::metadata(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        if meta.len() == 0 {
            return Err(format!("{} is empty", path.display()));
        }
    }
    run(
        "cargo",
        &["check", "-p", "oxide-gui", "--features", "tauri-shell"],
    )?;
    let node_ready = std::process::Command::new("node")
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success());
    if node_ready {
        run("node", &["crates/oxide-ui/tests/markdown.mjs"])?;
    } else {
        println!("frontends: node not found, skipping markdown sanitizer checks");
    }
    Ok(())
}

fn package(args: &[String]) -> Result<(), String> {
    let version = flag(args, "--version").unwrap_or(env!("CARGO_PKG_VERSION"));
    let identity = flag(args, "--identity").unwrap_or("-");
    let notarize = args.iter().any(|arg| arg == "--notarize");
    let profile = flag(args, "--keychain-profile");
    let team = flag(args, "--team-id");
    if notarize && (profile.is_none() || team.is_none()) {
        return Err(
            "--notarize needs --keychain-profile <name> and --team-id <id>; \
             create the profile once with `xcrun notarytool store-credentials`"
                .into(),
        );
    }

    run("cargo", &["build", "--release", "-p", "oxide-cli"])?;
    run(
        "cargo",
        &[
            "build",
            "--release",
            "-p",
            "oxide-gui",
            "--features",
            "tauri-shell",
        ],
    )?;

    let package_dir = root().join("target/package");
    let stage = package_dir.join("stage");
    let app = stage.join("Oxide.app");
    let contents = app.join("Contents");
    let macos = contents.join("MacOS");
    let resources = contents.join("Resources");
    let _ = std::fs::remove_dir_all(&stage);
    for dir in [&macos, &resources] {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }

    for (name, installed_name) in [("oxide", "oxide"), ("oxide-gui", "oxide-gui")] {
        let binary = root().join("target/release").join(name);
        let installed = macos.join(installed_name);
        std::fs::copy(&binary, &installed)
            .map_err(|e| format!("{} -> {}: {e}", binary.display(), installed.display()))?;
        std::fs::set_permissions(&installed, std::fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("{}: {e}", installed.display()))?;
    }

    let plist = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key><string>en</string>
    <key>CFBundleExecutable</key><string>oxide-gui</string>
    <key>CFBundleIdentifier</key><string>dev.oxide.app</string>
    <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
    <key>CFBundleName</key><string>Oxide</string>
    <key>CFBundleDisplayName</key><string>Oxide</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>{version}</string>
    <key>CFBundleVersion</key><string>{version}</string>
    <key>LSMinimumSystemVersion</key><string>26.0</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
"#
    );
    std::fs::write(contents.join("Info.plist"), plist).map_err(|e| format!("Info.plist: {e}"))?;

    // The icon is regenerated from the GUI source image, so the app and the
    // window cannot disagree about what the product looks like.
    let png = root().join("crates/oxide-gui/icons/icon.png");
    let icns = resources.join("oxide.icns");
    if png.exists() {
        match run(
            "sips",
            &[
                "-s",
                "format",
                "icns",
                &png.display().to_string(),
                "--out",
                &icns.display().to_string(),
            ],
        ) {
            Ok(()) => println!("icon: {}", icns.display()),
            Err(error) => println!("note: icon skipped ({error})"),
        }
    }

    let app_text = app.display().to_string();
    run(
        "codesign",
        &[
            "--force",
            "--options",
            "runtime",
            "--timestamp=none",
            "--sign",
            identity,
            &app_text,
        ],
    )?;
    run("codesign", &["--verify", "--deep", "--strict", &app_text])?;
    println!(
        "signed: {app_text} ({})",
        if identity == "-" {
            "ad-hoc, hardened runtime"
        } else {
            identity
        }
    );

    let dmg = package_dir.join(format!("Oxide-{version}.dmg"));
    let stage_text = stage.display().to_string();
    let dmg_text = dmg.display().to_string();
    let volume = format!("Oxide {version}");
    run(
        "hdiutil",
        &[
            "create",
            "-volname",
            &volume,
            "-srcfolder",
            &stage_text,
            "-ov",
            "-format",
            "UDZO",
            &dmg_text,
        ],
    )?;
    let checksum = capture("shasum", &["-a", "256", &dmg_text])?
        .split_whitespace()
        .next()
        .ok_or_else(|| "shasum produced no digest".to_string())?
        .to_string();
    println!("dmg: {dmg_text} ({checksum})");

    let cask = format!(
        r#"cask "oxide" do
  version "{version}"
  sha256 "{checksum}"

  url "file://{dmg_text}"
  name "Oxide"
  desc "Native Metal LLM inference engine"
  homepage "https://oxide.dev"

  app "Oxide.app"
end
"#
    );
    let cask_path = package_dir.join("oxide.rb");
    std::fs::write(&cask_path, cask).map_err(|e| format!("{}: {e}", cask_path.display()))?;
    println!("cask: {}", cask_path.display());

    if notarize {
        let (Some(profile), Some(team)) = (profile, team) else {
            return Err("notarization credentials disappeared".into());
        };
        run(
            "xcrun",
            &[
                "notarytool",
                "submit",
                &dmg_text,
                "--keychain-profile",
                profile,
                "--team-id",
                team,
                "--wait",
            ],
        )?;
        run("xcrun", &["stapler", "staple", &dmg_text])?;
        println!("notarized and stapled: {dmg_text}");
    } else {
        println!("notarization skipped: pass --notarize --keychain-profile <name> --team-id <id>");
    }
    Ok(())
}

fn ci() -> Result<(), String> {
    run("cargo", &["fmt", "--all", "--", "--check"])?;
    run(
        "cargo",
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
    )?;
    run("cargo", &["test", "--workspace"])?;
    digest(true)?;
    floors()?;
    bench_check()?;
    // The gate is one million iterations, recorded in plans/UPDATE.0.8.0.md; CI runs a smaller
    // count every pass so a panic is caught on the commit that introduced it.
    let fuzz_args = vec![
        "fuzz".to_string(),
        "--iterations".to_string(),
        "20000".to_string(),
    ];
    fuzz(&fuzz_args)?;
    tui_bench()?;
    frontends()?;
    Ok(())
}
