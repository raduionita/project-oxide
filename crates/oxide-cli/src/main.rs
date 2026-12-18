//! `oxide` — command line entry point.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use oxide_engine::dflash2::{Dflash2Config, Dflash2Proposer};
use oxide_engine::{
    Gate, GenerationStats, GraphSession, LogitDump, LogitHeader, LogitRecord, MemoryLedger,
    MemorySnapshot, NgramProposer, PhaseTimings, Proposer, Registry, RegistryKey, RunLog,
    SamplerConfig, SelectionReport, SpecConfig, SpecDecoder, StopSequences, Verifier, compare,
    hash_tokens, new_request_id, new_session_id,
};
use oxide_io::EstimateInput;
use oxide_io::{
    Bytes, FitClass, LoadEstimate, MemoryLimits, ModelConfig, ModelFingerprint, OxidePaths,
    ResidencyStrategy, SafetensorsHeader, Tokenizer, parse_size,
};
use oxide_models::{ReferenceConfig, ReferenceModel};
use std::sync::Arc;

/// Proposer a speculative decode drives.
#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum DraftKind {
    /// Suffix matching over the tokens seen so far.
    Ngram,
    /// The `DFlash2` block draft over target attention taps.
    Dflash2,
}

#[derive(Parser)]
#[command(
    name = "oxide",
    version,
    about = "Native Rust + Metal inference for Apple Silicon"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Device, memory and storage report.
    Info,
    /// Microbenchmarks.
    Bench {
        #[command(subcommand)]
        what: BenchCommand,
    },
    /// Model inspection and planning.
    Model {
        #[command(subcommand)]
        what: ModelCommand,
    },
    /// Logit dumps: provenance, comparison and floor enforcement.
    Logit {
        #[command(subcommand)]
        what: LogitCommand,
    },
    /// Select the code path for a model and attempt to run it.
    Run {
        /// Model directory or a single safetensors shard.
        path: PathBuf,
        /// Prompt text.
        #[arg(long, default_value = "Hello")]
        prompt: String,
        /// Maximum new tokens.
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        /// Stream the tiny 0.2.0 CPU reference model instead of checkpoint weights.
        #[arg(long)]
        reference_demo: bool,
        /// Seed for the reference model weights and sampler.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Stop when the decoded output contains this text (repeatable).
        #[arg(long = "stop")]
        stop: Vec<String>,
        /// Allow the generic reference path when no exact path exists.
        #[arg(long)]
        allow_reference_fallback: bool,
        /// Speculative depth on the reference path; 0 forces plain decoding.
        #[arg(long)]
        spec: Option<usize>,
        /// Proposer that `--spec` drives.
        #[arg(long, value_enum, default_value_t = DraftKind::Ngram)]
        draft: DraftKind,
        /// `DFlash2` draft checkpoint; defaults to a `draft` directory beside the target.
        #[arg(long)]
        draft_dir: Option<PathBuf>,
        /// Session name for the run log.
        #[arg(long)]
        session: Option<String>,
        /// Directory for per-session JSONL logs.
        #[arg(long)]
        log_dir: Option<PathBuf>,
        /// Disable the run log for this invocation.
        #[arg(long)]
        no_log: bool,
    },
    /// Serve the engine over the `OpenAI`, Anthropic and Ollama HTTP APIs.
    #[command(about = "Serve the engine over HTTP: OpenAI, Anthropic and Ollama dialects")]
    Serve {
        /// Model directory or a single safetensors shard.
        #[arg(value_name = "PATH")]
        path: Option<PathBuf>,
        /// Local model name, repo id, or Hugging Face cache query.
        #[arg(long = "model", value_name = "MODEL", conflicts_with = "path")]
        model: Option<String>,
        /// Address to bind.
        #[arg(long, default_value = "127.0.0.1:1234")]
        bind: String,
        /// Port override for the bind address.
        #[arg(long)]
        port: Option<u16>,
        /// Concurrent request limit.
        #[arg(long, default_value_t = 4)]
        capacity: usize,
        /// Context window in tokens.
        #[arg(long, default_value_t = 8192)]
        max_context: usize,
        /// Seed for the reference model weights and sampler.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Allow the generic reference path; it is a fallback, so it must be asked for.
        #[arg(long)]
        allow_reference_fallback: bool,
        /// Diagnostics-only override: prints a warning and is refused in serve mode.
        #[arg(long)]
        force_path: Option<String>,
        /// Hard cap on process memory, e.g. 24G.
        #[arg(long)]
        max_memory: Option<String>,
        /// Hard cap on Metal allocations, e.g. 20G.
        #[arg(long)]
        max_metal: Option<String>,
        /// Directory for per-session JSONL logs.
        #[arg(long)]
        log_dir: Option<PathBuf>,
        /// Disable the run log for this invocation.
        #[arg(long)]
        no_log: bool,
        /// Speculative draft checkpoint; pins the served model.
        #[arg(long)]
        draft: Option<PathBuf>,
        /// `LoRA` adapter directory; pins the served model.
        #[arg(long)]
        lora: Option<PathBuf>,
    },
    /// Open the shared web chat interface in the default browser.
    Web {
        /// Local model name, repo id, or Hugging Face cache query.
        #[arg(long)]
        model: Option<String>,
        /// Inference server port to attach to or spawn.
        #[arg(long)]
        port: Option<u16>,
        /// Explicit inference server URL to attach to.
        #[arg(long)]
        server: Option<String>,
        /// Do not open a browser window.
        #[arg(long)]
        no_open: bool,
        /// Fixed loopback UI host port; ephemeral when omitted.
        #[arg(long)]
        ui_port: Option<u16>,
    },
    /// Open the desktop chat interface.
    Gui {
        /// Local model name, repo id, or Hugging Face cache query.
        #[arg(long)]
        model: Option<String>,
        /// Inference server port to attach to or spawn.
        #[arg(long)]
        port: Option<u16>,
        /// Explicit inference server URL to attach to.
        #[arg(long)]
        server: Option<String>,
    },
    /// Terminal chat frontend.
    Tui {
        /// Local model name, repo id, or Hugging Face cache query.
        #[arg(long)]
        model: Option<String>,
        /// Inference server port to attach to or spawn.
        #[arg(long)]
        port: Option<u16>,
        /// Explicit inference server URL to attach to.
        #[arg(long)]
        server: Option<String>,
        /// Attach to a running server; never spawn one.
        #[arg(long)]
        no_spawn: bool,
    },
}

#[derive(Subcommand)]
enum BenchCommand {
    /// Copy bandwidth: the machine's ceiling.
    Copy {
        /// Bytes per buffer, e.g. 512M.
        #[arg(long, default_value = "512M")]
        bytes: String,
        /// Measured iterations.
        #[arg(long, default_value_t = 10)]
        iterations: u32,
    },
    /// Allocate a large shared buffer and report the headroom the kernel grants.
    Mem {
        /// Allocation size, e.g. 20G.
        #[arg(long, default_value = "20G")]
        bytes: String,
    },
    /// End-to-end shader path: load metallib, build a pipeline, dispatch, verify.
    Fill {
        /// Buffer size, e.g. 64M.
        #[arg(long, default_value = "64M")]
        bytes: String,
    },
    /// Dense 4-bit GEMV at M = 1: the decode hot path's bandwidth ceiling.
    Gemv {
        /// Output rows.
        #[arg(long, default_value_t = 32768)]
        rows: usize,
        /// Input columns (multiple of 64).
        #[arg(long, default_value_t = 16384)]
        cols: usize,
        /// Affine group size.
        #[arg(long, default_value_t = 64)]
        group: usize,
        /// Measured dispatches.
        #[arg(long, default_value_t = 20)]
        iterations: u32,
        /// Measured passes; the median is reported.
        #[arg(long, default_value_t = 5)]
        passes: u32,
    },
    /// Every registered kernel candidate, measured and written to JSON.
    Matrix {
        /// Output path for the results.
        #[arg(long, default_value = "tests/bench/0.3.0.json")]
        out: String,
    },
    /// Pipeline cache round-trip: compile, populate an archive, reload and prove a hit.
    Cache {
        /// Kernel entry point to compile.
        #[arg(long, default_value = "gemv_q4")]
        kernel: String,
    },
}

#[derive(Subcommand)]
enum ModelCommand {
    /// Show config, shards and quantization without loading weights.
    Inspect {
        /// Model directory or a single .safetensors shard.
        path: PathBuf,
    },
    /// Estimate residency, hit rate, tok/s and TTFT for a RAM budget.
    Plan {
        /// Model directory or a single .safetensors shard.
        path: PathBuf,
        /// RAM budget, e.g. 32G. Defaults to installed memory.
        #[arg(long)]
        ram: Option<String>,
        /// Context length, e.g. 32K or 131072.
        #[arg(long, default_value = "32K")]
        ctx: String,
        /// Force expert bit width (2..8).
        #[arg(long)]
        bits: Option<u8>,
        /// Concurrent sequences.
        #[arg(long, default_value_t = 1)]
        batch: u32,
        /// Hard cap on process memory, e.g. 24G.
        #[arg(long)]
        max_memory: Option<String>,
        /// Hard cap on Metal allocations, e.g. 20G.
        #[arg(long)]
        max_metal: Option<String>,
        /// Streamed expert slots per layer, e.g. 8.
        #[arg(long)]
        slots: Option<usize>,
        /// `DFlash2` draft checkpoint to charge alongside the target.
        #[arg(long)]
        draft: Option<PathBuf>,
    },
    /// List discovered models with fit badges.
    List {
        /// RAM budget used for the verdict.
        #[arg(long)]
        ram: Option<String>,
    },
    /// Plan or write the slab container for a checkpoint.
    Pack {
        /// Model directory holding config.json and safetensors shards.
        path: PathBuf,
        /// Output directory, or a `.slab` file. Defaults to ~/.oxide/models/qvonyx/<name>-oxide.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Print the plan and the manifest without writing anything.
        #[arg(long)]
        dry_run: bool,
        /// Hot tier bit width (2, 4, 6 or 8).
        #[arg(long)]
        bits: Option<u8>,
        /// Cold tier bit width (2 or 4).
        #[arg(long)]
        cold_bits: Option<u8>,
        /// Print the manifest body the pack would write.
        #[arg(long)]
        manifest: bool,
    },
    /// Dump reference logits for a conformance prompt file.
    Conform {
        /// Model directory holding config.json and safetensors shards.
        path: PathBuf,
        /// JSON array of token id arrays, one prompt per entry.
        #[arg(long)]
        prompts: PathBuf,
        /// Output dump, row-major f32 with `vocab` values per row.
        #[arg(long)]
        out: PathBuf,
    },
    /// Generate greedily from a packed slab.
    Generate {
        /// Slab written by `model pack`.
        #[arg(long)]
        slab: PathBuf,
        /// Checkpoint directory holding config.json and tokenizer.json.
        #[arg(long)]
        config: PathBuf,
        /// Prompt text, already in the checkpoint's template.
        prompt: String,
        /// Token cap.
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        /// End-of-sequence token, defaulting to `<|im_end|>`.
        #[arg(long)]
        eos: Option<u32>,
        /// Session name for the run log.
        #[arg(long)]
        session: Option<String>,
        /// Directory for per-session JSONL logs.
        #[arg(long)]
        log_dir: Option<PathBuf>,
        /// Disable the run log for this invocation.
        #[arg(long)]
        no_log: bool,
    },
    /// Compare two row-major f32 logit dumps.
    ConformCheck {
        /// Dump produced by `model conform`.
        #[arg(long)]
        candidate: PathBuf,
        /// Golden dump produced by mlx-lm.
        #[arg(long)]
        reference: PathBuf,
        /// Vocabulary size, which fixes the row width.
        #[arg(long)]
        vocab: usize,
        /// Lowest top-1 agreement the run may report.
        #[arg(long, default_value_t = 0.95)]
        min_top1: f64,
        /// Highest mean KL the run may report.
        #[arg(long, default_value_t = 0.01)]
        max_kl: f64,
        /// Output JSON report.
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Subcommand)]
enum LogitCommand {
    /// Show provenance, shape and key range of a logit dump.
    Info {
        /// Dump written by `LogitDump::write`.
        path: PathBuf,
    },
    /// Compare a candidate dump against a reference, optionally enforcing a floor.
    Compare {
        /// Candidate dump.
        candidate: PathBuf,
        /// Reference dump produced by the agreed arm.
        #[arg(long)]
        reference: PathBuf,
        /// Floor file whose `gate` block must hold.
        #[arg(long)]
        floor: Option<PathBuf>,
        /// Near-tie gap when no floor file is given.
        #[arg(long, default_value_t = 0.05)]
        near_tie: f32,
    },
    /// Round-trip the dump format on synthetic logits; no weights required.
    Selftest,
}

#[derive(Debug, thiserror::Error)]
enum CliError {
    #[error(transparent)]
    Model(#[from] oxide_io::IoError),
    #[error(transparent)]
    Fs(#[from] std::io::Error),
    #[error(transparent)]
    Metal(#[from] oxide_metal::MetalError),
    #[error(transparent)]
    Engine(#[from] oxide_engine::EngineError),
    #[error(transparent)]
    Models(#[from] oxide_models::ReferenceError),
    #[error(transparent)]
    Qwen4(#[from] oxide_engine::qwen4::Qwen4Error),
    #[error(transparent)]
    Session(#[from] oxide_engine::SessionError),
    #[error(transparent)]
    GraphSession(#[from] oxide_engine::GraphSessionError),
    #[error(transparent)]
    Tokenizer(#[from] oxide_io::TokenizerError),
    #[error("floor violated: {0}")]
    Floor(String),
    #[error("unsupported model: {0}")]
    Unsupported(String),
    #[error("invalid size: {0}")]
    Size(String),
    #[error("invalid context length: {0}")]
    Context(String),
    #[error("invalid expert bit width: {0} (expected 2, 3, 4, 5, 6 or 8)")]
    Bits(u8),
    #[error(transparent)]
    Quant(#[from] oxide_quant::QuantError),
    #[error("Metal unavailable: {0}")]
    NoGpu(String),
    #[error("serve: {0}")]
    Serve(String),
    #[error("frontend: {0}")]
    Frontend(String),
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), CliError> {
    match cli.command {
        Command::Info => {
            info();
            Ok(())
        }
        Command::Bench { what } => match what {
            BenchCommand::Copy { bytes, iterations } => bench_copy(&bytes, iterations),
            BenchCommand::Mem { bytes } => bench_mem(&bytes),
            BenchCommand::Fill { bytes } => bench_fill(&bytes),
            BenchCommand::Gemv {
                rows,
                cols,
                group,
                iterations,
                passes,
            } => bench_gemv(rows, cols, group, iterations, passes),
            BenchCommand::Matrix { out } => bench_matrix(&out),
            BenchCommand::Cache { kernel } => bench_cache(&kernel),
        },
        Command::Model { what } => match what {
            ModelCommand::Inspect { path } => inspect(&path),
            ModelCommand::Plan {
                path,
                ram,
                ctx,
                bits,
                batch,
                max_memory,
                max_metal,
                slots,
                draft,
            } => plan(
                &path,
                ram.as_deref(),
                &ctx,
                bits,
                batch,
                max_memory.as_deref(),
                max_metal.as_deref(),
                slots,
                draft.as_deref(),
            ),
            ModelCommand::List { ram } => list(ram.as_deref()),
            ModelCommand::Pack {
                path,
                out,
                dry_run,
                bits,
                cold_bits,
                manifest,
            } => pack(&path, out.as_deref(), dry_run, bits, cold_bits, manifest),
            ModelCommand::Conform { path, prompts, out } => conform(&path, &prompts, &out),
            ModelCommand::Generate {
                slab,
                config,
                prompt,
                max_tokens,
                eos,
                session,
                log_dir,
                no_log,
            } => {
                let logger = select_log(log_dir.as_deref(), no_log)?;
                generate(
                    &slab,
                    &config,
                    &prompt,
                    max_tokens,
                    eos,
                    session.as_deref(),
                    logger.as_ref(),
                )
            }
            ModelCommand::ConformCheck {
                candidate,
                reference,
                vocab,
                min_top1,
                max_kl,
                out,
            } => conform_check(&candidate, &reference, vocab, min_top1, max_kl, &out),
        },
        Command::Logit { what } => match what {
            LogitCommand::Info { path } => logit_info(&path),
            LogitCommand::Compare {
                candidate,
                reference,
                floor,
                near_tie,
            } => logit_compare(&candidate, &reference, floor.as_deref(), near_tie),
            LogitCommand::Selftest => logit_selftest(),
        },
        Command::Run {
            path,
            prompt,
            max_tokens,
            reference_demo,
            seed,
            stop,
            allow_reference_fallback,
            spec,
            draft,
            draft_dir,
            session,
            log_dir,
            no_log,
        } => {
            let logger = select_log(log_dir.as_deref(), no_log)?;
            run_model(
                &path,
                &prompt,
                max_tokens,
                allow_reference_fallback,
                reference_demo,
                seed,
                &stop,
                spec,
                draft,
                draft_dir.as_deref(),
                session.as_deref(),
                logger.as_ref(),
            )
        }
        Command::Serve {
            path,
            model,
            bind,
            port,
            capacity,
            max_context,
            seed,
            allow_reference_fallback,
            force_path,
            max_memory,
            max_metal,
            log_dir,
            no_log,
            draft,
            lora,
        } => {
            let logger = select_log(log_dir.as_deref(), no_log)?;
            let bind = if let Some(port) = port {
                let host = bind
                    .rsplit_once(':')
                    .map_or("127.0.0.1", |(host, _)| host)
                    .to_string();
                format!("{host}:{port}")
            } else {
                bind
            };
            serve_model(
                model.as_deref(),
                path.as_deref(),
                &bind,
                capacity,
                max_context,
                seed,
                allow_reference_fallback,
                force_path.as_deref(),
                max_memory.as_deref(),
                max_metal.as_deref(),
                logger,
                draft.as_deref(),
                lora.as_deref(),
            )
        }
        Command::Web {
            model,
            port,
            server,
            no_open,
            ui_port,
        } => web_command(model.as_deref(), port, server.as_deref(), no_open, ui_port),
        Command::Gui {
            model,
            port,
            server,
        } => gui_command(model.as_deref(), port, server.as_deref()),
        Command::Tui {
            model,
            port,
            server,
            no_spawn,
        } => tui_command(model.as_deref(), port, server.as_deref(), no_spawn),
    }
}

fn installed_ram() -> Bytes {
    oxide_metal::physical_memory().map_or(Bytes::from_gib(32.0), Bytes)
}

fn info() {
    let ram = installed_ram();
    println!("oxide {}", env!("CARGO_PKG_VERSION"));
    println!(
        "kernels      {:016x}{}",
        oxide_kernels::DIGEST,
        if oxide_kernels::available() {
            " (metallib embedded)"
        } else {
            " (no metallib: build without Xcode)"
        }
    );
    match oxide_metal::Device::system_default() {
        Ok(device) => {
            let info = device.info();
            println!("gpu          {}", info.summary());
            if !info.family.is_supported() {
                println!("warning      {} is below the M3 floor", info.family);
            }
            if info.family.has_tensor_ops() {
                println!("tensor ops   available (Metal 4 matmul2d)");
            }
        }
        Err(err) => println!("gpu          unavailable ({err})"),
    }
    let budget = Bytes((ram.0 as f64 * 0.85) as u64);
    let ledger = MemoryLedger::new(budget);
    match ledger.live() {
        Ok(snapshot) => println!("{}", snapshot.render()),
        Err(err) => println!("memory       unavailable ({err})"),
    }
    match OxidePaths::discover() {
        Ok(paths) => {
            println!("oxide home   {}", paths.home.display());
            println!("models       {}", paths.models.display());
            println!("hf cache     {}", paths.hf_cache.display());
            println!("cache        {}", paths.cache.display());
        }
        Err(err) => println!("paths        unavailable ({err})"),
    }
}

fn logit_info(path: &Path) -> Result<(), CliError> {
    let dump = LogitDump::read(path)?;
    let header = &dump.header;
    println!("file         {}", path.display());
    println!("model        {}", header.model);
    println!("revision     {}", header.revision);
    println!("engine       {} · {}", header.engine, header.dtype);
    println!("machine      {}", header.machine);
    println!(
        "shape        {} records × {} vocab",
        header.records, header.vocab
    );
    if let (Some(first), Some(last)) = (dump.records.first(), dump.records.last()) {
        println!(
            "keys         prompt {}..{} · positions {}..{}",
            first.prompt, last.prompt, first.position, last.position
        );
    }
    Ok(())
}

fn logit_compare(
    candidate: &Path,
    reference: &Path,
    floor: Option<&Path>,
    near_tie: f32,
) -> Result<(), CliError> {
    let want = LogitDump::read(reference)?;
    let got = LogitDump::read(candidate)?;
    if want.header.model != got.header.model {
        return Err(CliError::Floor(format!(
            "model mismatch: reference `{}`, candidate `{}`",
            want.header.model, got.header.model
        )));
    }
    let gate = match floor {
        Some(path) => Some(Gate::read(path)?),
        None => None,
    };
    let threshold = gate.as_ref().map_or(near_tie, |gate| gate.near_tie);
    let result = compare(&want, &got, threshold)?;

    println!(
        "reference    {} · {} · {}",
        want.header.model, want.header.engine, want.header.revision
    );
    println!(
        "candidate    {} · {} · {}",
        got.header.model, got.header.engine, got.header.revision
    );
    println!("records      {}", result.records);
    println!("mean kl      {:.4e}", result.mean_kl);
    println!("p99 kl       {:.4e}", result.p99_kl);
    println!("nll delta    {:+.4e}", result.nll_delta);
    println!(
        "top-1        {:.4}% ({} flips of {})",
        result.top1_agreement * 100.0,
        result.top1_flips,
        result.records
    );
    println!(
        "flips        {} near-tie (< {threshold}) · {} far",
        result.near_tie_flips, result.far_flips
    );

    let Some(gate) = gate else {
        return Ok(());
    };
    let failures = gate.violations(&result);
    if failures.is_empty() {
        println!(
            "floor        ok · top-1 ≥ {:.4}, mean KL ≤ {:.2e}, p99 ≤ {:.2e}, far ≤ {}",
            gate.min_top1, gate.max_mean_kl, gate.max_p99_kl, gate.max_far_flips
        );
        Ok(())
    } else {
        println!("floor        FAILED");
        Err(CliError::Floor(failures.join("; ")))
    }
}

/// Synthetic logits: 64 records × 1,024 vocab with one deliberate near-tie
/// flip. It exercises write → read → compare without a model or weights.
fn logit_selftest() -> Result<(), CliError> {
    let paths = OxidePaths::discover()?;
    let dir = paths.cache.join("logits");
    std::fs::create_dir_all(&dir)?;

    let vocab = 1024usize;
    let count = 64usize;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut reference_records = Vec::with_capacity(count);
    let mut candidate_records = Vec::with_capacity(count);
    for index in 0..count {
        let mut logits: Vec<f32> = (0..vocab)
            .map(|_| ((xorshift64(&mut state) as u32) as f32 / u32::MAX as f32) * 4.0 - 2.0)
            .collect();
        let mut candidate: Vec<f32> = logits
            .iter()
            .map(|value| value + ((xorshift64(&mut state) & 0xFFFF) as f32 / 65536.0 - 0.5) * 1e-3)
            .collect();
        if index == 0 {
            // Reference nearly ties; the candidate puts the runner-up first.
            logits[0] = 3.0;
            logits[1] = 2.999;
            candidate[0] = 2.999;
            candidate[1] = 3.0;
        }
        reference_records.push(LogitRecord {
            prompt: 0,
            position: index as u32,
            logits,
        });
        candidate_records.push(LogitRecord {
            prompt: 0,
            position: index as u32,
            logits: candidate,
        });
    }

    let header = LogitHeader {
        model: "selftest/synthetic".into(),
        revision: "0000000".into(),
        machine: "any".into(),
        dtype: "fp32".into(),
        engine: "oxide-selftest".into(),
        vocab,
        records: count,
    };
    let reference_path = dir.join("selftest-reference.oxl");
    let candidate_path = dir.join("selftest-candidate.oxl");
    LogitDump {
        header: header.clone(),
        records: reference_records,
    }
    .write(&reference_path)?;
    LogitDump {
        header,
        records: candidate_records,
    }
    .write(&candidate_path)?;

    let reread = LogitDump::read(&reference_path)?;
    let result = compare(&reread, &LogitDump::read(&candidate_path)?, 0.05)?;
    let size = |path: &Path| std::fs::metadata(path).map_or(0, |meta| meta.len()) as f64 / 1024.0;
    println!(
        "reference    {} ({:.1} KiB)",
        reference_path.display(),
        size(&reference_path)
    );
    println!(
        "candidate    {} ({:.1} KiB)",
        candidate_path.display(),
        size(&candidate_path)
    );
    println!("records      {} × {}", result.records, reread.header.vocab);
    println!("mean kl      {:.4e}", result.mean_kl);
    println!("p99 kl       {:.4e}", result.p99_kl);
    println!(
        "top-1        {:.4}% · {} near-tie flip · {} far flips",
        result.top1_agreement * 100.0,
        result.near_tie_flips,
        result.far_flips
    );
    println!("verdict      write → read → compare round-trip ok");
    Ok(())
}

fn bench_mem(size: &str) -> Result<(), CliError> {
    let bytes = parse_size(size).ok_or_else(|| CliError::Size(size.to_string()))?;
    let device = oxide_metal::Device::system_default()?;
    let before = oxide_metal::MemoryInfo::read()?;
    println!("requesting   {bytes}");
    let start = std::time::Instant::now();
    let mut buffer = device
        .allocate(bytes.0 as usize)
        .map_err(|_| CliError::Size(size.to_string()))?;
    let elapsed = start.elapsed();
    // Touch one word per page so the mapping is faulted in, not just reserved.
    let page = oxide_metal::page_size();
    let slice = buffer.as_mut_slice();
    for offset in (0..slice.len()).step_by(page) {
        slice[offset] = 1;
    }
    let after = oxide_metal::MemoryInfo::read()?;
    println!(
        "allocated    {} in {:.1} ms",
        buffer.len(),
        elapsed.as_secs_f64() * 1e3
    );
    println!(
        "before       {} available of {}",
        before.available, before.total
    );
    println!(
        "after        {} available of {}",
        after.available, after.total
    );
    let delta = before.available.saturating_sub(after.available);
    println!(
        "delta        {} reclaimed from headroom",
        oxide_io::Bytes(delta)
    );
    println!("buffer live  {}", !buffer.is_empty());
    Ok(())
}

fn xorshift64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Affine 4-bit GEMV at M = 1: the decode hot path, judged on bandwidth.
///
/// Weights are synthetic but laid out exactly like an MLX `affine` checkpoint,
/// so the achieved GB/s is the number a real model would see.
/// Encodes `iterations` GEMV dispatches. Shared by the warm-up and timed passes
/// so the two can never drift apart.
fn encode_gemv(
    command: &oxide_metal::CommandBuffer,
    pipeline: &oxide_metal::ComputePipeline,
    buffers: [&oxide_metal::Buffer; 5],
    params: [u32; 3],
    grid: [usize; 3],
    iterations: u32,
) -> oxide_metal::Result<()> {
    let encoder = command.compute()?;
    encoder.set_pipeline(pipeline);
    for (index, buffer) in buffers.into_iter().enumerate() {
        encoder.set_buffer(buffer, 0, index)?;
    }
    for (index, value) in params.into_iter().enumerate() {
        encoder.set_bytes(&value.to_ne_bytes(), index + 5)?;
    }
    for _ in 0..iterations {
        encoder.dispatch(grid, [128, 1, 1]);
    }
    Ok(())
}

fn bench_gemv(
    rows: usize,
    cols: usize,
    group: usize,
    iterations: u32,
    passes: u32,
) -> Result<(), CliError> {
    if rows == 0 || cols == 0 || iterations == 0 || passes == 0 || rows % 4 != 0 {
        return Err(CliError::Size(
            "rows must be a positive multiple of 4".into(),
        ));
    }
    if group == 0 || group % 32 != 0 || cols % group != 0 {
        return Err(CliError::Size(
            "group must be a multiple of 32 dividing cols".into(),
        ));
    }

    let device =
        oxide_metal::Device::system_default().map_err(|err| CliError::NoGpu(err.to_string()))?;
    let info = device.info();
    let metallib =
        oxide_kernels::METALLIB.ok_or_else(|| CliError::NoGpu("no metallib built".into()))?;

    let start = std::time::Instant::now();
    let library = device.library(metallib)?;
    let function = library.function("gemv_q4")?;
    let pipeline = device.compute_pipeline(&function)?;
    let compile = start.elapsed();

    let words_per_row = cols / 8;
    let groups = cols / group;
    let packed_len = rows * words_per_row * 4;
    let aux_len = rows * groups * 2;
    let x_len = cols * 2;
    let y_len = rows * 4;

    let mut packed = device.allocate(packed_len)?;
    let mut scales = device.allocate(aux_len)?;
    let mut biases = device.allocate(aux_len)?;
    let mut x = device.allocate(x_len)?;
    let y = device.allocate(y_len)?;

    let mut state = 0x2545_F491_4F6C_DD1Du64;
    for chunk in packed.as_mut_slice().chunks_exact_mut(4) {
        chunk.copy_from_slice(&(xorshift64(&mut state) as u32).to_ne_bytes());
    }
    // scale = 0.5, bias = 0, x = 1.0 in fp16, so the reference is a nibble sum.
    for chunk in scales.as_mut_slice().chunks_exact_mut(2) {
        chunk.copy_from_slice(&0x3800u16.to_ne_bytes());
    }
    for chunk in biases.as_mut_slice().chunks_exact_mut(2) {
        chunk.copy_from_slice(&0u16.to_ne_bytes());
    }
    for chunk in x.as_mut_slice().chunks_exact_mut(2) {
        chunk.copy_from_slice(&0x3C00u16.to_ne_bytes());
    }

    let mut reference = [0f32; 4];
    for (row, slot) in reference.iter_mut().enumerate() {
        let base = row * words_per_row * 4;
        let mut nibbles = 0u64;
        for chunk in packed.as_slice()[base..base + words_per_row * 4].chunks_exact(4) {
            let word = u32::from_ne_bytes(chunk.try_into().unwrap_or([0; 4]));
            for j in 0..8 {
                nibbles += u64::from((word >> (4 * j)) & 0xF);
            }
        }
        *slot = 0.5 * nibbles as f32;
    }

    let queue = device.command_queue()?;
    let grid = [rows / 4, 1, 1];
    let params = [
        u32::try_from(cols).unwrap_or(0),
        u32::try_from(group).unwrap_or(0),
        u32::try_from(rows).unwrap_or(0),
    ];
    let buffers = [&packed, &scales, &biases, &x, &y];

    // First touch the 288 MiB of weights and let the GPU reach its sustained
    // clock before timing anything.
    let warmup = queue.command_buffer()?;
    encode_gemv(&warmup, &pipeline, buffers, params, grid, 3)?;
    warmup.commit();
    warmup.wait_until_completed();
    warmup.check()?;

    let mut samples = Vec::with_capacity(passes as usize);
    for _ in 0..passes {
        let command = queue.command_buffer()?;
        encode_gemv(&command, &pipeline, buffers, params, grid, iterations)?;
        let started = std::time::Instant::now();
        command.commit();
        command.wait_until_completed();
        command.check()?;
        samples.push((command.gpu_seconds(), started.elapsed().as_secs_f64()));
    }
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (gpu, wall) = samples
        .get(samples.len() / 2)
        .copied()
        .unwrap_or((0.0, 0.0));
    let fastest = samples.first().map_or(gpu, |sample| sample.0);
    let slowest = samples.last().map_or(gpu, |sample| sample.0);

    let results: Vec<f32> = y
        .as_slice()
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap_or([0; 4])))
        .collect();
    let tolerant = |a: f32, b: f32| (a - b).abs() <= 1e-2 * b.abs().max(1.0);
    let verified = reference
        .iter()
        .zip(results.iter())
        .all(|(want, got)| tolerant(*want, *got));

    let weight_bytes = (packed_len + 2 * aux_len) as f64;
    let traffic = weight_bytes * f64::from(iterations);
    let peak = peak_bandwidth_gbs(&info.name);
    let gbps = if gpu > 0.0 {
        traffic / gpu / 1e9
    } else {
        traffic / wall / 1e9
    };
    let matrix_mib = weight_bytes / (1024.0 * 1024.0);

    println!("gpu          {}", info.summary());
    println!(
        "pipeline     {} · max {} threads · simd {} · compile {:.1} ms",
        function.name(),
        pipeline.max_threads_per_threadgroup(),
        pipeline.execution_width(),
        compile.as_secs_f64() * 1e3,
    );
    println!(
        "shape        {rows} rows × {cols} cols · group {group} · {matrix_mib:.0} MiB of weights",
    );
    println!(
        "gemv         {passes} passes × {iterations} · {:.2} ms gpu median · {:.2} ms wall · {gbps:.1} GB/s",
        (gpu / f64::from(iterations)) * 1e3,
        (wall / f64::from(iterations)) * 1e3,
    );
    println!(
        "spread       {:.2}–{:.2} ms gpu per pass ({:.0}% swing)",
        fastest * 1e3,
        slowest * 1e3,
        if slowest > 0.0 {
            (slowest - fastest) / slowest * 100.0
        } else {
            0.0
        },
    );
    if peak > 0.0 {
        println!(
            "bandwidth    {:.0}% of {} ({})",
            gbps / peak * 100.0,
            peak_label(peak),
            if gbps / peak >= 0.75 {
                "gate ok"
            } else {
                "below 75% gate"
            }
        );
    }
    println!(
        "verify       rows 0..4 · {} · want {:.1} got {:.1}",
        if verified { "ok" } else { "MISMATCH" },
        reference[0],
        results.first().copied().unwrap_or(f32::NAN),
    );
    Ok(())
}

/// Pipeline cache round-trip: cold compile, write an archive, reload and prove
/// the second compilation came from the archive rather than the shader source.
/// One row of the kernel matrix: a quantization and the geometry it is measured
/// at. `cols` is chosen per width so every kernel's block-alignment rule holds.
struct MatrixCase {
    bits: u8,
    rows: usize,
    cols: usize,
    group: usize,
}

fn synthetic(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

/// A weight matrix in the kernel's exact layout, without materializing the
/// `f32` values.
///
/// A bandwidth probe only needs the layout and the size: the kernel reads every
/// word and forms a real dot product. Building the packed words directly keeps
/// the matrix at hundreds of megabytes instead of failing on a multi-gigabyte
/// `f32` intermediate in a debug build.
fn synthetic_weights(bits: u8, rows: usize, cols: usize, group: usize) -> oxide_quant::Quantized {
    let per_word = oxide_quant::values_per_word(bits).unwrap_or(8);
    let words = (rows * cols).div_ceil(per_word);
    let groups = rows * (cols / group);
    let mut state = 0x5EED_1234u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state
    };
    let packed = (0..words).map(|_| next()).collect();
    let mut scales = Vec::with_capacity(groups);
    let mut biases = Vec::with_capacity(groups);
    for index in 0..groups {
        scales.push(0.001 + (index % 17) as f32 * 1e-5);
        biases.push(-0.5 + (index % 29) as f32 * 1e-4);
    }
    oxide_quant::Quantized {
        bits,
        group_size: group,
        count: rows * cols,
        packed,
        scales,
        biases,
    }
}

/// Measures every registered candidate and writes `tests/bench/0.3.0.json`.
///
/// The GEMV matrices are hundreds of megabytes, which is the point: a matrix
/// that fits in the cache measures the cache, not the memory system. Residency
/// sets hold the weight buffers for the duration of each measurement, the same
/// way a decode step holds them.
fn bench_matrix(out: &str) -> Result<(), CliError> {
    let device =
        oxide_metal::Device::system_default().map_err(|err| CliError::NoGpu(err.to_string()))?;
    let info = device.info();
    let family = info.family;

    let cases = [
        MatrixCase {
            bits: 2,
            rows: 32768,
            cols: 8192,
            group: 64,
        },
        MatrixCase {
            bits: 4,
            rows: 32768,
            cols: 8192,
            group: 64,
        },
        // 6-bit needs a group that is a multiple of five and divides `cols`.
        MatrixCase {
            bits: 6,
            rows: 32768,
            cols: 8000,
            group: 40,
        },
        MatrixCase {
            bits: 8,
            rows: 32768,
            cols: 8192,
            group: 64,
        },
    ];

    let mut records = Vec::new();
    for case in &cases {
        let quantized = synthetic_weights(case.bits, case.rows, case.cols, case.group);
        let tensor =
            oxide_ops::quant_kernels::GpuAffine::upload(&device, &quantized, case.rows, case.cols)?;
        drop(quantized);

        let x = synthetic(case.cols, 5);
        let residency = device.residency_set(3)?;
        residency.add(&tensor.packed);
        residency.add(&tensor.scales);
        residency.add(&tensor.biases);
        residency.commit();
        residency.request();

        let bytes = tensor.bytes() as f64;
        let iterations = 50u32;
        // Every candidate for this width, ABBA-interleaved across three passes:
        // sequential arms drift with clocks and thermals, and a ranking built
        // from one pass is not evidence.
        let ranked = oxide_ops::quant_kernels::ranking(
            case.bits,
            oxide_ops::quant_kernels::ShapeClass::Gemv,
        );
        let mut best: Vec<(f64, f64)> = vec![(0.0, f64::INFINITY); ranked.len()];
        for pass in 0..3 {
            let order: Vec<usize> = if pass % 2 == 0 {
                (0..ranked.len()).collect()
            } else {
                (0..ranked.len()).rev().collect()
            };
            for index in order {
                let candidate = ranked[index];
                let (_, seconds) = if candidate.kernel == "gemv_q4_splitk" {
                    oxide_ops::quant_kernels::gemv_split_repeat(
                        &device,
                        &tensor,
                        &x,
                        candidate.splits,
                        iterations,
                    )?
                } else {
                    oxide_ops::quant_kernels::gemv_repeat(&device, &tensor, &x, iterations)?
                };
                let gbps = bytes * f64::from(iterations) / seconds;
                if gbps > best[index].0 {
                    best[index] = (gbps, seconds);
                }
            }
        }

        let registered = oxide_ops::quant_kernels::default_candidate(
            case.bits,
            oxide_ops::quant_kernels::ShapeClass::Gemv,
        )
        .ok_or_else(|| CliError::Unsupported(format!("no GEMV for {}-bit", case.bits)))?;
        for (index, candidate) in ranked.iter().enumerate() {
            let (gbps, seconds) = best[index];
            let is_default = candidate.kernel == registered.kernel;
            records.push(serde_json::json!({
                "kernel": candidate.kernel,
                "bits": case.bits,
                "shape": "gemv",
                "splits": candidate.splits,
                "rows": case.rows,
                "cols": case.cols,
                "group": case.group,
                "iterations": iterations,
                "weight_bytes": bytes,
                "gbps": gbps / 1e9,
                "ms_per_dispatch": seconds * 1e3 / f64::from(iterations),
                "default": is_default,
            }));
            println!(
                "gemv   {:<11} {:>7.1} GB/s · {:>5.0} MiB · {:>5.2} ms{}",
                candidate.kernel,
                gbps / 1e9,
                bytes / (1024.0 * 1024.0),
                seconds * 1e3 / f64::from(iterations),
                if is_default { " · default" } else { "" }
            );
        }
        residency.end();
    }

    // The tiled GEMM is compute-bound, so it is measured at a size that fits the
    // cache without hiding the kernel behind minutes of arithmetic.
    let gemm_rows = 8192;
    let gemm_cols = 2048;
    let gemm_group = 64;
    let batch = 32;
    let gemm_iterations = 5u32;
    let activation = synthetic(batch * gemm_cols, 9);
    // Both tiled widths share one shape and one activation buffer.
    for bits in [4u8, 8u8] {
        let quantized = synthetic_weights(bits, gemm_rows, gemm_cols, gemm_group);
        let tensor =
            oxide_ops::quant_kernels::GpuAffine::upload(&device, &quantized, gemm_rows, gemm_cols)?;
        drop(quantized);
        // One warm-up pass, then the best of three, so clock ramp does not skew the number.
        let _ = oxide_ops::quant_kernels::gemm_repeat(&device, &tensor, &activation, batch, 1)?;
        let mut seconds = f64::MAX;
        for _ in 0..3 {
            let (_, pass) = oxide_ops::quant_kernels::gemm_repeat(
                &device,
                &tensor,
                &activation,
                batch,
                gemm_iterations,
            )?;
            seconds = seconds.min(pass);
        }
        let bytes = tensor.bytes() as f64;
        let gbps = bytes * f64::from(gemm_iterations) / seconds;
        let flops = 2.0 * (gemm_rows * gemm_cols * batch) as f64 * f64::from(gemm_iterations);
        let gflops = flops / seconds / 1e9;
        records.push(serde_json::json!({
            "kernel": format!("gemm_q{bits}"),
            "bits": bits,
            "shape": "gemm",
            "splits": 1,
            "rows": gemm_rows,
            "cols": gemm_cols,
            "group": gemm_group,
            "batch": batch,
            "iterations": gemm_iterations,
            "weight_bytes": bytes,
            "gbps": gbps / 1e9,
            "gflops": gflops,
            "ms_per_dispatch": seconds * 1e3 / f64::from(gemm_iterations),
            "default": true,
            "fallback": !family.has_tensor_ops(),
        }));
        println!(
            "gemm   {:<11} {:>7.1} GB/s · {:>6.1} GFLOP/s · batch {batch} · {}",
            format!("q{bits}"),
            gbps / 1e9,
            gflops,
            if family.has_tensor_ops() {
                "Metal 4 tensor ops"
            } else {
                "simdgroup fallback"
            }
        );
    }

    let document = serde_json::json!({
        "update": "0.3.0",
        "device": {
            "name": info.name,
            "family": family.as_str(),
            "tensor_ops": family.has_tensor_ops(),
        },
        "note": "Throughput is reported, not gated: speed gates start at 1.3.0.",
        "kernels": format!("{:016x}", oxide_kernels::DIGEST),
        "candidates": records,
    });
    let text = serde_json::to_string_pretty(&document)
        .map_err(|err| CliError::Size(format!("json: {err}")))?;
    std::fs::write(out, format!("{text}\n"))?;
    println!("wrote        {out}");
    Ok(())
}

fn bench_cache(kernel: &str) -> Result<(), CliError> {
    let device =
        oxide_metal::Device::system_default().map_err(|err| CliError::NoGpu(err.to_string()))?;
    let info = device.info();
    let metallib =
        oxide_kernels::METALLIB.ok_or_else(|| CliError::NoGpu("no metallib built".into()))?;
    let library = device.library(metallib)?;
    let function = library.function(kernel)?;

    let started = std::time::Instant::now();
    let pipeline = device.compute_pipeline(&function)?;
    let cold = started.elapsed();

    let paths = OxidePaths::discover()?;
    std::fs::create_dir_all(&paths.cache)?;
    let archive_path = paths.cache.join("pipelines.metallibarchive");
    let archive = device.empty_archive()?;
    archive.add_compute(&function)?;
    archive.serialize(&archive_path)?;
    let written = std::fs::metadata(&archive_path).map_or(0, |meta| meta.len());

    let started = std::time::Instant::now();
    let reopened = device.open_archive(&archive_path)?;
    let _warm = device.compute_pipeline_with_archives(&function, &[&reopened], true)?;
    let warm = started.elapsed();

    println!("gpu          {}", info.summary());
    println!(
        "kernel       {} · max {} threads · simd {}",
        function.name(),
        pipeline.max_threads_per_threadgroup(),
        pipeline.execution_width()
    );
    println!(
        "archive      {} · {:.1} KiB",
        archive_path.display(),
        written as f64 / 1024.0
    );
    println!(
        "cold         {:.1} ms · compile from source",
        cold.as_secs_f64() * 1e3
    );
    println!(
        "warm         {:.1} ms · archive hit proven (FailOnBinaryArchiveMiss)",
        warm.as_secs_f64() * 1e3
    );
    if warm.as_secs_f64() > 0.0 {
        println!(
            "speedup      {:.1}× faster on the second process",
            cold.as_secs_f64() / warm.as_secs_f64()
        );
    }
    Ok(())
}

fn bench_fill(size: &str) -> Result<(), CliError> {
    let bytes = parse_size(size).ok_or_else(|| CliError::Size(size.to_string()))?;
    let device =
        oxide_metal::Device::system_default().map_err(|err| CliError::NoGpu(err.to_string()))?;
    let metallib =
        oxide_kernels::METALLIB.ok_or_else(|| CliError::NoGpu("no metallib built".into()))?;

    let start = std::time::Instant::now();
    let library = device.library(metallib)?;
    let function = library.function("fill_u32")?;
    let pipeline = device.compute_pipeline(&function)?;
    let compile = start.elapsed();

    let len = usize::try_from(bytes.0).map_err(|_| CliError::Size(size.to_string()))?;
    let mut buffer = device.allocate(len)?;
    let value = 0xDEAD_BEEFu32;
    let words = len / 4;
    if words == 0 {
        return Err(CliError::Size(size.to_string()));
    }

    let queue = device.command_queue()?;
    let command = queue.command_buffer()?;
    let encode = std::time::Instant::now();
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&buffer, 0, 0)?;
        encoder.set_bytes(&value.to_ne_bytes(), 1)?;
        encoder.dispatch_threads([words, 1, 1], [256, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    let gpu = command.gpu_seconds();

    let first = u32::from_ne_bytes(buffer.as_slice()[0..4].try_into().unwrap_or([0; 4]));
    let last = u32::from_ne_bytes(buffer.as_slice()[len - 4..len].try_into().unwrap_or([0; 4]));
    println!("gpu          {}", device.info().summary());
    println!(
        "pipeline     {} · max {} threads · simd {} · compile {:.1} ms",
        function.name(),
        pipeline.max_threads_per_threadgroup(),
        pipeline.execution_width(),
        compile.as_secs_f64() * 1e3,
    );
    println!(
        "dispatch     {} words · encode+submit+wait {:.1} ms · gpu {:.3} ms",
        words,
        encode.elapsed().as_secs_f64() * 1e3,
        gpu * 1e3,
    );
    println!(
        "verify       first {first:#010x} last {last:#010x} · {}",
        if first == value && last == value {
            "ok".to_string()
        } else {
            "MISMATCH".to_string()
        }
    );
    buffer.fill(0);
    Ok(())
}

fn bench_copy(size: &str, iterations: u32) -> Result<(), CliError> {
    let bytes = parse_size(size).ok_or_else(|| CliError::Size(size.to_string()))?;
    let device =
        oxide_metal::Device::system_default().map_err(|err| CliError::NoGpu(err.to_string()))?;
    let info = device.info();
    println!("gpu          {}", info.summary());

    let len = usize::try_from(bytes.0).map_err(|_| CliError::Size(size.to_string()))?;
    let result = oxide_metal::copy_bandwidth(&device, len, iterations)?;
    let peak = peak_bandwidth_gbs(&info.name);
    println!(
        "copy         {} x {} → {:.1} GB/s (r+w) · {:.0}% of {}",
        result.iterations,
        Bytes(result.bytes),
        result.gbps,
        result.fraction_of(peak) * 100.0,
        peak_label(peak),
    );
    if let Some(gpu) = result.gpu_seconds {
        println!(
            "             gpu {:.4}s · wall {:.4}s · overhead {:.1}%",
            gpu,
            result.seconds,
            (1.0 - gpu / result.seconds) * 100.0
        );
    }
    Ok(())
}

/// Published memory bandwidth for the common Apple Silicon parts.
///
/// Used only to express a measurement as a percentage; never as a target.
fn peak_bandwidth_gbs(device_name: &str) -> f64 {
    let name = device_name.to_ascii_lowercase();
    // M3 family
    if name.contains("m3 max") {
        400.0
    } else if name.contains("m3 pro") {
        150.0
    } else if name.contains("m3 ultra") {
        800.0
    } else if name.contains("m3") {
        100.0
    // M4 family
    } else if name.contains("m4 max") {
        546.0
    } else if name.contains("m4 pro") {
        273.0
    } else if name.contains("m4") {
        120.0
    // M5 family (verified at runtime in Phase 0 when hardware is available)
    } else if name.contains("m5 max") {
        1000.0
    } else if name.contains("m5") {
        150.0
    } else {
        0.0
    }
}

fn peak_label(peak: f64) -> String {
    if peak > 0.0 {
        format!("{peak:.0} GB/s peak")
    } else {
        "unknown peak".to_string()
    }
}

fn pack(
    path: &Path,
    out: Option<&Path>,
    dry_run: bool,
    bits: Option<u8>,
    cold_bits: Option<u8>,
    manifest: bool,
) -> Result<(), CliError> {
    // Plan the pack without touching the disk.
    let dir = model_dir(path);
    let plan = oxide_io::pack::plan(&dir, bits, cold_bits)?;
    println!("model        {}", plan.model);
    println!("structure    {}", plan.structure);
    println!("hot tier     {} bit, group {}", plan.bits, plan.group_size);
    println!("cold tier    {} bit", plan.cold_bits);
    println!("tensors      {}", plan.entries.len());
    println!("payload      {}", Bytes(plan.data_bytes));
    println!(
        "resident     {}",
        Bytes(plan.bytes_for(oxide_io::slab::Residency::Resident))
    );
    println!(
        "streamed     {}",
        Bytes(plan.bytes_for(oxide_io::slab::Residency::Streamed))
    );
    println!(
        "stream only  {}",
        Bytes(plan.bytes_for(oxide_io::slab::Residency::StreamOnly))
    );
    // Group order is part of the contract: resident bytes form one leading prefix.
    let prefix = plan
        .entries
        .iter()
        .find(|entry| entry.residency != oxide_io::slab::Residency::Resident)
        .map_or(plan.data_bytes, |entry| entry.offset);
    let streamed = plan
        .entries
        .iter()
        .find(|entry| entry.residency == oxide_io::slab::Residency::Streamed)
        .map_or(plan.data_bytes, |entry| entry.offset);
    println!("resident end {}", Bytes(prefix));
    println!("streamed     starts at {}", Bytes(streamed));
    println!("manifest     {} bytes", plan.manifest.len());
    let target = pack_target(&dir, out, &plan.model)?;
    println!("output       {}", target.display());
    println!();
    // Show the largest records first, which is where the bytes are.
    let mut rows: Vec<_> = plan.entries.iter().collect();
    rows.sort_by_key(|entry| std::cmp::Reverse(entry.bytes));
    println!(
        "{:<48} {:>4} {:>12} {:>12}",
        "record", "tier", "offset", "bytes"
    );
    for entry in rows.iter().take(12) {
        let tier = entry
            .bits
            .map_or_else(|| "16".to_string(), |b| b.to_string());
        println!(
            "{:<48} {:>4} {:>12} {:>12}",
            entry.name, tier, entry.offset, entry.bytes
        );
    }
    if manifest {
        // The body is the contract the reader will parse.
        println!();
        println!("{}", plan.manifest);
    }
    if !dry_run {
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        oxide_io::pack::write(&dir, &target, bits, cold_bits)?;
        // Stream the records back in and check them without holding the payload in RAM.
        let index = oxide_io::SlabIndex::read(&target)?;
        let reader = oxide_io::SlabReader::open_with_budget(&target, index.data_bytes)?;
        index.verify_with(&reader)?;
        println!();
        println!(
            "wrote        {} ({} bytes)",
            target.display(),
            std::fs::metadata(&target)?.len()
        );
        println!(
            "verified     {} tensors · {} payload bytes",
            index.tensors.len(),
            index.data_bytes
        );
        // A slab alone cannot be served, so bundle the tiny metadata files.
        if let Some(out_dir) = target.parent() {
            if out_dir != dir {
                let mut copied = 0;
                for name in [
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "generation_config.json",
                    "chat_template.jinja",
                ] {
                    let source = dir.join(name);
                    if source.is_file() {
                        std::fs::copy(&source, out_dir.join(name))?;
                        copied += 1;
                    }
                }
                if copied > 0 {
                    println!("bundled      {copied} config file(s)");
                }
            }
        }
    }
    Ok(())
}

/// Namespace for artifacts Oxide publishes; the store mirrors `org/model`.
const OXIDE_PUBLISHER: &str = "qvonyx";

/// Resolves the slab path: an explicit directory, an explicit `.slab` file, or the Oxide store.
fn pack_target(source: &Path, out: Option<&Path>, model: &str) -> Result<PathBuf, CliError> {
    let paths = OxidePaths::discover()?;
    Ok(pack_target_in(source, out, model, &paths.models))
}

fn pack_target_in(source: &Path, out: Option<&Path>, model: &str, store: &Path) -> PathBuf {
    if let Some(out) = out {
        // A .slab suffix means the caller named the file itself.
        if out.extension().is_some_and(|ext| ext == "slab") {
            return out.to_path_buf();
        }
        return out.join("model.slab");
    }
    let name = source
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or(model);
    // The store mirrors the publisher layout: `models/qvonyx/<name>-oxide`.
    let dir = if name.ends_with("-oxide") {
        name.to_string()
    } else {
        format!("{name}-oxide")
    };
    store.join(OXIDE_PUBLISHER).join(dir).join("model.slab")
}

/// Opens the default session log unless logging was turned off.
fn select_log(log_dir: Option<&Path>, no_log: bool) -> Result<Option<RunLog>, CliError> {
    if no_log {
        return Ok(None);
    }
    let dir = match log_dir {
        Some(dir) => dir.to_path_buf(),
        None => OxidePaths::discover()?.logs,
    };
    Ok(Some(RunLog::new(dir)))
}

struct StatsInput<'a> {
    session: String,
    model: &'a str,
    path: &'a str,
    prompt_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize,
    timings: PhaseTimings,
    finish_reason: &'a str,
    input_hash: &'a str,
}

/// Builds one stats block and appends its log line when logging is on.
fn finish_stats(logger: Option<&RunLog>, input: StatsInput<'_>) -> GenerationStats {
    let mut stats = GenerationStats {
        request_id: new_request_id(),
        session_id: input.session,
        model: input.model.to_string(),
        path: input.path.to_string(),
        prompt_tokens: input.prompt_tokens,
        completion_tokens: input.completion_tokens,
        reasoning_tokens: input.reasoning_tokens,
        prefill: input.timings.prefill,
        decode: input.timings.decode,
        ttft: input.timings.ttft,
        total: input.timings.total,
        finish_reason: input.finish_reason.to_string(),
        log_file: None,
    };
    if let Some(logger) = logger {
        let record = stats.record(input.input_hash, "cli", false);
        // A log failure is reported but never hides a finished generation.
        match logger.append(&record) {
            Ok(path) => stats.log_file = Some(path),
            Err(error) => eprintln!("warning: run log failed: {error}"),
        }
    }
    stats
}

fn print_stats(stats: &GenerationStats) {
    println!(
        "stats        PP TPS {:.1} ({} tok / {:.1} ms) · TG TPS {:.1} ({} tok / {:.1} ms)",
        stats.pp_tps(),
        stats.prompt_tokens,
        stats.prefill_ms(),
        stats.tg_tps(),
        stats.completion_tokens,
        stats.decode_ms()
    );
    let ending = if stats.finish_reason == "eos" || stats.finish_reason == "stop" {
        "stop"
    } else {
        "end"
    };
    println!(
        "             TTFT {:.1} ms · total {:.1} ms · {ending} {}",
        stats.ttft_ms(),
        stats.total_ms(),
        stats.finish_reason
    );
    if let Some(path) = &stats.log_file {
        println!("log          {}", path.display());
    }
}

fn generate(
    slab: &Path,
    config: &Path,
    prompt: &str,
    max_tokens: usize,
    eos: Option<u32>,
    session: Option<&str>,
    logger: Option<&RunLog>,
) -> Result<(), CliError> {
    let tokenizer = Tokenizer::from_dir(config)?;
    // The config owns the stop set; the flag only overrides it.
    let stop_tokens: Vec<u32> = if let Some(id) = eos {
        vec![id]
    } else {
        let from_config = ModelConfig::from_dir(config)
            .map(|model| model.eos_token_ids())
            .unwrap_or_default();
        if from_config.is_empty() {
            tokenizer.token_to_id("<|im_end|>").into_iter().collect()
        } else {
            from_config
        }
    };
    let prompt_ids = tokenizer.encode(prompt)?;
    println!("slab         {}", slab.display());
    println!("prompt       {} token id(s)", prompt_ids.len());
    println!(
        "eos          {}",
        if stop_tokens.is_empty() {
            "none".to_string()
        } else {
            stop_tokens
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",")
        }
    );

    // Same slot engine and sampler that `run` and `serve` use.
    let model_config = ModelConfig::from_dir(config)?;
    let reference = ReferenceConfig::from_model_config(&model_config)?;
    let model_name = config
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("slab")
        .to_string();
    let (reasoning_open_token, reasoning_close_token) = reasoning_markers(&tokenizer);
    let decode_tokenizer = tokenizer.clone();
    let decode: oxide_serve::Decoder = Arc::new(move |ids: &[u32]| {
        decode_tokenizer
            .decode_skip_special(ids)
            .unwrap_or_else(|_| decode_tokenizer.decode_lossy(ids))
    });
    let wanted = prompt_ids.len() + max_tokens + 8;
    let limit = model_config.max_position_embeddings;
    let max_context = if limit == 0 {
        wanted.max(8192)
    } else {
        wanted.min(limit)
    };
    let mut engine = oxide_serve::Engine::start(oxide_serve::EngineConfig {
        capacity: 1,
        max_context,
        seed: 0,
        model: reference,
        checkpoint: Some(config.to_path_buf()),
        slab: Some(slab.to_path_buf()),
        stop_tokens,
        decode,
        path: "slab".to_string(),
        model_name,
        run_log: logger.cloned().map(Arc::new),
        reasoning_open_token,
        reasoning_close_token,
        ..oxide_serve::EngineConfig::default()
    })?;

    let session_id = session.map_or_else(|| new_session_id("cli"), ToString::to_string);
    let request = oxide_serve::Generate {
        prompt: prompt_ids,
        max_tokens,
        sampling: SamplerConfig::default(),
        stop: Vec::new(),
        reasoning: false,
        reasoning_budget: None,
        resume: None,
        request_id: new_request_id(),
        session_id,
        transport: "cli".to_string(),
        streamed: true,
    };
    let events = engine.handle().generate(request)?;
    let mut text = String::new();
    let mut ids = Vec::new();
    let mut ended = "length";
    let mut stats = None;
    while let Ok(event) = events.recv() {
        match event {
            oxide_serve::Event::Chunk { text: chunk, .. } => {
                print!("{chunk}");
                std::io::stdout().flush()?;
                text.push_str(&chunk);
            }
            oxide_serve::Event::Done {
                reason,
                ids: done_ids,
                stats: done,
                ..
            } => {
                ended = reason.label();
                ids = done_ids;
                stats = done;
            }
        }
    }
    println!();
    println!("generated    {} token(s)", ids.len());
    println!("ended        {ended}");
    let id_text: Vec<String> = ids.iter().map(u32::to_string).collect();
    println!("ids          {}", id_text.join(" "));
    println!("text         {text}");
    if let Some(stats) = stats {
        print_stats(&stats);
    }
    engine.shutdown();
    Ok(())
}

fn conform(path: &Path, prompts: &Path, out: &Path) -> Result<(), CliError> {
    // One model, reset per prompt, so the cache never crosses prompts.
    let dir = model_dir(path);
    let raw = std::fs::read(prompts)?;
    let prompts: Vec<Vec<u32>> = serde_json::from_slice(&raw)
        .map_err(|error| oxide_io::IoError::Config(format!("prompts: {error}")))?;
    let mut model = ReferenceModel::from_checkpoint(&dir)?;
    let vocab = model.config().vocab;
    let mut dump: Vec<f32> = Vec::new();
    let mut rows = 0usize;
    for (index, prompt) in prompts.iter().enumerate() {
        model.reset();
        // Every position scores the next token, so all positions are rows.
        for &token in prompt {
            let logits = model.forward(token)?;
            dump.extend_from_slice(&logits);
            rows += 1;
        }
        println!("prompt {index}: {} tokens", prompt.len());
    }
    let mut bytes = Vec::with_capacity(dump.len() * 4);
    for value in dump {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(out, bytes)?;
    println!("rows {rows} · vocab {vocab} · bytes {}", rows * vocab * 4);
    Ok(())
}

fn conform_check(
    candidate: &Path,
    reference: &Path,
    vocab: usize,
    min_top1: f64,
    max_kl: f64,
    out: &Path,
) -> Result<(), CliError> {
    let read = |path: &Path| -> Result<Vec<f32>, CliError> {
        let bytes = std::fs::read(path)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    };
    let candidate = read(candidate)?;
    let reference = read(reference)?;
    if candidate.len() != reference.len() || candidate.len() % vocab != 0 {
        return Err(CliError::Unsupported(format!(
            "dumps are {} and {} values, not equal rows of {vocab}",
            candidate.len(),
            reference.len()
        )));
    }
    let rows = candidate.len() / vocab;
    let mut top1 = 0usize;
    let mut kls = Vec::with_capacity(rows);
    // Every row contributes one top-1 vote and one symmetric-free KL.
    for row in 0..rows {
        let start = row * vocab;
        let want = &reference[start..start + vocab];
        let got = &candidate[start..start + vocab];
        if argmax_row(want) == argmax_row(got) {
            top1 += 1;
        }
        kls.push(kl(want, got));
    }
    let mean = kls.iter().sum::<f64>() / rows as f64;
    let mut sorted = kls.clone();
    sorted.sort_by(f64::total_cmp);
    let p99 = sorted[(rows * 99 / 100).min(rows - 1)];
    let rate = top1 as f64 / rows as f64;
    // The band is a floor, so a bad run fails here rather than in review.
    if rate < min_top1 || mean > max_kl {
        return Err(CliError::Floor(format!(
            "top1 {rate:.4} < {min_top1:.4} or mean KL {mean:.6} > {max_kl:.6}"
        )));
    }
    let report = serde_json::json!({
        "rows": rows,
        "vocab": vocab,
        "top1_matches": top1,
        "top1_rate": rate,
        "top1_band": min_top1,
        "mean_kl": mean,
        "kl_band": max_kl,
        "p99_kl": p99,
        "max_kl": sorted[rows - 1],
    });
    let body = serde_json::to_vec_pretty(&report)
        .map_err(|error| oxide_io::IoError::Config(format!("report: {error}")))?;
    std::fs::write(out, body)?;
    println!(
        "rows {rows} · top1 {top1}/{rows} ({:.4}) · mean KL {mean:.6} · p99 KL {p99:.6}",
        top1 as f64 / rows as f64
    );
    Ok(())
}

fn argmax_row(row: &[f32]) -> usize {
    let mut best = 0usize;
    let mut value = f32::NEG_INFINITY;
    for (index, &candidate) in row.iter().enumerate() {
        if candidate > value {
            value = candidate;
            best = index;
        }
    }
    best
}

fn kl(want: &[f32], got: &[f32]) -> f64 {
    // Stable log-softmax on both arms, then the sum of p * log(p/q).
    let lse = |row: &[f32]| -> f64 {
        let max = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let sum: f64 = row
            .iter()
            .map(|&value| (f64::from(value) - max).exp())
            .sum();
        max + sum.ln()
    };
    let want_lse = lse(want);
    let got_lse = lse(got);
    want.iter()
        .zip(got)
        .map(|(&p, &q)| {
            let reference = f64::from(p) - want_lse;
            let candidate = f64::from(q) - got_lse;
            reference.exp() * (reference - candidate)
        })
        .sum()
}

fn inspect(path: &Path) -> Result<(), CliError> {
    let dir = model_dir(path);
    let config = ModelConfig::from_dir(&dir)?;
    println!("model        {}", config.summary());
    println!(
        "parameters   ~{:.1}B",
        config.params_estimate() as f64 / 1e9
    );
    if let Some(quant) = &config.quantization {
        println!(
            "quantization {} bit · group {} · {}",
            quant.bits,
            quant.group_size,
            quant.mode_name()
        );
    }
    if let Some(rope) = &config.rope_scaling {
        println!("rope         {rope}");
    }

    let shards = shards_of(path)?;
    let mut total = Bytes::ZERO;
    println!();
    println!("{:<48} {:>8} {:>12}", "shard", "tensors", "bytes");
    for shard in &shards {
        let header = SafetensorsHeader::read_from(shard)?;
        let bytes = Bytes(header.total_data_bytes());
        total = total.saturating_add(bytes);
        println!(
            "{:<48} {:>8} {:>12}",
            shard.file_name().map_or_else(
                || shard.display().to_string(),
                |n| n.to_string_lossy().into()
            ),
            header.tensors().len(),
            bytes
        );
    }
    println!("{:<48} {:>8} {:>12}", "total", shards.len(), total);

    let fingerprint = ModelFingerprint::from_path(path)?;
    println!();
    println!("fingerprint  {}", fingerprint.summary());
    let graph = &fingerprint.structure.graph;
    println!(
        "graph        qk_norm {} · bias {} · act {} · window {} · shared {} · hyper {} · loops {} · theta {}",
        graph.qk_norm,
        graph.attention_bias,
        graph.activation.as_deref().unwrap_or("none"),
        graph
            .attention_window
            .map_or_else(|| "none".to_string(), |w| w.to_string()),
        graph.shared_experts,
        graph.hyper_connections,
        graph.loops,
        graph.rope_theta.as_deref().unwrap_or("none"),
    );
    let report = code_path_report(&fingerprint, false);
    println!("{}", report.render());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn plan(
    path: &Path,
    ram: Option<&str>,
    ctx: &str,
    bits: Option<u8>,
    batch: u32,
    max_memory: Option<&str>,
    max_metal: Option<&str>,
    slots: Option<usize>,
    draft: Option<&Path>,
) -> Result<(), CliError> {
    let mut input = estimate_input(ram, ctx, bits, batch)?;
    input.limits = memory_limits(max_memory, max_metal)?;
    let estimate = LoadEstimate::from_path(path, input)?;
    println!("{estimate}");
    if let Some(slots) = slots {
        print_streamed(&estimate, slots);
    }
    let strategy = ResidencyStrategy::from_estimate(&estimate);
    if let Err(reason) = strategy.validate() {
        println!("residency    invalid: {reason}");
    } else {
        println!("{strategy}");
    }
    println!();
    let snapshot = MemorySnapshot::from_estimate(&estimate);
    println!("{}", snapshot.render());
    for note in &estimate.notes {
        println!("note         {note}");
    }
    // The draft is resident alongside the target, so plan charges it too.
    let mut refusal = estimate.refusal();
    if let Some(draft) = draft {
        let config = Dflash2Config::from_dir(draft)?;
        let draft_bytes = Bytes(config.resident_bytes(estimate.config.vocab_size));
        let combined = snapshot.used().saturating_add(draft_bytes);
        println!(
            "draft        dflash2 block {} · {} layer(s) · taps {:?} · {draft_bytes}",
            config.block, config.layers, config.taps
        );
        println!(
            "resident     {combined} with draft against {budget} budget",
            budget = snapshot.budget
        );
        if combined > snapshot.budget {
            refusal = Some(format!(
                "draft does not fit: {combined} over {budget}",
                budget = snapshot.budget
            ));
        }
    }
    let fingerprint = ModelFingerprint::from_path(path)?;
    println!();
    println!("fingerprint  {}", fingerprint.summary());
    let report = code_path_report(&fingerprint, false);
    println!("{}", report.render());
    // A requested cap that cannot hold the model is a refusal, not a warning.
    if let Some(refusal) = refusal {
        println!("refusal      {refusal}");
        return Err(CliError::Unsupported(refusal));
    }
    Ok(())
}

/// Prints the step arena and the host cache headroom for a slot count.
fn print_streamed(estimate: &LoadEstimate, slots: usize) {
    let Some(experts) = estimate.config.num_experts.filter(|count| *count > 0) else {
        println!("streamed     no routed experts; slots have no effect");
        return;
    };
    // Arena bytes scale with slots, not layers, because the plan stores per-expert bytes once.
    let arena = Bytes(
        estimate
            .weights
            .experts
            .0
            .saturating_div(experts as u64)
            .saturating_mul(slots as u64),
    );
    let reserve = Bytes(512 << 20);
    let headroom = estimate
        .budget
        .saturating_sub(estimate.resident_required)
        .saturating_sub(arena)
        .saturating_sub(reserve);
    println!(
        "streamed     arena {arena} ({slots} slots/layer), host cache headroom {headroom} of {budget} after {reserve} reserve",
        budget = estimate.budget
    );
    let total = estimate
        .resident_required
        .saturating_add(arena)
        .saturating_add(headroom);
    println!(
        "reconcile    resident {resident} + arena {arena} + cache {headroom} = {total} of {budget}",
        resident = estimate.resident_required,
        budget = estimate.budget
    );
}

/// Parses both memory caps, defaulting the process cap to installed RAM.
fn memory_limits(
    max_memory: Option<&str>,
    max_metal: Option<&str>,
) -> Result<Option<MemoryLimits>, CliError> {
    if max_memory.is_none() && max_metal.is_none() {
        return Ok(None);
    }
    let process = if let Some(value) = max_memory {
        parse_size(value).ok_or_else(|| CliError::Size(value.to_string()))?
    } else {
        // A Metal-only cap must not silently raise the process budget.
        let ram = installed_ram();
        Bytes((ram.0 as f64 * f64::from(EstimateInput::default().reserve_fraction)) as u64)
    };
    let metal = match max_metal {
        Some(value) => Some(parse_size(value).ok_or_else(|| CliError::Size(value.to_string()))?),
        None => None,
    };
    Ok(Some(MemoryLimits::new(process, metal)))
}

/// Host facts that gate code-path selection.
fn host_registry_key(fingerprint: &ModelFingerprint) -> RegistryKey {
    let (gpu_family, metal_major) = match oxide_metal::Device::system_default() {
        Ok(device) => (device.info().family.as_str().to_string(), 4),
        Err(_) => ("unknown".to_string(), 4),
    };
    RegistryKey::from_fingerprint(fingerprint, gpu_family, metal_major, os_major())
}

fn os_major() -> u32 {
    std::process::Command::new("sw_vers")
        .arg("-productVersion")
        .output()
        .ok()
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .and_then(|version| {
            version
                .trim()
                .split('.')
                .next()
                .and_then(|major| major.parse().ok())
        })
        .unwrap_or(0)
}

fn code_path_report(
    fingerprint: &ModelFingerprint,
    allow_reference_fallback: bool,
) -> SelectionReport {
    Registry::builtin().select(&host_registry_key(fingerprint), allow_reference_fallback)
}

/// Marker ids a tokenizer marks special, which decode drops and the engine must read by id.
fn reasoning_markers(tokenizer: &Tokenizer) -> (Option<u32>, Option<u32>) {
    let special = |text: &str| {
        tokenizer
            .token_to_id(text)
            .filter(|id| tokenizer.is_special(*id))
    };
    (special("\u{3C}think\u{3E}"), special("\u{3C}/think\u{3E}"))
}

#[allow(clippy::too_many_arguments)]
fn run_checkpoint(
    path: &Path,
    prompt: &str,
    max_tokens: usize,
    seed: u64,
    stops: &[String],
    spec: Option<usize>,
    draft: DraftKind,
    draft_dir: Option<&Path>,
    session: Option<&str>,
    logger: Option<&RunLog>,
) -> Result<(), CliError> {
    let dir = model_dir(path);
    let model_config = ModelConfig::from_dir(&dir)?;
    if spec.is_some() && !model_config.model_type.contains("qwen4") {
        // Speculative decoding travels with the tiny graph session for now.
        return Err(CliError::Unsupported(
            "--spec is available on the reference demo only".into(),
        ));
    }
    let slab = if path.extension().is_some_and(|ext| ext == "slab") {
        Some(path.to_path_buf())
    } else {
        let candidate = dir.join("model.slab");
        candidate.is_file().then_some(candidate)
    };
    if model_config.quantization.is_none() && slab.is_none() {
        return Err(CliError::Unsupported(
            "no checkpoint weights here; rerun with --reference-demo".into(),
        ));
    }

    let tokenizer = Tokenizer::from_dir(&dir)?;
    let prompt_ids = tokenizer.encode(prompt)?;
    let is_qwen4 = model_config.model_type.contains("qwen4");
    if is_qwen4 && slab.is_some() {
        return Err(CliError::Unsupported(
            "Qwen4 slab loading is not implemented; point at the source checkpoint".into(),
        ));
    }
    if is_qwen4 {
        println!("path         moe256x8-gdn/hc4+ple/affine4-g64-affine@apple9/v1 (Qwen4 runtime)");
    } else {
        println!("path         reference/dense-attention (shared slot engine)");
    }
    println!(
        "tokenizer    HF BPE · {} vocab · {} prompt id(s)",
        tokenizer.vocab_size(),
        prompt_ids.len()
    );
    println!("prompt       {prompt}");

    if is_qwen4 && let Some(depth) = spec {
        // Exact verification emits only target tokens, so output equals plain greedy.
        let config = SpecConfig {
            depth,
            verifier: Verifier::Exact,
            greedy_tail: true,
        };
        let (model, proposer): (oxide_engine::qwen4::Qwen4Model, Box<dyn Proposer>) = match draft {
            DraftKind::Ngram => (
                oxide_engine::qwen4::Qwen4Model::load(&dir)?,
                Box::new(NgramProposer::new(4, 2, depth.max(1))),
            ),
            DraftKind::Dflash2 => {
                let draft_path = draft_dir.map_or_else(|| dir.join("draft"), Path::to_path_buf);
                let draft_config = Dflash2Config::from_dir(&draft_path)?;
                // The target has to plan a tap for every layer the draft reads.
                let model =
                    oxide_engine::qwen4::Qwen4Model::load_with_taps(&dir, &draft_config.taps)?;
                let weights = model.weights();
                let proposer = Dflash2Proposer::load(&draft_path, weights)?;
                println!(
                    "draft        dflash2 block {} · {:.2} MiB · taps {:?} · mask {}",
                    draft_config.block,
                    proposer.bytes() as f64 / (1024.0 * 1024.0),
                    draft_config.taps,
                    draft_config.mask
                );
                (model, Box::new(proposer))
            }
        };
        let mut decoder = SpecDecoder::new(model, proposer, config)?;
        match draft {
            DraftKind::Ngram => {
                println!("spec         depth {depth} · exact verifier · n-gram proposer");
            }
            DraftKind::Dflash2 => {
                println!("spec         depth {depth} · exact verifier · dflash2 proposer");
            }
        }
        let started = std::time::Instant::now();
        let generated = decoder.run(&prompt_ids, max_tokens)?;
        let elapsed = started.elapsed().as_secs_f64();
        let mut stop_tokens = model_config.eos_token_ids();
        if stop_tokens.is_empty() {
            if let Some(id) = tokenizer.token_to_id("<|im_end|>") {
                stop_tokens.push(id);
            }
        }
        let mut emitted_tokens = Vec::new();
        for token in generated {
            if stop_tokens.contains(&token) {
                break;
            }
            emitted_tokens.push(token);
        }
        let text = tokenizer
            .decode_skip_special(&emitted_tokens)
            .unwrap_or_else(|_| tokenizer.decode_lossy(&emitted_tokens));
        println!();
        println!("output       {text}");
        let stats = decoder.stats();
        println!(
            "spec         {} cycle(s) · {} drafted · {} accepted ({:.1}%) · {} rejected cycle(s) · {:.2} token(s)/cycle",
            stats.cycles,
            stats.drafted,
            stats.accepted,
            stats.acceptance() * 100.0,
            stats.rejected,
            stats.tokens_per_cycle()
        );
        if stats.draft_ns > 0 {
            println!(
                "cycle        draft {:.2} ms · verify {:.2} ms",
                stats.draft_ns as f64 / stats.cycles.max(1) as f64 / 1e6,
                stats.verify_ns as f64 / stats.cycles.max(1) as f64 / 1e6
            );
        }
        println!(
            "decode       {:.1} tok/s over {:.2} s · {} token(s)",
            emitted_tokens.len() as f64 / elapsed.max(0.001),
            elapsed,
            emitted_tokens.len()
        );
        return Ok(());
    }

    let (reference, shared) = if is_qwen4 {
        let weights = Arc::new(oxide_engine::qwen4::Qwen4Weights::load(&dir)?);
        (
            ReferenceConfig::tiny(),
            Some(oxide_serve::SharedModel::Qwen4(weights)),
        )
    } else {
        (ReferenceConfig::from_model_config(&model_config)?, None)
    };
    let mut stop_tokens = model_config.eos_token_ids();
    if stop_tokens.is_empty() {
        if let Some(id) = tokenizer.token_to_id("<|im_end|>") {
            stop_tokens.push(id);
        }
    }
    let model_name = dir
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("model")
        .to_string();
    let (reasoning_open_token, reasoning_close_token) = reasoning_markers(&tokenizer);
    let decode_tokenizer = tokenizer.clone();
    let decode: oxide_serve::Decoder = Arc::new(move |ids: &[u32]| {
        decode_tokenizer
            .decode_skip_special(ids)
            .unwrap_or_else(|_| decode_tokenizer.decode_lossy(ids))
    });
    // Reserve the prompt and the requested output, capped by the checkpoint.
    let wanted = prompt_ids.len() + max_tokens + 8;
    let limit = model_config.max_position_embeddings;
    let max_context = if limit == 0 {
        wanted.max(8192)
    } else {
        wanted.min(limit)
    };
    let mut engine = oxide_serve::Engine::start(oxide_serve::EngineConfig {
        capacity: 1,
        max_context,
        seed,
        model: reference,
        checkpoint: Some(dir),
        slab,
        stop_tokens,
        decode,
        path: if is_qwen4 {
            "moe256x8-gdn".to_string()
        } else {
            "reference".to_string()
        },
        model_name,
        run_log: logger.cloned().map(Arc::new),
        shared,
        reasoning_open_token,
        reasoning_close_token,
        ..oxide_serve::EngineConfig::default()
    })?;

    let session_id = session.map_or_else(|| new_session_id("cli"), ToString::to_string);
    let request = oxide_serve::Generate {
        prompt: prompt_ids,
        max_tokens,
        sampling: SamplerConfig {
            seed,
            ..SamplerConfig::default()
        },
        stop: stops.to_vec(),
        reasoning: false,
        reasoning_budget: None,
        resume: None,
        request_id: new_request_id(),
        session_id,
        transport: "cli".to_string(),
        streamed: true,
    };
    let events = engine.handle().generate(request)?;
    print!("output       ");
    let mut stats = None;
    while let Ok(event) = events.recv() {
        match event {
            oxide_serve::Event::Chunk { text, .. } => {
                print!("{text}");
                std::io::stdout().flush()?;
            }
            oxide_serve::Event::Done { stats: done, .. } => stats = done,
        }
    }
    println!();
    if let Some(stats) = stats {
        print_stats(&stats);
    }
    engine.shutdown();
    Ok(())
}

// The flags map one-to-one onto the `run` argument group; grouping them into a
// struct would only move the same list one line up.
#[allow(clippy::too_many_arguments)]
fn run_model(
    path: &Path,
    prompt: &str,
    max_tokens: usize,
    allow_reference_fallback: bool,
    reference_demo: bool,
    seed: u64,
    stops: &[String],
    spec: Option<usize>,
    draft: DraftKind,
    draft_dir: Option<&Path>,
    session: Option<&str>,
    logger: Option<&RunLog>,
) -> Result<(), CliError> {
    let fingerprint = ModelFingerprint::from_path(path)?;
    println!("fingerprint  {}", fingerprint.summary());
    let report = code_path_report(&fingerprint, allow_reference_fallback);
    println!("{}", report.render());
    if report.is_refused() {
        let detail = report
            .mismatches
            .iter()
            .map(|m| format!("{}: offered {} · needs {}", m.field, m.offered, m.wanted))
            .collect::<Vec<_>>()
            .join("; ");
        return Err(CliError::Unsupported(format!(
            "no code path for `{}` ({detail})",
            fingerprint.arch
        )));
    }
    let Some(id) = report.chosen_id() else {
        return Err(CliError::Unsupported(
            "selection produced no code path".into(),
        ));
    };
    if id == "moe256x8-gdn/hc4+ple/affine4-g64-affine@apple9/v1" {
        return run_checkpoint(
            path, prompt, max_tokens, seed, stops, spec, draft, draft_dir, session, logger,
        );
    }
    if id != "reference/dense-attention/any@any/v1" {
        return Err(CliError::Unsupported(format!(
            "code path `{id}` is registered but not implemented yet"
        )));
    }
    if !reference_demo {
        return run_checkpoint(
            path, prompt, max_tokens, seed, stops, spec, draft, draft_dir, session, logger,
        );
    }

    let mut graph = GraphSession::new(
        ReferenceConfig::tiny(),
        256,
        seed,
        SamplerConfig {
            seed,
            ..SamplerConfig::default()
        },
    )?;

    // A real tokenizer is used when the checkpoint ships one. The tiny
    // reference vocabulary is 128 tokens, so ids are folded into range: this
    // makes tokenization real without pretending the tiny model knows words.
    let tokenizer = Tokenizer::from_dir(&model_dir(path)).ok();
    let vocab = ReferenceConfig::tiny().vocab as u32;
    let tokens: Vec<u32> = match &tokenizer {
        Some(tokenizer) => tokenizer
            .encode(prompt)?
            .into_iter()
            .map(|id| id % vocab)
            .collect(),
        None => prompt.bytes().map(|byte| u32::from(byte & 0x7f)).collect(),
    };

    println!(
        "path         reference/dense-attention (tiny CPU model) · {} nodes · arena {} of {} f32",
        graph.node_count(),
        graph.arena_len(),
        graph.scratch_naive_len()
    );
    match &tokenizer {
        Some(tokenizer) => println!(
            "tokenizer    HF BPE · {} vocab · {} prompt id(s) folded into {vocab}",
            tokenizer.vocab_size(),
            tokens.len()
        ),
        None => println!("tokenizer    none (byte-level demo mapping)"),
    }
    println!("prompt       {prompt}");
    if let Some(depth) = spec {
        return run_spec(
            prompt,
            &tokens,
            max_tokens,
            seed,
            depth,
            tokenizer.as_ref(),
            stops,
            session,
            logger,
        );
    }
    print!("output       ");
    let mut rendered = String::new();
    let render = |token: u32| {
        if let Some(tokenizer) = &tokenizer {
            tokenizer.decode_lossy(&[token])
        } else {
            let byte = (token & 0x7f) as u8;
            if (0x20..0x7f).contains(&byte) {
                (byte as char).to_string()
            } else {
                ".".to_string()
            }
        }
    };
    let mut matcher = StopSequences::new(stops.iter().cloned());
    let stopped = !matcher.is_empty();
    let (generated, timings) = graph.stream_with_timing(
        &tokens,
        max_tokens,
        None,
        if stopped { Some(&mut matcher) } else { None },
        |token| {
            let text = render(token);
            rendered.push_str(&text);
            print!("{text}");
            let _ = std::io::stdout().flush();
        },
    )?;
    println!();
    if tokenizer.is_some() {
        println!("decoded      {rendered:?}");
    }
    let reason = if stopped && generated.len() < max_tokens {
        "stop"
    } else {
        "length"
    };
    let session_id = session.map_or_else(|| new_session_id("cli"), ToString::to_string);
    let stats = finish_stats(
        logger,
        StatsInput {
            session: session_id,
            model: &format!("reference-tiny/{}", fingerprint.arch),
            path: "reference/dense-attention",
            prompt_tokens: tokens.len(),
            completion_tokens: generated.len(),
            reasoning_tokens: 0,
            timings,
            finish_reason: reason,
            input_hash: &hash_tokens(&tokens),
        },
    );
    print_stats(&stats);
    if stopped {
        println!("stop         {} sequence(s) armed", stops.len());
    }
    println!("seed         {seed} · greedy · deterministic");
    Ok(())
}

fn list(ram: Option<&str>) -> Result<(), CliError> {
    let paths = OxidePaths::discover()?;
    let models = paths.discover_models();
    if models.is_empty() {
        println!(
            "no models found in {} or {}",
            paths.models.display(),
            paths.hf_cache.display()
        );
        return Ok(());
    }
    let ram = match ram {
        Some(value) => parse_size(value).ok_or_else(|| CliError::Size(value.to_string()))?,
        None => installed_ram(),
    };
    println!("{:<40} {:>8}  {:<12} prediction", "model", "size", "fit");
    for entry in models {
        let input = EstimateInput {
            ram,
            ..EstimateInput::default()
        };
        match LoadEstimate::from_path(&entry.path, input) {
            Ok(estimate) => println!(
                "{:<40} {:>8}  {:<12} {}",
                entry.name,
                entry.size,
                estimate.fit.badge(),
                estimate.verdict_line()
            ),
            Err(err) => println!("{:<40} {:>8}  error: {err}", entry.name, entry.size),
        }
    }
    Ok(())
}

fn estimate_input(
    ram: Option<&str>,
    ctx: &str,
    bits: Option<u8>,
    batch: u32,
) -> Result<EstimateInput, CliError> {
    let ram = match ram {
        Some(value) => parse_size(value).ok_or_else(|| CliError::Size(value.to_string()))?,
        None => installed_ram(),
    };
    if let Some(bits) = bits {
        if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
            return Err(CliError::Bits(bits));
        }
    }
    Ok(EstimateInput {
        ram,
        context: parse_context(ctx)?,
        batch,
        bits_override: bits,
        ..EstimateInput::default()
    })
}

fn parse_context(value: &str) -> Result<u32, CliError> {
    let trimmed = value.trim();
    let upper = trimmed.to_ascii_uppercase();
    let (number, multiplier) = match upper.strip_suffix('K') {
        Some(number) => (number, 1024u32),
        None => match upper.strip_suffix('M') {
            Some(number) => (number, 1024 * 1024),
            None => (upper.as_str(), 1),
        },
    };
    number
        .parse::<u32>()
        .ok()
        .and_then(|n| n.checked_mul(multiplier))
        .ok_or_else(|| CliError::Context(value.to_string()))
}

#[allow(clippy::too_many_arguments)]
fn frontend_runtime() -> Result<tokio::runtime::Runtime, CliError> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|error| CliError::Frontend(format!("runtime: {error}")))
}

async fn connect_frontend(
    model: Option<&str>,
    port: Option<u16>,
    server: Option<&str>,
) -> Result<(oxide_client::Client, OxidePaths), CliError> {
    let paths = OxidePaths::discover()?;
    paths.ensure()?;
    let mut config = oxide_client::ClientConfig::new()
        .with_paths(paths.clone())
        .with_port(port.unwrap_or(1234));
    if let Some(url) = server {
        config = config.with_base_url(url);
    }
    let client = if server.is_some() {
        oxide_client::Client::connect_or_spawn_with("", config)
            .await
            .map_err(|error| CliError::Frontend(error.to_string()))?
    } else if let Some(query) = model {
        oxide_client::Client::connect_or_spawn_with(query, config)
            .await
            .map_err(|error| CliError::Frontend(error.to_string()))?
    } else if let Some(found) = oxide_client::find_server(&paths, port)
        .await
        .map_err(|error| CliError::Frontend(error.to_string()))?
    {
        oxide_client::Client::attach(found.base_url)
            .map_err(|error| CliError::Frontend(error.to_string()))?
    } else {
        let entries = paths.discover_models();
        let first = entries.first().ok_or_else(|| {
            CliError::Frontend("no local models found; pass --model or start oxide serve".into())
        })?;
        oxide_client::Client::connect_or_spawn_with(&first.name, config)
            .await
            .map_err(|error| CliError::Frontend(error.to_string()))?
    };
    if let Some(query) = model {
        let resolved = paths
            .resolve_model(query)
            .map_err(|error| CliError::Frontend(error.to_string()))?;
        let want = resolved.path.display().to_string();
        let meta = client
            .meta()
            .await
            .map_err(|error| CliError::Frontend(error.to_string()))?;
        let active_matches = meta
            .active()
            .is_some_and(|active| active.path == want && active.status != "error");
        if !active_matches {
            client
                .load_model(query, None, None)
                .await
                .map_err(|error| CliError::Frontend(error.to_string()))?;
        }
    }
    Ok((client, paths))
}

fn web_command(
    model: Option<&str>,
    port: Option<u16>,
    server: Option<&str>,
    no_open: bool,
    ui_port: Option<u16>,
) -> Result<(), CliError> {
    let runtime = frontend_runtime()?;
    runtime.block_on(async {
        let (client, paths) = connect_frontend(model, port, server).await?;
        let host = oxide_ui::UiHost::start(oxide_ui::UiHostConfig {
            paths: Some(paths),
            server_url: Some(client.server_url().to_string()),
            port: ui_port,
        })
        .await
        .map_err(|error| CliError::Frontend(error.to_string()))?;
        println!("Oxide web {}", host.local_url());
        if no_open {
            println!("Open {}", host.url);
        } else {
            host.open_browser()
                .map_err(|error| CliError::Frontend(error.to_string()))?;
        }
        let _ = tokio::signal::ctrl_c().await;
        host.shutdown().await;
        if let Err(error) = client.shutdown() {
            eprintln!("warning: {error}");
        }
        Ok(())
    })
}

fn tui_command(
    model: Option<&str>,
    port: Option<u16>,
    server: Option<&str>,
    no_spawn: bool,
) -> Result<(), CliError> {
    let options = oxide_tui::TuiOptions {
        server: server.map(str::to_string),
        port: port.unwrap_or(oxide_tui::DEFAULT_SERVER_PORT),
        model: model.map(str::to_string),
        no_spawn,
        oxide_bin: None,
    };
    oxide_tui::run(options).map_err(|error| CliError::Frontend(error.to_string()))
}

fn gui_command(
    model: Option<&str>,
    port: Option<u16>,
    server: Option<&str>,
) -> Result<(), CliError> {
    let current = std::env::current_exe()
        .map_err(|error| CliError::Frontend(format!("cannot locate oxide binary: {error}")))?;
    let sibling = current
        .parent()
        .map(|dir| dir.join("oxide-gui"))
        .filter(|path| path.is_file())
        .ok_or_else(|| CliError::Frontend("oxide-gui binary not found next to oxide".into()))?;
    let mut command = std::process::Command::new(sibling);
    if let Some(model) = model {
        command.arg("--model").arg(model);
    }
    if let Some(port) = port {
        command.arg("--port").arg(port.to_string());
    }
    if let Some(server) = server {
        command.arg("--server").arg(server);
    }
    let status = command
        .status()
        .map_err(|error| CliError::Frontend(format!("failed to start oxide-gui: {error}")))?;
    if status.success() {
        Ok(())
    } else {
        Err(CliError::Frontend(format!(
            "oxide-gui exited with {status}"
        )))
    }
}

#[allow(clippy::too_many_arguments)]
fn serve_model(
    query: Option<&str>,
    positional: Option<&Path>,
    bind: &str,
    capacity: usize,
    max_context: usize,
    seed: u64,
    allow_reference_fallback: bool,
    force_path: Option<&str>,
    max_memory: Option<&str>,
    max_metal: Option<&str>,
    logger: Option<RunLog>,
    draft: Option<&Path>,
    lora: Option<&Path>,
) -> Result<(), CliError> {
    if let Some(forced) = force_path {
        return Err(CliError::Serve(format!(
            "--force-path {forced} is diagnostics-only and is not available in serve mode"
        )));
    }
    let paths = OxidePaths::discover()?;
    let resolved = if let Some(query) = query {
        paths
            .resolve_model(query)
            .map_err(|error| CliError::Unsupported(error.to_string()))?
    } else if let Some(path) = positional {
        paths
            .resolve_model(&path.display().to_string())
            .map_err(|error| CliError::Unsupported(error.to_string()))?
    } else {
        let entries = paths.discover_models();
        let chosen = entries.first().ok_or_else(|| {
            CliError::Unsupported("no local models found; pass --model or a checkpoint path".into())
        })?;
        paths
            .resolve_model(&chosen.name)
            .map_err(|error| CliError::Unsupported(error.to_string()))?
    };
    let dir = model_dir(&resolved.path);
    if let Ok(model_config) = ModelConfig::from_dir(&dir) {
        let mut input = EstimateInput {
            context: max_context as u32,
            ..EstimateInput::default()
        };
        input.limits = memory_limits(max_memory, max_metal)?;
        let estimate = LoadEstimate::from_path(&dir, input)?;
        println!("plan         {}", estimate.verdict_line());
        if let Some(refusal) = estimate.refusal() {
            return Err(CliError::Unsupported(refusal));
        }
        if estimate.fit == FitClass::StreamOnly {
            return Err(CliError::Unsupported(format!(
                "{} does not fit: {}",
                model_config.summary(),
                estimate.fit
            )));
        }
    }
    let fingerprint = ModelFingerprint::from_path(&resolved.path)?;
    println!("fingerprint  {}", fingerprint.summary());
    let run_log = logger.map(Arc::new);
    let request = oxide_serve::LoadRequest {
        path: resolved.path.clone(),
        capacity,
        max_context,
        seed,
        allow_reference_fallback,
        draft: draft.map(Path::to_path_buf),
        lora: lora.map(Path::to_path_buf),
        run_log: run_log.clone(),
    };
    let loaded =
        oxide_serve::load_model(&request).map_err(|error| CliError::Serve(error.to_string()))?;
    println!("model        {}", loaded.model_name);
    println!("template     {}", loaded.chat_template.label());
    if let Some(draft) = &loaded.draft {
        println!("draft        {}", draft.display());
    }
    if let Some(lora) = &loaded.lora {
        println!("lora         {}", lora.display());
    }
    let bind: std::net::SocketAddr = bind.parse().map_err(|error| {
        CliError::Unsupported(format!("invalid bind address `{bind}`: {error}"))
    })?;
    let paths_for_server = paths.clone();
    let defaults = oxide_serve::LoadDefaults {
        capacity,
        max_context,
        seed,
        allow_reference_fallback,
        run_log,
    };
    let server = oxide_serve::Server::from_loaded(loaded, bind, Some(paths_for_server), defaults)
        .map_err(|error| CliError::Serve(error.message))?;
    println!(
        "serve        {bind} · {capacity} slot(s) · {max_context} context · {}",
        if max_context > 0 { "ready" } else { "empty" }
    );
    oxide_serve::serve_server_blocking(server, bind)
        .map_err(|error| CliError::Serve(error.to_string()))
}

fn model_dir(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent().unwrap_or(Path::new(".")).to_path_buf()
    }
}

fn shards_of(path: &Path) -> Result<Vec<PathBuf>, CliError> {
    let dir = model_dir(path);
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut shards = Vec::new();
    for entry in std::fs::read_dir(&dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "safetensors") {
            shards.push(path);
        }
    }
    shards.sort();
    Ok(shards)
}

/// Streams the reference path through the speculative decoder.
///
/// `depth == 0` runs [`SpecConfig::off`], which is the plain greedy loop inside
/// the same driver: that is what makes `--spec 0` a byte-identical comparison
/// against the default path rather than a second implementation to trust.
#[allow(clippy::too_many_arguments)]
fn run_spec(
    prompt: &str,
    tokens: &[u32],
    max_tokens: usize,
    seed: u64,
    depth: usize,
    tokenizer: Option<&Tokenizer>,
    stops: &[String],
    session: Option<&str>,
    logger: Option<&RunLog>,
) -> Result<(), CliError> {
    let config = SpecConfig {
        depth,
        verifier: Verifier::Exact,
        greedy_tail: true,
    };
    let model = ReferenceModel::random(ReferenceConfig::tiny(), 256, seed)?;
    let proposer = NgramProposer::new(4, 2, depth.max(1));
    let mut decoder = SpecDecoder::new(model, proposer, config)?;
    println!(
        "path         reference/dense-attention/spec (tiny CPU model) · depth {depth} · exact verifier"
    );
    print!("output       ");
    let render = |token: u32| render_token(tokenizer, token);
    let generated = decoder.run(tokens, max_tokens)?;
    let timings = decoder.timings();
    let mut matcher = StopSequences::new(stops.iter().cloned());
    let mut rendered = String::new();
    let mut emitted = 0usize;
    for &token in &generated {
        let text = render(token);
        rendered.push_str(&text);
        print!("{text}");
        let _ = std::io::stdout().flush();
        emitted += 1;
        if matcher.observe(&text) {
            break;
        }
    }
    println!();
    if tokenizer.is_some() {
        println!("decoded      {rendered:?}");
    }
    let reason = if emitted < generated.len() {
        "stop"
    } else {
        "length"
    };
    let session_id = session.map_or_else(|| new_session_id("cli"), ToString::to_string);
    let stats = finish_stats(
        logger,
        StatsInput {
            session: session_id,
            model: "reference-tiny",
            path: "reference/dense-attention/spec",
            prompt_tokens: tokens.len(),
            completion_tokens: emitted,
            reasoning_tokens: 0,
            timings,
            finish_reason: reason,
            input_hash: &hash_tokens(tokens),
        },
    );
    print_stats(&stats);
    let stats = decoder.stats();
    println!(
        "spec         {} cycle(s) · {} drafted · {} accepted ({:.1}%) · {} rejected cycle(s) · {:.2} token(s)/cycle",
        stats.cycles,
        stats.drafted,
        stats.accepted,
        stats.acceptance() * 100.0,
        stats.rejected,
        stats.tokens_per_cycle()
    );
    if !matcher.is_empty() {
        println!("stop         {} sequence(s) armed", stops.len());
    }
    println!("seed         {seed} · greedy · deterministic");
    let _ = prompt;
    Ok(())
}

/// Renders one token the way the reference demo always has.
fn render_token(tokenizer: Option<&Tokenizer>, token: u32) -> String {
    if let Some(tokenizer) = tokenizer {
        return tokenizer.decode_lossy(&[token]);
    }
    let byte = (token & 0x7f) as u8;
    if (0x20..0x7f).contains(&byte) {
        (byte as char).to_string()
    } else {
        ".".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_log_skips_the_run_log() {
        let log = select_log(None, true).expect("select");
        assert!(log.is_none());
    }

    #[test]
    fn a_cli_run_appends_one_log_line() {
        let dir = std::env::temp_dir().join(format!("oxide-stats-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let logger = RunLog::new(&dir);
        let stats = finish_stats(
            Some(&logger),
            StatsInput {
                session: "cli-test".to_string(),
                model: "tiny",
                path: "slab",
                prompt_tokens: 17,
                completion_tokens: 16,
                reasoning_tokens: 0,
                timings: PhaseTimings {
                    prefill: std::time::Duration::from_millis(10),
                    decode: std::time::Duration::from_millis(20),
                    ttft: std::time::Duration::from_millis(12),
                    total: std::time::Duration::from_millis(30),
                    prefill_tokens: 17,
                },
                finish_reason: "eos",
                input_hash: &hash_tokens(&[1, 2, 3]),
            },
        );
        assert!(stats.log_file.is_some());
        let text = std::fs::read_to_string(stats.log_file.as_ref().expect("log file")).unwrap();
        assert_eq!(text.lines().count(), 1);
        assert!(text.contains("\"prompt_tokens\":17"));
        assert!(!text.contains("secret prompt"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_pack_defaults_to_the_oxide_store() {
        let store = Path::new("/models");
        let source = Path::new("/checkpoints/Qwen3-0.6B");
        let target = pack_target_in(source, None, "qwen3", store);
        assert_eq!(
            target,
            Path::new("/models/qvonyx/Qwen3-0.6B-oxide/model.slab")
        );
    }

    #[test]
    fn an_oxide_name_is_not_suffixed_twice() {
        let store = Path::new("/models");
        let source = Path::new("/checkpoints/Qwen3-oxide");
        let target = pack_target_in(source, None, "qwen3", store);
        assert_eq!(target, Path::new("/models/qvonyx/Qwen3-oxide/model.slab"));
    }

    #[test]
    fn an_explicit_directory_gets_the_default_file_name() {
        let target = pack_target_in(
            Path::new("/checkpoints/Qwen3"),
            Some(Path::new("/out/pack")),
            "qwen3",
            Path::new("/models"),
        );
        assert_eq!(target, Path::new("/out/pack/model.slab"));
    }

    #[test]
    fn an_explicit_slab_file_is_kept() {
        let target = pack_target_in(
            Path::new("/checkpoints/Qwen3"),
            Some(Path::new("/out/model.slab")),
            "qwen3",
            Path::new("/models"),
        );
        assert_eq!(target, Path::new("/out/model.slab"));
    }
}
