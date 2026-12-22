//! `oxide` command line entry point.

mod gui;
mod tui;

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use clap::{Args, Parser, Subcommand};
use oxide_engine::dflash2::{Dflash2Config, Dflash2Proposer};
use oxide_engine::{
    Gate, GenerationStats, GraphSession, LogitDump, LogitHeader, LogitRecord, MemoryLedger,
    MemorySnapshot, NgramProposer, PhaseTimings, Registry, RegistryKey, RunLog, SamplerConfig,
    SelectionReport, SpecConfig, SpecDecoder, StopSequences, Verifier, compare, hash_tokens,
    new_request_id, new_session_id,
};
use oxide_io::EstimateInput;
use oxide_io::{
    Bytes, FitClass, GgufFile, LoadEstimate, MemoryLimits, ModelConfig, ModelFingerprint,
    OxidePaths, ResidencyStrategy, SafetensorsHeader, Tokenizer, parse_size,
};
use oxide_models::{ReferenceConfig, ReferenceModel};
use oxide_serve::{ReasoningLevel, ThinkingMode};
use std::sync::Arc;

static OUTPUT_QUIET: AtomicBool = AtomicBool::new(false);

macro_rules! outln {
    ($($arg:tt)*) => {{
        if !OUTPUT_QUIET.load(Ordering::Relaxed) {
            println!($($arg)*);
        }
    }};
}

fn info_line(message: impl AsRef<str>) {
    outln!("info: {}", message.as_ref());
}

fn success_line(message: impl AsRef<str>) {
    outln!("success: {}", message.as_ref());
}

fn warn_line(message: impl AsRef<str>) {
    if !OUTPUT_QUIET.load(Ordering::Relaxed) {
        eprintln!("warning: {}", message.as_ref());
    }
}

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
    about = "Native Rust + Metal inference for Apple Silicon",
    after_help = "With no subcommand, `oxide` defaults to `oxide serve`."
)]
struct Cli {
    /// Suppress non-error output and operational logs.
    #[arg(long, global = true)]
    quiet: bool,
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    serve: ServeArgs,
}

impl Cli {
    /// Resolves a bare invocation (or a bare positional path and flags) to serve.
    fn into_command(self) -> Command {
        self.command.unwrap_or(Command::Serve(self.serve))
    }
}

/// Arguments shared by explicit `oxide serve` and the default serve command.
#[derive(Args, Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
struct ServeArgs {
    /// Model directory or a single safetensors shard.
    #[arg(value_name = "PATH")]
    path: Option<PathBuf>,
    /// Local model name, repo id, or Hugging Face cache query.
    #[arg(long = "model", value_name = "MODEL", conflicts_with = "path")]
    model: Option<String>,
    /// Host address to bind.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Port to bind.
    #[arg(long, default_value_t = 1234)]
    port: u16,
    /// Compatibility alias for `--host` and `--port` as `host:port`.
    #[arg(long, hide = true)]
    bind: Option<String>,
    /// Concurrent request limit.
    #[arg(long, default_value_t = 4)]
    capacity: usize,
    /// Context window in tokens, e.g. 8k or 32768; fitted to RAM when omitted.
    #[arg(long)]
    max_context: Option<String>,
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
    /// Speculative draft checkpoint path or Hugging Face repo id; pins the model.
    #[arg(long)]
    draft: Option<String>,
    /// `LoRA` adapter path or Hugging Face repo id; pins the model.
    #[arg(long)]
    lora: Option<String>,
    /// Default reasoning level: none, low, medium, high, xhigh or max.
    #[arg(long)]
    reasoning: Option<String>,
    /// Thinking mode: on, off or auto.
    #[arg(long, default_value = "on")]
    thinking: String,
    /// Optional API key required on all routes except health and readiness.
    #[arg(long)]
    api_key: Option<String>,
    /// Run the server detached in the background.
    #[arg(long, visible_alias = "bg")]
    background: bool,
}

impl ServeArgs {
    fn is_customized(&self) -> bool {
        self.path.is_some()
            || self.model.is_some()
            || self.host != "127.0.0.1"
            || self.port != 1234
            || self.bind.is_some()
            || self.capacity != 4
            || self.max_context.is_some()
            || self.seed != 42
            || self.allow_reference_fallback
            || self.force_path.is_some()
            || self.max_memory.is_some()
            || self.max_metal.is_some()
            || self.log_dir.is_some()
            || self.no_log
            || self.draft.is_some()
            || self.lora.is_some()
            || self.reasoning.is_some()
            || self.thinking != "on"
            || self.api_key.is_some()
            || self.background
    }
}

#[derive(Subcommand)]
enum Command {
    /// Print the Oxide version.
    Version,
    /// Download a model from Hugging Face using the `hf` CLI.
    Download {
        /// Hugging Face model id, e.g. `mlx-community/Qwen4-35B-A3B-4bit`.
        model_id: String,
    },
    /// Stop the most recent running Oxide server, or all with `--all`.
    Stop {
        /// Stop every verified running server.
        #[arg(long)]
        all: bool,
    },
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
    Serve(ServeArgs),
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
        /// Optional API key for the inference server.
        #[arg(long)]
        api_key: Option<String>,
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
        /// Optional API key for the inference server.
        #[arg(long)]
        api_key: Option<String>,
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
        /// Optional API key for the inference server.
        #[arg(long)]
        api_key: Option<String>,
        /// Hidden benchmark mode used by xtask.
        #[arg(long, hide = true)]
        headless: bool,
        /// Hidden headless token count.
        #[arg(long, hide = true, default_value_t = 20_000)]
        tokens: usize,
        /// Hidden headless frame count.
        #[arg(long, hide = true, default_value_t = 240)]
        frames: usize,
        /// Hidden headless width.
        #[arg(long, hide = true, default_value_t = 160)]
        width: u16,
        /// Hidden headless height.
        #[arg(long, hide = true, default_value_t = 48)]
        height: u16,
        /// Hidden headless tokens per second.
        #[arg(long, hide = true, default_value_t = 30)]
        tps: u32,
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
        /// Model directory, safetensors shard, GGUF file or split GGUF set.
        path: PathBuf,
    },
    /// Estimate residency, hit rate, tok/s and TTFT for a RAM budget.
    Plan {
        /// Model directory, safetensors shard, GGUF file or split GGUF set.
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
    /// Plan or write the slab container for an MLX checkpoint.
    Pack {
        /// MLX model directory holding config.json and safetensors shards.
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
    /// Dump reference logits for an MLX conformance prompt file.
    Conform {
        /// MLX model directory holding config.json and safetensors shards.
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
    #[error("invalid argument: {0}")]
    Input(String),
    #[error("download: {0}")]
    Download(String),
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
    let quiet = cli.quiet;
    OUTPUT_QUIET.store(quiet, Ordering::Relaxed);
    oxide_serve::log::set_quiet(quiet);
    if cli.command.is_some() && cli.serve.is_customized() {
        return Err(CliError::Input(
            "serve options cannot be combined with a subcommand; put them after `serve`".into(),
        ));
    }
    match cli.into_command() {
        Command::Version => {
            outln!("oxide {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Command::Download { model_id } => download_command(&model_id),
        Command::Stop { all } => stop_command(all),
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
        Command::Serve(args) => {
            if args.background {
                return background_serve(&args);
            }
            let ServeArgs {
                path,
                model,
                host,
                port,
                bind,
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
                reasoning,
                thinking,
                api_key,
                ..
            } = args;
            let bind = resolve_bind(&host, port, bind.as_deref())?;
            let reasoning_default = parse_reasoning_arg(reasoning.as_deref())?;
            let thinking = ThinkingMode::parse(&thinking).ok_or_else(|| {
                CliError::Input(format!(
                    "invalid thinking mode `{thinking}`; expected on, off or auto"
                ))
            })?;
            let api_key = resolve_api_key(api_key);
            let logger = select_log(log_dir.as_deref(), no_log)?;
            serve_model(
                model.as_deref(),
                path.as_deref(),
                &bind,
                capacity,
                max_context.as_deref(),
                seed,
                allow_reference_fallback,
                force_path.as_deref(),
                max_memory.as_deref(),
                max_metal.as_deref(),
                logger,
                draft.as_deref(),
                lora.as_deref(),
                reasoning_default,
                thinking,
                api_key,
            )
        }
        Command::Web {
            model,
            port,
            server,
            no_open,
            ui_port,
            api_key,
        } => web_command(
            model.as_deref(),
            port,
            server.as_deref(),
            no_open,
            ui_port,
            api_key.as_deref(),
        ),
        Command::Gui {
            model,
            port,
            server,
            api_key,
        } => gui_command(
            model.as_deref(),
            port,
            server.as_deref(),
            api_key.as_deref(),
        ),
        Command::Tui {
            model,
            port,
            server,
            no_spawn,
            api_key,
            headless,
            tokens,
            frames,
            width,
            height,
            tps,
        } => tui_command(
            model.as_deref(),
            port,
            server.as_deref(),
            no_spawn,
            api_key.as_deref(),
            headless.then_some(tui::HeadlessOptions {
                tokens,
                frames,
                width,
                height,
                tps,
            }),
        ),
    }
}

fn installed_ram() -> Bytes {
    oxide_metal::physical_memory().map_or(Bytes::from_gib(32.0), Bytes)
}

fn info() {
    let ram = installed_ram();
    outln!("oxide {}", env!("CARGO_PKG_VERSION"));
    outln!(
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
            outln!("gpu          {}", info.summary());
            if !info.family.is_supported() {
                outln!("warning      {} is below the M3 floor", info.family);
            }
            if info.family.has_tensor_ops() {
                outln!("tensor ops   available (Metal 4 matmul2d)");
            }
        }
        Err(err) => outln!("gpu          unavailable ({err})"),
    }
    let budget = Bytes((ram.0 as f64 * 0.85) as u64);
    let ledger = MemoryLedger::new(budget);
    match ledger.live() {
        Ok(snapshot) => outln!("{}", snapshot.render()),
        Err(err) => outln!("memory       unavailable ({err})"),
    }
    match OxidePaths::discover() {
        Ok(paths) => {
            outln!("oxide home   {}", paths.home.display());
            outln!("models       {}", paths.models.display());
            outln!("hf cache     {}", paths.hf_cache.display());
            outln!("cache        {}", paths.cache.display());
        }
        Err(err) => outln!("paths        unavailable ({err})"),
    }
}

fn logit_info(path: &Path) -> Result<(), CliError> {
    let dump = LogitDump::read(path)?;
    let header = &dump.header;
    outln!("file         {}", path.display());
    outln!("model        {}", header.model);
    outln!("revision     {}", header.revision);
    outln!("engine       {} · {}", header.engine, header.dtype);
    outln!("machine      {}", header.machine);
    outln!(
        "shape        {} records × {} vocab",
        header.records,
        header.vocab
    );
    if let (Some(first), Some(last)) = (dump.records.first(), dump.records.last()) {
        outln!(
            "keys         prompt {}..{} · positions {}..{}",
            first.prompt,
            last.prompt,
            first.position,
            last.position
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

    outln!(
        "reference    {} · {} · {}",
        want.header.model,
        want.header.engine,
        want.header.revision
    );
    outln!(
        "candidate    {} · {} · {}",
        got.header.model,
        got.header.engine,
        got.header.revision
    );
    outln!("records      {}", result.records);
    outln!("mean kl      {:.4e}", result.mean_kl);
    outln!("p99 kl       {:.4e}", result.p99_kl);
    outln!("nll delta    {:+.4e}", result.nll_delta);
    outln!(
        "top-1        {:.4}% ({} flips of {})",
        result.top1_agreement * 100.0,
        result.top1_flips,
        result.records
    );
    outln!(
        "flips        {} near-tie (< {threshold}) · {} far",
        result.near_tie_flips,
        result.far_flips
    );

    let Some(gate) = gate else {
        return Ok(());
    };
    let failures = gate.violations(&result);
    if failures.is_empty() {
        outln!(
            "floor        ok · top-1 ≥ {:.4}, mean KL ≤ {:.2e}, p99 ≤ {:.2e}, far ≤ {}",
            gate.min_top1,
            gate.max_mean_kl,
            gate.max_p99_kl,
            gate.max_far_flips
        );
        Ok(())
    } else {
        outln!("floor        FAILED");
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
    outln!(
        "reference    {} ({:.1} KiB)",
        reference_path.display(),
        size(&reference_path)
    );
    outln!(
        "candidate    {} ({:.1} KiB)",
        candidate_path.display(),
        size(&candidate_path)
    );
    outln!("records      {} × {}", result.records, reread.header.vocab);
    outln!("mean kl      {:.4e}", result.mean_kl);
    outln!("p99 kl       {:.4e}", result.p99_kl);
    outln!(
        "top-1        {:.4}% · {} near-tie flip · {} far flips",
        result.top1_agreement * 100.0,
        result.near_tie_flips,
        result.far_flips
    );
    outln!("verdict      write → read → compare round-trip ok");
    Ok(())
}

fn bench_mem(size: &str) -> Result<(), CliError> {
    let bytes = parse_size(size).ok_or_else(|| CliError::Size(size.to_string()))?;
    let device = oxide_metal::Device::system_default()?;
    let before = oxide_metal::MemoryInfo::read()?;
    outln!("requesting   {bytes}");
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
    outln!(
        "allocated    {} in {:.1} ms",
        buffer.len(),
        elapsed.as_secs_f64() * 1e3
    );
    outln!(
        "before       {} available of {}",
        before.available,
        before.total
    );
    outln!(
        "after        {} available of {}",
        after.available,
        after.total
    );
    let delta = before.available.saturating_sub(after.available);
    outln!(
        "delta        {} reclaimed from headroom",
        oxide_io::Bytes(delta)
    );
    outln!("buffer live  {}", !buffer.is_empty());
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

    outln!("gpu          {}", info.summary());
    outln!(
        "pipeline     {} · max {} threads · simd {} · compile {:.1} ms",
        function.name(),
        pipeline.max_threads_per_threadgroup(),
        pipeline.execution_width(),
        compile.as_secs_f64() * 1e3,
    );
    outln!(
        "shape        {rows} rows × {cols} cols · group {group} · {matrix_mib:.0} MiB of weights",
    );
    outln!(
        "gemv         {passes} passes × {iterations} · {:.2} ms gpu median · {:.2} ms wall · {gbps:.1} GB/s",
        (gpu / f64::from(iterations)) * 1e3,
        (wall / f64::from(iterations)) * 1e3,
    );
    outln!(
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
        outln!(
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
    outln!(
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
            outln!(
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
        outln!(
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
    outln!("wrote        {out}");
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

    outln!("gpu          {}", info.summary());
    outln!(
        "kernel       {} · max {} threads · simd {}",
        function.name(),
        pipeline.max_threads_per_threadgroup(),
        pipeline.execution_width()
    );
    outln!(
        "archive      {} · {:.1} KiB",
        archive_path.display(),
        written as f64 / 1024.0
    );
    outln!(
        "cold         {:.1} ms · compile from source",
        cold.as_secs_f64() * 1e3
    );
    outln!(
        "warm         {:.1} ms · archive hit proven (FailOnBinaryArchiveMiss)",
        warm.as_secs_f64() * 1e3
    );
    if warm.as_secs_f64() > 0.0 {
        outln!(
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
    outln!("gpu          {}", device.info().summary());
    outln!(
        "pipeline     {} · max {} threads · simd {} · compile {:.1} ms",
        function.name(),
        pipeline.max_threads_per_threadgroup(),
        pipeline.execution_width(),
        compile.as_secs_f64() * 1e3,
    );
    outln!(
        "dispatch     {} words · encode+submit+wait {:.1} ms · gpu {:.3} ms",
        words,
        encode.elapsed().as_secs_f64() * 1e3,
        gpu * 1e3,
    );
    outln!(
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
    outln!("gpu          {}", info.summary());

    let len = usize::try_from(bytes.0).map_err(|_| CliError::Size(size.to_string()))?;
    let result = oxide_metal::copy_bandwidth(&device, len, iterations)?;
    let peak = peak_bandwidth_gbs(&info.name);
    outln!(
        "copy         {} x {} → {:.1} GB/s (r+w) · {:.0}% of {}",
        result.iterations,
        Bytes(result.bytes),
        result.gbps,
        result.fraction_of(peak) * 100.0,
        peak_label(peak),
    );
    if let Some(gpu) = result.gpu_seconds {
        outln!(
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
    outln!("model        {}", plan.model);
    outln!("structure    {}", plan.structure);
    outln!("hot tier     {} bit, group {}", plan.bits, plan.group_size);
    outln!("cold tier    {} bit", plan.cold_bits);
    outln!("tensors      {}", plan.entries.len());
    outln!("payload      {}", Bytes(plan.data_bytes));
    outln!(
        "resident     {}",
        Bytes(plan.bytes_for(oxide_io::slab::Residency::Resident))
    );
    outln!(
        "streamed     {}",
        Bytes(plan.bytes_for(oxide_io::slab::Residency::Streamed))
    );
    outln!(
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
    outln!("resident end {}", Bytes(prefix));
    outln!("streamed     starts at {}", Bytes(streamed));
    outln!("manifest     {} bytes", plan.manifest.len());
    let target = pack_target(&dir, out, &plan.model)?;
    outln!("output       {}", target.display());
    outln!();
    // Show the largest records first, which is where the bytes are.
    let mut rows: Vec<_> = plan.entries.iter().collect();
    rows.sort_by_key(|entry| std::cmp::Reverse(entry.bytes));
    outln!(
        "{:<48} {:>4} {:>12} {:>12}",
        "record",
        "tier",
        "offset",
        "bytes"
    );
    for entry in rows.iter().take(12) {
        let tier = entry
            .bits
            .map_or_else(|| "16".to_string(), |b| b.to_string());
        outln!(
            "{:<48} {:>4} {:>12} {:>12}",
            entry.name,
            tier,
            entry.offset,
            entry.bytes
        );
    }
    if manifest {
        // The body is the contract the reader will parse.
        outln!();
        outln!("{}", plan.manifest);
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
        outln!();
        outln!(
            "wrote        {} ({} bytes)",
            target.display(),
            std::fs::metadata(&target)?.len()
        );
        outln!(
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
                    outln!("bundled      {copied} config file(s)");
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
            Err(error) => warn_line(format!("run log failed: {error}")),
        }
    }
    stats
}

fn print_stats(stats: &GenerationStats) {
    outln!(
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
    outln!(
        "             TTFT {:.1} ms · total {:.1} ms · {ending} {}",
        stats.ttft_ms(),
        stats.total_ms(),
        stats.finish_reason
    );
    if let Some(path) = &stats.log_file {
        outln!("log          {}", path.display());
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
    outln!("slab         {}", slab.display());
    outln!("prompt       {} token id(s)", prompt_ids.len());
    outln!(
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
    outln!();
    outln!("generated    {} token(s)", ids.len());
    outln!("ended        {ended}");
    let id_text: Vec<String> = ids.iter().map(u32::to_string).collect();
    outln!("ids          {}", id_text.join(" "));
    outln!("text         {text}");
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
        outln!("prompt {index}: {} tokens", prompt.len());
    }
    let mut bytes = Vec::with_capacity(dump.len() * 4);
    for value in dump {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(out, bytes)?;
    outln!("rows {rows} · vocab {vocab} · bytes {}", rows * vocab * 4);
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
    outln!(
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

fn is_gguf_source(path: &Path) -> bool {
    oxide_io::is_gguf_path(path)
}

fn inspect_gguf(path: &Path) -> Result<(), CliError> {
    let file = GgufFile::open(path)?;
    let arch = file.string("general.architecture").unwrap_or("unknown");
    let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut total = 0u64;
    let mut parameters = 0u64;
    for tensor in file.tensors() {
        *counts.entry(tensor.type_name()).or_default() += 1;
        total += tensor.byte_len().unwrap_or(0);
        parameters += tensor.elements() as u64;
    }
    outln!("model        {arch}");
    outln!("parameters   ~{:.1}B", parameters as f64 / 1e9);
    outln!("format       GGUF v{}", file.version());
    outln!(
        "tokenizer    {} · profile {} · {} token(s)",
        file.string("tokenizer.ggml.model").unwrap_or("none"),
        file.string("tokenizer.ggml.pre").unwrap_or("none"),
        file.array("tokenizer.ggml.tokens")
            .map_or(0, |tokens| tokens.len())
    );
    outln!("tensors      {}", file.tensors().len());
    outln!("bytes        {}", Bytes(total));
    outln!(
        "quantization {}",
        counts
            .iter()
            .map(|(name, count)| format!("{name} x{count}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    for part in file.paths() {
        outln!("file         {}", part.display());
    }
    if let Ok(config) = oxide_engine::qwen4::Qwen4Config::from_gguf(&file) {
        outln!(
            "context      {} · hidden {} · layers {} · experts {}x{}",
            config.max_context,
            config.hidden,
            config.layers,
            config.experts,
            config.top_k
        );
        outln!("vocab        {}", config.vocab);
    }
    Ok(())
}

fn inspect(path: &Path) -> Result<(), CliError> {
    if is_gguf_source(path) {
        return inspect_gguf(path);
    }
    let dir = model_dir(path);
    let config = ModelConfig::from_dir(&dir)?;
    outln!("model        {}", config.summary());
    outln!(
        "parameters   ~{:.1}B",
        config.params_estimate() as f64 / 1e9
    );
    if let Some(quant) = &config.quantization {
        outln!(
            "quantization {} bit · group {} · {}",
            quant.bits,
            quant.group_size,
            quant.mode_name()
        );
    }
    if let Some(rope) = &config.rope_scaling {
        outln!("rope         {rope}");
    }

    let shards = shards_of(path)?;
    let mut total = Bytes::ZERO;
    outln!();
    outln!("{:<48} {:>8} {:>12}", "shard", "tensors", "bytes");
    for shard in &shards {
        let header = SafetensorsHeader::read_from(shard)?;
        let bytes = Bytes(header.total_data_bytes());
        total = total.saturating_add(bytes);
        outln!(
            "{:<48} {:>8} {:>12}",
            shard.file_name().map_or_else(
                || shard.display().to_string(),
                |n| n.to_string_lossy().into()
            ),
            header.tensors().len(),
            bytes
        );
    }
    outln!("{:<48} {:>8} {:>12}", "total", shards.len(), total);

    let fingerprint = ModelFingerprint::from_path(path)?;
    outln!();
    outln!("fingerprint  {}", fingerprint.summary());
    let graph = &fingerprint.structure.graph;
    outln!(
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
    outln!("{}", report.render());
    Ok(())
}

fn plan_gguf(path: &Path, ram: Option<&str>, ctx: &str) -> Result<(), CliError> {
    let file = GgufFile::open(path)?;
    let config = oxide_engine::qwen4::Qwen4Config::from_gguf(&file)?;
    let weight_bytes = file
        .tensors()
        .iter()
        .filter_map(|tensor| tensor.byte_len())
        .fold(0u64, u64::saturating_add);
    let budget = match ram {
        Some(value) => parse_size(value).ok_or_else(|| CliError::Size(value.to_string()))?,
        None => installed_ram(),
    };
    let requested = parse_context(ctx)? as usize;
    let context = requested.min(config.max_context);
    let kv = context
        .saturating_mul(config.layers)
        .saturating_mul(config.kv_heads * config.head_dim * 4);
    outln!(
        "format       GGUF v{} · {} tensor(s)",
        file.version(),
        file.tensors().len()
    );
    outln!("architecture qwen4 · native GGUF host plan");
    outln!("weights      {}", Bytes(weight_bytes));
    outln!(
        "context      {context} (model limit {})",
        config.max_context
    );
    outln!("kv estimate  {}", Bytes(kv as u64));
    outln!("ram budget   {}", budget);
    let total = weight_bytes.saturating_add(kv as u64);
    outln!(
        "verdict      {}",
        if total <= budget.0 {
            "fits"
        } else {
            "exceeds budget"
        }
    );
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
    if is_gguf_source(path) {
        return plan_gguf(path, ram, ctx);
    }
    let mut input = estimate_input(ram, ctx, bits, batch)?;
    input.limits = memory_limits(max_memory, max_metal)?;
    let estimate = LoadEstimate::from_path(path, input)?;
    outln!("{estimate}");
    if let Some(slots) = slots {
        print_streamed(&estimate, slots);
    }
    let strategy = ResidencyStrategy::from_estimate(&estimate);
    if let Err(reason) = strategy.validate() {
        outln!("residency    invalid: {reason}");
    } else {
        outln!("{strategy}");
    }
    outln!();
    let snapshot = MemorySnapshot::from_estimate(&estimate);
    outln!("{}", snapshot.render());
    for note in &estimate.notes {
        outln!("note         {note}");
    }
    // The draft is resident alongside the target, so plan charges it too.
    let mut refusal = estimate.refusal();
    if let Some(draft) = draft {
        let config = Dflash2Config::from_dir(draft)?;
        let draft_bytes = Bytes(config.resident_bytes(estimate.config.vocab_size));
        let combined = snapshot.used().saturating_add(draft_bytes);
        outln!(
            "draft        dflash2 block {} · {} layer(s) · taps {:?} · {draft_bytes}",
            config.block,
            config.layers,
            config.taps
        );
        outln!(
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
    outln!();
    outln!("fingerprint  {}", fingerprint.summary());
    let report = code_path_report(&fingerprint, false);
    outln!("{}", report.render());
    // A requested cap that cannot hold the model is a refusal, not a warning.
    if let Some(refusal) = refusal {
        outln!("refusal      {refusal}");
        return Err(CliError::Unsupported(refusal));
    }
    Ok(())
}

/// Prints the step arena and the host cache headroom for a slot count.
fn print_streamed(estimate: &LoadEstimate, slots: usize) {
    let Some(experts) = estimate.config.num_experts.filter(|count| *count > 0) else {
        outln!("streamed     no routed experts; slots have no effect");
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
    outln!(
        "streamed     arena {arena} ({slots} slots/layer), host cache headroom {headroom} of {budget} after {reserve} reserve",
        budget = estimate.budget
    );
    let total = estimate
        .resident_required
        .saturating_add(arena)
        .saturating_add(headroom);
    outln!(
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

fn run_gguf_checkpoint(
    path: &Path,
    prompt: &str,
    max_tokens: usize,
    stops: &[String],
    spec: Option<usize>,
) -> Result<(), CliError> {
    if spec.is_some() {
        return Err(CliError::Unsupported(
            "--spec needs the GPU plan; the GGUF path currently runs on the host plan".into(),
        ));
    }
    let file = GgufFile::open(path)?;
    let config = oxide_engine::qwen4::Qwen4Config::from_gguf(&file)?;
    let tokenizer = match Tokenizer::from_gguf(&file) {
        Ok(tokenizer) => tokenizer,
        Err(embedded) => {
            let dir = model_dir(path);
            Tokenizer::from_dir(&dir)
                .map_err(|_| CliError::Unsupported(format!("GGUF tokenizer: {embedded}")))?
        }
    };
    let prompt_ids = tokenizer.encode(prompt)?;
    if prompt_ids.is_empty() {
        return Err(CliError::Unsupported("empty prompt".into()));
    }
    let weights = Arc::new(oxide_engine::qwen4::Qwen4Weights::load_gguf(path)?);
    let mut model = oxide_engine::qwen4::Qwen4Model::from_weights(weights);
    outln!("path         qwen4-gguf (host plan)");
    outln!(
        "tokenizer    GGUF BPE · {} vocab · {} prompt id(s)",
        tokenizer.vocab_size(),
        prompt_ids.len()
    );
    let started = Instant::now();
    let mut logits = Vec::new();
    for &token in &prompt_ids {
        logits = model.forward_host(token)?;
    }
    let mut generated = Vec::new();
    for _ in 0..max_tokens {
        let Some((_, token)) = logits
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
        else {
            break;
        };
        let token = *token as u32;
        if token == config.eos {
            break;
        }
        generated.push(token);
        if tokenizer
            .decode_skip_special(&generated)
            .is_ok_and(|text| stops.iter().any(|stop| text.ends_with(stop)))
        {
            break;
        }
        logits = model.forward_host(token)?;
    }
    let text = tokenizer
        .decode_skip_special(&generated)
        .unwrap_or_else(|_| tokenizer.decode_lossy(&generated));
    outln!("output       {text}");
    outln!(
        "timing       {:.1} ms · {} token(s)",
        started.elapsed().as_secs_f64() * 1e3,
        generated.len()
    );
    Ok(())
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
    if is_gguf_source(path) {
        return run_gguf_checkpoint(path, prompt, max_tokens, stops, spec);
    }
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
        outln!("path         moe256x8-gdn/hc4+ple/affine4-g64-affine@apple9/v1 (Qwen4 runtime)");
    } else {
        outln!("path         reference/dense-attention (shared slot engine)");
    }
    outln!(
        "tokenizer    HF BPE · {} vocab · {} prompt id(s)",
        tokenizer.vocab_size(),
        prompt_ids.len()
    );
    outln!("prompt       {prompt}");

    if is_qwen4 && let Some(depth) = spec {
        // Exact verification emits only target tokens, so output equals plain greedy.
        let config = SpecConfig {
            depth,
            verifier: Verifier::Exact,
            greedy_tail: true,
        };
        let (generated, stats, timings) = match draft {
            DraftKind::Ngram => {
                let model = oxide_engine::qwen4::Qwen4Model::load(&dir)?;
                let proposer = NgramProposer::new(4, 2, depth.max(1));
                outln!("spec         depth {depth} · exact verifier · n-gram proposer");
                let mut decoder = SpecDecoder::new(model, proposer, config)?;
                let generated = decoder.run(&prompt_ids, max_tokens)?;
                (generated, decoder.stats(), decoder.timings())
            }
            DraftKind::Dflash2 => {
                let draft_path = draft_dir.map_or_else(|| dir.join("draft"), Path::to_path_buf);
                let draft_config = Dflash2Config::from_dir(&draft_path)?;
                // The target has to plan a tap for every layer the draft reads.
                let model =
                    oxide_engine::qwen4::Qwen4Model::load_with_taps(&dir, &draft_config.taps)?;
                let weights = model.weights();
                let proposer = Dflash2Proposer::load(&draft_path, weights)?;
                outln!(
                    "draft        dflash2 block {} · {:.2} MiB · taps {:?} · mask {}",
                    draft_config.block,
                    proposer.bytes() as f64 / (1024.0 * 1024.0),
                    draft_config.taps,
                    draft_config.mask
                );
                outln!("spec         depth {depth} · exact verifier · dflash2 tree proposer");
                let mut decoder = SpecDecoder::new(model, proposer, config)?;
                let generated = decoder.run_tree(&prompt_ids, max_tokens)?;
                (generated, decoder.stats(), decoder.timings())
            }
        };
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
        outln!();
        outln!("output       {text}");
        outln!(
            "spec         {} cycle(s) · {} drafted · {} accepted ({:.1}%) · {} rejected cycle(s) · {:.2} token(s)/cycle",
            stats.cycles,
            stats.drafted,
            stats.accepted,
            stats.acceptance() * 100.0,
            stats.rejected,
            stats.tokens_per_cycle()
        );
        if stats.draft_ns > 0 {
            outln!(
                "cycle        draft {:.2} ms · verify {:.2} ms",
                stats.draft_ns as f64 / stats.cycles.max(1) as f64 / 1e6,
                stats.verify_ns as f64 / stats.cycles.max(1) as f64 / 1e6
            );
        }
        let total_s = timings.total.as_secs_f64();
        let decode_s = total_s - timings.ttft.as_secs_f64();
        outln!(
            "timing       prefill {:.1} ms · TTFT {:.1} ms · total {:.1} ms",
            timings.prefill.as_secs_f64() * 1e3,
            timings.ttft.as_secs_f64() * 1e3,
            total_s * 1e3
        );
        outln!(
            "decode       {:.1} tok/s over {:.2} s · {} token(s)",
            emitted_tokens.len() as f64 / total_s.max(0.001),
            decode_s.max(0.0),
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
    outln!();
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
    if !reference_demo && is_gguf_source(path) {
        return run_gguf_checkpoint(path, prompt, max_tokens, stops, spec);
    }
    let fingerprint = ModelFingerprint::from_path(path)?;
    outln!("fingerprint  {}", fingerprint.summary());
    let report = code_path_report(&fingerprint, allow_reference_fallback);
    outln!("{}", report.render());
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

    outln!(
        "path         reference/dense-attention (tiny CPU model) · {} nodes · arena {} of {} f32",
        graph.node_count(),
        graph.arena_len(),
        graph.scratch_naive_len()
    );
    match &tokenizer {
        Some(tokenizer) => outln!(
            "tokenizer    HF BPE · {} vocab · {} prompt id(s) folded into {vocab}",
            tokenizer.vocab_size(),
            tokens.len()
        ),
        None => outln!("tokenizer    none (byte-level demo mapping)"),
    }
    outln!("prompt       {prompt}");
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
    outln!();
    if tokenizer.is_some() {
        outln!("decoded      {rendered:?}");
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
        outln!("stop         {} sequence(s) armed", stops.len());
    }
    outln!("seed         {seed} · greedy · deterministic");
    Ok(())
}

fn list(ram: Option<&str>) -> Result<(), CliError> {
    let paths = OxidePaths::discover()?;
    let models = paths.discover_models();
    if models.is_empty() {
        outln!(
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
    outln!("{:<40} {:>8}  {:<12} prediction", "model", "size", "fit");
    for entry in models {
        if is_gguf_source(&entry.path) {
            match GgufFile::open(&entry.path) {
                Ok(file) => {
                    let weights = file
                        .tensors()
                        .iter()
                        .filter_map(|tensor| tensor.byte_len())
                        .fold(0u64, u64::saturating_add);
                    let fit = if weights <= ram.0 { "fits" } else { "exceeds" };
                    outln!(
                        "{:<40} {:>8}  {:<12} GGUF · {} tensor(s) · {} weights",
                        entry.name,
                        Bytes(weights),
                        fit,
                        file.tensors().len(),
                        Bytes(weights)
                    );
                }
                Err(err) => outln!("{:<40} {:>8}  error: {err}", entry.name, entry.size),
            }
            continue;
        }
        let input = EstimateInput {
            ram,
            ..EstimateInput::default()
        };
        match LoadEstimate::from_path(&entry.path, input) {
            Ok(estimate) => outln!(
                "{:<40} {:>8}  {:<12} {}",
                entry.name,
                entry.size,
                estimate.fit.badge(),
                estimate.verdict_line()
            ),
            Err(err) => outln!("{:<40} {:>8}  error: {err}", entry.name, entry.size),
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

fn resolve_api_key(explicit: Option<String>) -> Option<String> {
    explicit
        .or_else(|| std::env::var("OXIDE_API_KEY").ok())
        .map(|key| key.trim().to_string())
        .filter(|key| !key.is_empty())
}

fn resolve_bind(host: &str, port: u16, compatibility: Option<&str>) -> Result<String, CliError> {
    if let Some(alias) = compatibility {
        let address: std::net::SocketAddr = alias
            .parse()
            .map_err(|error| CliError::Input(format!("invalid --bind `{alias}`: {error}")))?;
        return Ok(address.to_string());
    }
    let host = host.trim();
    let address: std::net::IpAddr = host
        .parse()
        .ok()
        .or_else(|| {
            (host == "localhost").then_some(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST))
        })
        .ok_or_else(|| CliError::Input(format!("invalid --host `{host}`")))?;
    Ok(std::net::SocketAddr::new(address, port).to_string())
}

fn resolve_path_bind(bind: &str) -> Result<std::net::SocketAddr, CliError> {
    bind.parse()
        .map_err(|error| CliError::Input(format!("invalid bind address `{bind}`: {error}")))
}

async fn connect_frontend(
    model: Option<&str>,
    port: Option<u16>,
    server: Option<&str>,
    api_key: Option<&str>,
) -> Result<(oxide_client::Client, OxidePaths), CliError> {
    let paths = OxidePaths::discover()?;
    paths.ensure()?;
    let key = api_key
        .map(str::to_owned)
        .or_else(|| std::env::var("OXIDE_API_KEY").ok())
        .map(|key| key.trim().to_string())
        .filter(|key| !key.is_empty());
    let mut config = oxide_client::ClientConfig::new()
        .with_paths(paths.clone())
        .with_port(port.unwrap_or(1234))
        .with_api_key(key.clone());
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
    } else if let Some(found) = oxide_client::find_server_with_options(
        &paths,
        port,
        Duration::from_millis(500),
        key.as_deref(),
    )
    .await
    .map_err(|error| CliError::Frontend(error.to_string()))?
    {
        oxide_client::Client::attach_with_key(found.base_url, key.as_deref())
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
    api_key: Option<&str>,
) -> Result<(), CliError> {
    let runtime = frontend_runtime()?;
    let key = resolve_api_key(api_key.map(str::to_owned));
    runtime.block_on(async {
        let (client, paths) = connect_frontend(model, port, server, key.as_deref()).await?;
        let host = oxide_ui::UiHost::start(oxide_ui::UiHostConfig {
            paths: Some(paths),
            server_url: Some(client.server_url().to_string()),
            port: ui_port,
            api_key: key.clone(),
            bin: None,
        })
        .await
        .map_err(|error| CliError::Frontend(error.to_string()))?;
        info_line(format!("Oxide web {}", host.local_url()));
        if no_open {
            info_line(format!("open {}", host.url));
        } else {
            host.open_browser()
                .map_err(|error| CliError::Frontend(error.to_string()))?;
        }
        let _ = tokio::signal::ctrl_c().await;
        host.shutdown().await;
        if let Err(error) = client.shutdown() {
            warn_line(error.to_string());
        }
        Ok(())
    })
}

fn tui_command(
    model: Option<&str>,
    port: Option<u16>,
    server: Option<&str>,
    no_spawn: bool,
    api_key: Option<&str>,
    headless: Option<tui::HeadlessOptions>,
) -> Result<(), CliError> {
    if let Some(headless) = headless {
        headless.validate().map_err(CliError::Input)?;
        let report = tui::run_headless(headless).map_err(CliError::Frontend)?;
        outln!("{}", report.json());
        if !report.passed() {
            return Err(CliError::Frontend(report.failure_message()));
        }
        return Ok(());
    }
    let options = tui::TuiOptions {
        server: server.map(str::to_string),
        port: port.unwrap_or(tui::DEFAULT_SERVER_PORT),
        model: model.map(str::to_string),
        no_spawn,
        oxide_bin: None,
        api_key: resolve_api_key(api_key.map(str::to_owned)),
    };
    tui::run(options).map_err(|error| CliError::Frontend(error.to_string()))
}

fn gui_command(
    model: Option<&str>,
    port: Option<u16>,
    server: Option<&str>,
    api_key: Option<&str>,
) -> Result<(), CliError> {
    let options = gui::GuiOptions {
        model: model.map(str::to_string),
        port,
        server: server.map(str::to_string),
        api_key: resolve_api_key(api_key.map(str::to_owned)),
    };
    gui::run(options).map_err(|error| CliError::Frontend(error.to_string()))
}

fn parse_reasoning_arg(value: Option<&str>) -> Result<Option<ReasoningLevel>, CliError> {
    match value {
        Some(text) => ReasoningLevel::parse(text).map(Some).ok_or_else(|| {
            CliError::Input(format!(
                "invalid reasoning level `{text}`; expected none, low, medium, high, xhigh or max"
            ))
        }),
        None => Ok(None),
    }
}

fn artifact_size(path: &Path) -> u64 {
    let Ok(metadata) = std::fs::metadata(path) else {
        return 0;
    };
    if metadata.is_file() {
        return metadata.len();
    }
    let mut total = 0u64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if let Ok(meta) = entry.metadata() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

fn estimate_context(
    dir: &Path,
    context: u32,
    capacity: usize,
    limits: Option<MemoryLimits>,
    reserve_fraction: f32,
    extra_bytes: u64,
) -> Result<LoadEstimate, CliError> {
    let input = EstimateInput {
        context,
        batch: u32::try_from(capacity.max(1)).unwrap_or(u32::MAX),
        limits,
        reserve_fraction,
        ..EstimateInput::default()
    };
    let estimate = LoadEstimate::from_path(dir, input)?;
    let budget = estimate.budget.0;
    if let Some(refusal) = estimate.refusal() {
        return Err(CliError::Unsupported(refusal));
    }
    if estimate.resident_required.0.saturating_add(extra_bytes) > budget {
        let needed = Bytes(estimate.resident_required.0.saturating_add(extra_bytes));
        return Err(CliError::Unsupported(format!(
            "resident state {needed} exceeds memory budget {} (including adapter and draft footprint)",
            Bytes(budget)
        )));
    }
    if estimate.fit == FitClass::StreamOnly {
        return Err(CliError::Unsupported(format!(
            "does not fit in memory: {}",
            estimate.fit
        )));
    }
    Ok(estimate)
}

fn auto_context(
    dir: &Path,
    native_max: u32,
    capacity: usize,
    limits: Option<MemoryLimits>,
    extra_bytes: u64,
) -> Result<(u32, LoadEstimate), CliError> {
    let mut high = native_max.max(2) & !1;
    let mut low = 2u32;
    let mut best: Option<(u32, LoadEstimate)> = None;
    while low <= high {
        let mid = u32::midpoint(low, high) & !1;
        let mid = mid.max(2);
        if let Ok(estimate) = estimate_context(dir, mid, capacity, limits, 0.90, extra_bytes) {
            best = Some((mid, estimate));
            if mid >= high {
                break;
            }
            low = mid.saturating_add(2);
        } else {
            if mid <= low {
                break;
            }
            high = mid.saturating_sub(2);
        }
    }
    best.ok_or_else(|| {
        CliError::Unsupported(format!(
            "even the smallest context does not fit in memory with a 10% reserve ({native_max} max tokens)"
        ))
    })
}

#[allow(clippy::too_many_arguments)]
fn serve_model(
    query: Option<&str>,
    positional: Option<&Path>,
    bind: &str,
    capacity: usize,
    max_context: Option<&str>,
    seed: u64,
    allow_reference_fallback: bool,
    force_path: Option<&str>,
    max_memory: Option<&str>,
    max_metal: Option<&str>,
    logger: Option<RunLog>,
    draft: Option<&str>,
    lora: Option<&str>,
    reasoning_default: Option<ReasoningLevel>,
    thinking: ThinkingMode,
    api_key: Option<String>,
) -> Result<(), CliError> {
    if let Some(forced) = force_path {
        return Err(CliError::Serve(format!(
            "--force-path {forced} is diagnostics-only and is not available in serve mode"
        )));
    }
    if capacity == 0 {
        return Err(CliError::Input("--capacity must be at least 1".into()));
    }
    if reasoning_default == Some(ReasoningLevel::Off) && thinking == ThinkingMode::On {
        return Err(CliError::Input(
            "--reasoning none conflicts with --thinking on; use --thinking auto or off".into(),
        ));
    }
    let paths = OxidePaths::discover()?;
    paths.ensure()?;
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
    let draft_resolved = match draft.map(str::trim).filter(|text| !text.is_empty()) {
        Some(text) => Some(
            paths
                .resolve_artifact(text)
                .map_err(|error| CliError::Unsupported(error.to_string()))?,
        ),
        None => None,
    };
    let lora_resolved = match lora.map(str::trim).filter(|text| !text.is_empty()) {
        Some(text) => Some(
            paths
                .resolve_artifact(text)
                .map_err(|error| CliError::Unsupported(error.to_string()))?,
        ),
        None => None,
    };
    let dir = model_dir(&resolved.path);
    let mut extra_bytes = 0u64;
    if let Some(draft) = &draft_resolved {
        extra_bytes = extra_bytes.saturating_add(artifact_size(&draft.path));
    }
    if let Some(lora) = &lora_resolved {
        extra_bytes = extra_bytes.saturating_add(artifact_size(&lora.path));
    }
    let model_config = ModelConfig::from_dir(&dir).ok();
    let gguf = if is_gguf_source(&resolved.path) {
        let file = GgufFile::open(&resolved.path)?;
        let config = oxide_engine::qwen4::Qwen4Config::from_gguf(&file)?;
        let weight_bytes = file
            .tensors()
            .iter()
            .filter_map(|tensor| tensor.byte_len())
            .fold(0u64, u64::saturating_add);
        Some((file, config, weight_bytes))
    } else {
        None
    };
    let native_max = if let Some((_, config, _)) = &gguf {
        config.max_context as u32
    } else {
        model_config.as_ref().map_or(131_072, |config| {
            if config.max_position_embeddings == 0 {
                131_072
            } else {
                config.max_position_embeddings as u32
            }
        })
    };
    let mut context = if let Some(raw) = max_context {
        parse_context(raw)? as usize
    } else {
        0
    };
    if let Some((file, config, weight_bytes)) = &gguf {
        if max_context.is_some() {
            if context > native_max as usize {
                info_line(format!(
                    "clamping --max-context {context} to model limit {native_max}"
                ));
                context = native_max as usize;
            }
            if context < 2 {
                return Err(CliError::Context(context.to_string()));
            }
        } else {
            let ram = installed_ram();
            let budget = Bytes((ram.0 as f64 * 0.90) as u64);
            let free = budget.0.saturating_sub(*weight_bytes);
            let attention_layers = config
                .layer_kinds
                .iter()
                .filter(|kind| **kind == oxide_io::LayerKind::Attention)
                .count();
            let kv_per_token = attention_layers
                .saturating_mul(2)
                .saturating_mul(config.kv_heads)
                .saturating_mul(config.head_dim)
                .saturating_mul(4)
                .max(1) as u64;
            let fitted = (free / kv_per_token).min(u64::from(native_max)) as usize;
            context = (fitted & !1).max(2);
            outln!(
                "plan         GGUF · {} · {} tensor(s)",
                Bytes(*weight_bytes),
                file.tensors().len()
            );
        }
        outln!("context      {context} (model limit {native_max}, GGUF metadata)");
    } else if let Some(config) = model_config.as_ref() {
        let limits = memory_limits(max_memory, max_metal)?;
        let ram = installed_ram();
        let held_back = Bytes((ram.0 as f64 * 0.90) as u64);
        let effective_process = limits.map_or(held_back, |limits| {
            Bytes(limits.max_process.0.min(held_back.0))
        });
        let effective_limits = Some(MemoryLimits::new(
            effective_process,
            limits.and_then(|limits| limits.max_metal),
        ));
        if max_context.is_some() {
            if context > native_max as usize {
                info_line(format!(
                    "clamping --max-context {context} to model limit {native_max}"
                ));
                context = native_max as usize;
            }
            if context < 2 {
                return Err(CliError::Context(context.to_string()));
            }
            let estimate = estimate_context(
                &dir,
                context as u32,
                capacity,
                effective_limits,
                0.90,
                extra_bytes,
            )?;
            outln!("plan         {}", estimate.verdict_line());
            outln!(
                "context      {} (requested, model limit {})",
                context,
                native_max
            );
        } else {
            let (fitted, estimate) =
                auto_context(&dir, native_max, capacity, effective_limits, extra_bytes)?;
            context = fitted as usize;
            outln!("plan         {}", estimate.verdict_line());
            outln!(
                "context      {context} (auto-fitted to 90% RAM, even tokens, model limit {native_max})"
            );
        }
        let _ = config;
    } else if max_context.is_none() {
        context = 8192;
    }
    if gguf.is_none() {
        let fingerprint = ModelFingerprint::from_path(&resolved.path)?;
        outln!("fingerprint  {}", fingerprint.summary());
    } else {
        outln!("fingerprint  GGUF source");
    }
    let run_log = logger.map(Arc::new);
    let request = oxide_serve::LoadRequest {
        path: resolved.path.clone(),
        capacity,
        max_context: context,
        seed,
        allow_reference_fallback,
        draft: draft_resolved
            .as_ref()
            .map(|resolved| resolved.path.clone()),
        lora: lora_resolved.as_ref().map(|resolved| resolved.path.clone()),
        run_log: run_log.clone(),
    };
    let loaded =
        oxide_serve::load_model(&request).map_err(|error| CliError::Serve(error.to_string()))?;
    outln!("model        {}", loaded.model_name);
    outln!("template     {}", loaded.chat_template.label());
    if let Some(draft) = &loaded.draft {
        outln!("draft        {}", draft.display());
    }
    if let Some(lora) = &loaded.lora {
        outln!("lora         {}", lora.display());
    }
    let bind_address = resolve_path_bind(bind)?;
    let paths_for_server = paths.clone();
    let defaults = oxide_serve::LoadDefaults {
        capacity,
        max_context: context,
        seed,
        allow_reference_fallback,
        run_log,
        reasoning_default,
        thinking,
    };
    let server =
        oxide_serve::Server::from_loaded(loaded, bind_address, Some(paths_for_server), defaults)
            .map_err(|error| CliError::Serve(error.message))?;
    server.set_api_key(api_key);
    info_line(format!("starting Oxide server on {bind_address}"));
    info_line(format!(
        "API key authentication: {}",
        if server.api_key().is_some() {
            "enabled"
        } else {
            "disabled"
        }
    ));
    let result = oxide_serve::serve_server_blocking(server, bind_address)
        .map_err(|error| CliError::Serve(error.to_string()));
    if result.is_ok() {
        success_line("Oxide server stopped");
    }
    result
}

fn build_background_args(args: &ServeArgs) -> Result<(Vec<std::ffi::OsString>, String), CliError> {
    let bind = resolve_bind(&args.host, args.port, args.bind.as_deref())?;
    let address = resolve_path_bind(&bind)?;
    if address.port() == 0 {
        return Err(CliError::Input(
            "--background requires a fixed non-zero --port".into(),
        ));
    }
    let mut child = vec![std::ffi::OsString::from("serve")];
    if let Some(path) = &args.path {
        child.push(path.as_os_str().to_os_string());
    }
    if let Some(model) = &args.model {
        child.push("--model".into());
        child.push(model.as_str().into());
    }
    if let Some(bind_alias) = args.bind.as_deref() {
        let address = resolve_path_bind(bind_alias)?;
        child.push("--host".into());
        child.push(address.ip().to_string().into());
        child.push("--port".into());
        child.push(address.port().to_string().into());
    } else {
        child.push("--host".into());
        child.push(args.host.clone().into());
        child.push("--port".into());
        child.push(args.port.to_string().into());
    }
    child.push("--capacity".into());
    child.push(args.capacity.to_string().into());
    child.push("--seed".into());
    child.push(args.seed.to_string().into());
    if let Some(context) = &args.max_context {
        child.push("--max-context".into());
        child.push(context.clone().into());
    }
    if args.allow_reference_fallback {
        child.push("--allow-reference-fallback".into());
    }
    if let Some(force) = &args.force_path {
        child.push("--force-path".into());
        child.push(force.clone().into());
    }
    if let Some(max_memory) = &args.max_memory {
        child.push("--max-memory".into());
        child.push(max_memory.clone().into());
    }
    if let Some(max_metal) = &args.max_metal {
        child.push("--max-metal".into());
        child.push(max_metal.clone().into());
    }
    if let Some(log_dir) = &args.log_dir {
        child.push("--log-dir".into());
        child.push(log_dir.as_os_str().to_os_string());
    }
    if args.no_log {
        child.push("--no-log".into());
    }
    if let Some(draft) = &args.draft {
        child.push("--draft".into());
        child.push(draft.clone().into());
    }
    if let Some(lora) = &args.lora {
        child.push("--lora".into());
        child.push(lora.clone().into());
    }
    if let Some(reasoning) = &args.reasoning {
        child.push("--reasoning".into());
        child.push(reasoning.clone().into());
    }
    child.push("--thinking".into());
    child.push(args.thinking.clone().into());
    if OUTPUT_QUIET.load(Ordering::Relaxed) {
        child.push("--quiet".into());
    }
    Ok((child, bind))
}

fn background_serve(args: &ServeArgs) -> Result<(), CliError> {
    let paths = OxidePaths::discover()?;
    paths.ensure()?;
    let (child_args, bind) = build_background_args(args)?;
    let address = resolve_path_bind(&bind)?;
    let port = address.port();
    let log_path = paths.logs.join(format!("server-{port}.log"));
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)?;
    let log_err = log.try_clone()?;
    let exe = std::env::var_os("OXIDE_BIN")
        .map(PathBuf::from)
        .map_or_else(std::env::current_exe, Ok)
        .map_err(CliError::Fs)?;
    let nohup = Path::new("/usr/bin/nohup");
    let mut command = if nohup.is_file() {
        let mut command = std::process::Command::new(nohup);
        command.arg(&exe);
        command
    } else {
        std::process::Command::new(&exe)
    };
    command.args(&child_args);
    command.stdin(Stdio::null());
    command.stdout(Stdio::from(log));
    command.stderr(Stdio::from(log_err));
    if let Some(key) = &args.api_key {
        command.env("OXIDE_API_KEY", key.trim());
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        command.process_group(0);
    }
    let mut child = command
        .spawn()
        .map_err(|error| CliError::Serve(format!("cannot spawn background server: {error}")))?;
    let pid = child.id();
    let probe_host = match address.ip() {
        std::net::IpAddr::V4(ip) if ip.is_unspecified() => "127.0.0.1".to_string(),
        std::net::IpAddr::V6(ip) if ip.is_unspecified() => "127.0.0.1".to_string(),
        ip => ip.to_string(),
    };
    let url = if probe_host.contains(':') {
        format!("http://[{probe_host}]:{port}")
    } else {
        format!("http://{probe_host}:{port}")
    };
    let deadline = Instant::now() + Duration::from_secs(180);
    loop {
        if let Some(status) = child.try_wait()? {
            return Err(CliError::Serve(format!(
                "background server exited before becoming ready ({status}); log {}: {}",
                log_path.display(),
                log_tail(&log_path)
            )));
        }
        if let Some((status, _)) = http_get_json(port, "/ready") {
            if status == 200 {
                success_line(format!(
                    "Oxide server running in background at {url} (pid {pid}, log {})",
                    log_path.display()
                ));
                return Ok(());
            }
        }
        if Instant::now() >= deadline {
            let _ = send_kill_signal(pid, "TERM");
            return Err(CliError::Serve(format!(
                "timed out waiting for background server readiness; log {}: {}",
                log_path.display(),
                log_tail(&log_path)
            )));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn log_tail(path: &Path) -> String {
    let Ok(text) = std::fs::read_to_string(path) else {
        return "log unavailable".into();
    };
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(20)..].join(" | ")
}

fn http_get_json(port: u16, path: &str) -> Option<(u16, serde_json::Value)> {
    let address = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream =
        std::net::TcpStream::connect_timeout(&address, Duration::from_millis(700)).ok()?;
    stream
        .set_read_timeout(Some(Duration::from_millis(700)))
        .ok()?;
    stream
        .set_write_timeout(Some(Duration::from_millis(700)))
        .ok()?;
    write!(
        stream,
        "GET {path} HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
    )
    .ok()?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw).ok()?;
    let (head, body) = raw.split_once("\r\n\r\n")?;
    let status = head
        .lines()
        .next()?
        .split_whitespace()
        .nth(1)?
        .parse::<u16>()
        .ok()?;
    let body = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked(body)
    } else {
        body.to_string()
    };
    let value = serde_json::from_str(&body).ok()?;
    Some((status, value))
}

fn decode_chunked(mut body: &str) -> String {
    let mut out = String::new();
    while let Some((size_line, rest)) = body.split_once("\r\n") {
        let size = usize::from_str_radix(size_line.trim().split(';').next().unwrap_or(""), 16);
        let Ok(size) = size else {
            break;
        };
        if size == 0 {
            break;
        }
        if rest.len() < size {
            out.push_str(rest);
            break;
        }
        out.push_str(&rest[..size]);
        body = rest[size..].strip_prefix("\r\n").unwrap_or(&rest[size..]);
    }
    out
}

fn send_kill_signal(pid: u32, signal: &str) -> Result<bool, CliError> {
    let status = std::process::Command::new("/bin/kill")
        .arg(format!("-{signal}"))
        .arg(pid.to_string())
        .stderr(Stdio::null())
        .status()
        .map_err(CliError::Fs)?;
    Ok(status.success())
}

fn pid_alive(pid: u32) -> bool {
    let Ok(status) = http_kill_zero(pid) else {
        return false;
    };
    status
}

fn http_kill_zero(pid: u32) -> Result<bool, CliError> {
    let status = std::process::Command::new("/bin/kill")
        .arg("-0")
        .arg(pid.to_string())
        .stderr(Stdio::null())
        .status()
        .map_err(CliError::Fs)?;
    Ok(status.success())
}

fn stop_server_pid(pid: u32, port: u16) -> Result<(), CliError> {
    if !send_kill_signal(pid, "TERM")? && !pid_alive(pid) {
        return Ok(());
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while pid_alive(pid) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(100));
    }
    if pid_alive(pid) {
        let _ = send_kill_signal(pid, "KILL");
        let force_deadline = Instant::now() + Duration::from_secs(2);
        while pid_alive(pid) && Instant::now() < force_deadline {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    if pid_alive(pid) {
        return Err(CliError::Serve(format!(
            "failed to stop Oxide server pid {pid} on port {port}"
        )));
    }
    Ok(())
}

struct RuntimeServerInfo {
    pid: u32,
    port: u16,
    started_at: u64,
    path: PathBuf,
}

fn stop_command(all: bool) -> Result<(), CliError> {
    let paths = OxidePaths::discover()?;
    let Ok(entries) = std::fs::read_dir(&paths.run) else {
        info_line("no running Oxide servers found");
        return Ok(());
    };
    let mut live = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let Some(port_text) = name
            .strip_prefix("server-")
            .and_then(|value| value.strip_suffix(".json"))
        else {
            continue;
        };
        let Ok(file_port) = port_text.parse::<u16>() else {
            continue;
        };
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
            let _ = std::fs::remove_file(&path);
            info_line(format!("removed invalid runtime file {}", path.display()));
            continue;
        };
        let Some(pid) = value
            .get("pid")
            .and_then(serde_json::Value::as_u64)
            .and_then(|pid| u32::try_from(pid).ok())
        else {
            let _ = std::fs::remove_file(&path);
            info_line(format!("removed invalid runtime file {}", path.display()));
            continue;
        };
        let port = value
            .get("port")
            .and_then(serde_json::Value::as_u64)
            .and_then(|port| u16::try_from(port).ok())
            .filter(|port| *port == file_port)
            .unwrap_or(file_port);
        let started_at = value
            .get("started_at")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let verified = http_get_json(port, "/health").is_some_and(|(status, health)| {
            status == 200
                && health.get("pid").and_then(serde_json::Value::as_u64) == Some(u64::from(pid))
        });
        if verified {
            live.push(RuntimeServerInfo {
                pid,
                port,
                started_at,
                path,
            });
        } else {
            let _ = std::fs::remove_file(&path);
            info_line(format!(
                "removed stale runtime file for port {port} (pid {pid})"
            ));
        }
    }
    live.sort_by(|left, right| {
        right
            .started_at
            .cmp(&left.started_at)
            .then_with(|| right.port.cmp(&left.port))
    });
    if live.is_empty() {
        info_line("no running Oxide servers found");
        return Ok(());
    }
    let targets: Vec<RuntimeServerInfo> = if all {
        live
    } else {
        live.into_iter().take(1).collect()
    };
    for server in targets {
        stop_server_pid(server.pid, server.port)?;
        let _ = std::fs::remove_file(&server.path);
        success_line(format!(
            "stopped Oxide server pid {} on port {}",
            server.pid, server.port
        ));
    }
    Ok(())
}

fn download_stdio(quiet: bool) -> (Stdio, Stdio) {
    if quiet {
        (Stdio::null(), Stdio::null())
    } else {
        (Stdio::inherit(), Stdio::inherit())
    }
}

fn execute_hf_download(model_id: &str, program: &Path, quiet: bool) -> Result<(), CliError> {
    let id = model_id.trim();
    if id.is_empty() {
        return Err(CliError::Input("model id must not be empty".into()));
    }
    if id.starts_with('-') || id.chars().any(char::is_whitespace) {
        return Err(CliError::Input(format!(
            "invalid Hugging Face model id `{model_id}`"
        )));
    }
    let (stdout, stderr) = download_stdio(quiet);
    let mut command = std::process::Command::new(program);
    command.arg("download").arg(id);
    command.stdin(Stdio::null());
    command.stdout(stdout);
    command.stderr(stderr);
    let status = command.status().map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            CliError::Download(format!(
                "`hf` is required to download {id}; install the Hugging Face CLI (huggingface_hub) and retry"
            ))
        } else {
            CliError::Download(format!("failed to run `hf download {id}`: {error}"))
        }
    })?;
    if !status.success() {
        return Err(CliError::Download(format!(
            "`hf download {id}` failed with status {status}"
        )));
    }
    Ok(())
}

fn download_command(model_id: &str) -> Result<(), CliError> {
    execute_hf_download(
        model_id,
        Path::new("hf"),
        OUTPUT_QUIET.load(Ordering::Relaxed),
    )?;
    if let Ok(paths) = OxidePaths::discover() {
        info_line(format!("Hugging Face cache: {}", paths.hf_cache.display()));
    }
    success_line(format!("downloaded {}", model_id.trim()));
    Ok(())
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
    outln!(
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
    outln!();
    if tokenizer.is_some() {
        outln!("decoded      {rendered:?}");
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
    outln!(
        "spec         {} cycle(s) · {} drafted · {} accepted ({:.1}%) · {} rejected cycle(s) · {:.2} token(s)/cycle",
        stats.cycles,
        stats.drafted,
        stats.accepted,
        stats.acceptance() * 100.0,
        stats.rejected,
        stats.tokens_per_cycle()
    );
    if !matcher.is_empty() {
        outln!("stop         {} sequence(s) armed", stops.len());
    }
    outln!("seed         {seed} · greedy · deterministic");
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
    fn bare_oxide_defaults_to_serve_with_options() {
        let cli = Cli::try_parse_from(["oxide"]).expect("bare parse");
        let Command::Serve(args) = cli.into_command() else {
            panic!("bare invocation must serve");
        };
        assert_eq!(args.host, "127.0.0.1");
        assert_eq!(args.port, 1234);
        assert!(args.bind.is_none());
        assert!(args.model.is_none());
        assert!(args.path.is_none());

        let cli = Cli::try_parse_from(["oxide", "--model", "qwen", "--port", "4321"])
            .expect("default serve options parse");
        let Command::Serve(args) = cli.into_command() else {
            panic!("bare options must serve");
        };
        assert_eq!(args.model.as_deref(), Some("qwen"));
        assert_eq!(args.port, 4321);
    }

    #[test]
    fn explicit_serve_matches_the_default_form() {
        let cli =
            Cli::try_parse_from(["oxide", "serve", "/models/qwen"]).expect("explicit serve parses");
        let Command::Serve(args) = cli.into_command() else {
            panic!("explicit serve must stay serve");
        };
        assert_eq!(args.path.as_deref(), Some(Path::new("/models/qwen")));
        assert!(args.model.is_none());
    }

    #[test]
    fn serve_model_and_path_conflict_in_both_forms() {
        assert!(
            Cli::try_parse_from(["oxide", "--model", "qwen", "/models/qwen"]).is_err(),
            "bare form must reject model plus path"
        );
        assert!(
            Cli::try_parse_from(["oxide", "serve", "--model", "qwen", "/models/qwen"]).is_err(),
            "explicit form must reject model plus path"
        );
        assert!(
            Cli::try_parse_from(["oxide", "tui", "--port", "1234"]).is_ok(),
            "subcommands must keep their own options"
        );
        assert!(
            Cli::try_parse_from(["oxide", "tui", "--model", "qwen", "--no-spawn"]).is_ok(),
            "subcommand options must not leak into serve parsing"
        );
    }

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

    fn clap_error(args: &[&str]) -> clap::Error {
        match Cli::try_parse_from(args) {
            Err(error) => error,
            Ok(_) => panic!("expected clap error for {args:?}"),
        }
    }

    #[test]
    fn version_and_help_forms_parse() {
        let cli = Cli::try_parse_from(["oxide", "version"]).expect("version parse");
        assert!(matches!(cli.into_command(), Command::Version));
        let err = clap_error(&["oxide", "--version"]);
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayVersion);
        assert!(
            err.to_string().contains(env!("CARGO_PKG_VERSION")),
            "clap version must match the crate version"
        );
        let err = clap_error(&["oxide", "-h"]);
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayHelp);
        let err = clap_error(&["oxide", "--help"]);
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayHelp);
        let err = clap_error(&["oxide", "help"]);
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayHelp);
        let err = clap_error(&["oxide", "help", "download"]);
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayHelp);
        assert!(err.to_string().contains("Hugging Face"));
        let err = clap_error(&["oxide", "download", "--help"]);
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayHelp);
    }

    #[test]
    fn host_port_and_bind_resolve() {
        let cli = Cli::try_parse_from(["oxide", "--host", "1.2.3.4", "--port", "4321"])
            .expect("parse host port");
        let Command::Serve(args) = cli.into_command() else {
            panic!("serve");
        };
        assert_eq!(args.host, "1.2.3.4");
        assert_eq!(args.port, 4321);
        assert_eq!(
            resolve_bind(&args.host, args.port, args.bind.as_deref()).unwrap(),
            "1.2.3.4:4321"
        );
        let cli = Cli::try_parse_from(["oxide", "serve", "--bind", "127.0.0.1:4567"])
            .expect("compat bind");
        let Command::Serve(args) = cli.into_command() else {
            panic!("serve");
        };
        assert_eq!(
            resolve_bind(&args.host, args.port, args.bind.as_deref()).unwrap(),
            "127.0.0.1:4567"
        );
        assert!(resolve_bind("nope", 1234, None).is_err());
    }

    #[test]
    fn context_values_parse_case_insensitively() {
        assert_eq!(parse_context("1k").unwrap(), 1024);
        assert_eq!(parse_context("4K").unwrap(), 4096);
        assert_eq!(parse_context("1000").unwrap(), 1000);
        assert_eq!(parse_context("10k").unwrap(), 10_240);
        assert_eq!(parse_context("1M").unwrap(), 1_048_576);
        assert_eq!(parse_context("512k").unwrap(), 524_288);
        assert_eq!(parse_context("230000").unwrap(), 230_000);
        assert!(parse_context("nope").is_err());
        assert!(parse_context("4G").is_err());
    }

    #[test]
    fn reasoning_and_thinking_arguments_parse() {
        assert_eq!(
            parse_reasoning_arg(Some("none")).unwrap(),
            Some(ReasoningLevel::Off)
        );
        assert_eq!(
            parse_reasoning_arg(Some("off")).unwrap(),
            Some(ReasoningLevel::Off)
        );
        assert_eq!(
            parse_reasoning_arg(Some("xhigh")).unwrap(),
            Some(ReasoningLevel::XHigh)
        );
        assert_eq!(
            parse_reasoning_arg(Some("max")).unwrap(),
            Some(ReasoningLevel::Max)
        );
        assert!(parse_reasoning_arg(Some("wild")).is_err());
        assert_eq!(ThinkingMode::parse("on"), Some(ThinkingMode::On));
        assert_eq!(ThinkingMode::parse("OFF"), Some(ThinkingMode::Off));
        assert_eq!(ThinkingMode::parse("auto"), Some(ThinkingMode::Auto));
        assert!(ThinkingMode::parse("sometimes").is_none());
    }

    #[test]
    fn background_args_use_host_and_port_without_leaking_api_key() {
        let cli = Cli::try_parse_from([
            "oxide",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "4321",
            "--background",
            "--api-key",
            "secret",
        ])
        .expect("parse");
        let Command::Serve(args) = cli.into_command() else {
            panic!("serve");
        };
        let (child, bind) = build_background_args(&args).unwrap();
        assert_eq!(bind, "127.0.0.1:4321");
        let text: Vec<String> = child
            .iter()
            .map(|value| value.to_string_lossy().into_owned())
            .collect();
        assert!(text.contains(&"--host".to_string()));
        assert!(text.contains(&"--port".to_string()));
        assert!(text.contains(&"4321".to_string()));
        assert!(!text.contains(&"--bind".to_string()));
        assert!(!text.contains(&"--background".to_string()));
        assert!(!text.contains(&"--api-key".to_string()));
        assert!(!text.contains(&"secret".to_string()));
    }

    #[test]
    fn serve_example_accepts_hf_repo_queries() {
        let cli = Cli::try_parse_from([
            "oxide",
            "serve",
            "--model",
            "mlx-community/Qwen4-35B-A3B-4bit",
            "--draft",
            "incoai/Qwen4-35B-A3B-DFlash2",
            "--lora",
            "harness-hub/Qwen4-35B-A3B-opencode-adapted-xhigh-preview",
        ])
        .expect("example serve command parses");
        let Command::Serve(args) = cli.into_command() else {
            panic!("serve");
        };
        assert_eq!(
            args.model.as_deref(),
            Some("mlx-community/Qwen4-35B-A3B-4bit")
        );
        assert_eq!(args.draft.as_deref(), Some("incoai/Qwen4-35B-A3B-DFlash2"));
        assert_eq!(
            args.lora.as_deref(),
            Some("harness-hub/Qwen4-35B-A3B-opencode-adapted-xhigh-preview")
        );
    }

    #[test]
    fn auto_context_fits_budget_and_stays_even() {
        let root = std::env::temp_dir().join(format!("oxide-auto-context-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(
            root.join("config.json"),
            r#"{
                "model_type": "qwen4",
                "architectures": ["Qwen4ForConditionalGeneration"],
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 1000,
                "max_position_embeddings": 4096,
                "layer_types": ["full_attention", "full_attention"]
            }"#,
        )
        .unwrap();
        let small = Bytes(16 * 1024 * 1024);
        let limits = Some(MemoryLimits::new(small, None));
        let (context, estimate) = auto_context(&root, 4096, 1, limits, 0).unwrap();
        assert!(context >= 2);
        assert_eq!(context % 2, 0);
        assert!(context <= 4096);
        assert!(estimate.resident_required <= estimate.budget);
        let tiny = Some(MemoryLimits::new(Bytes(1024 * 1024), None));
        let (smaller, _) = auto_context(&root, 4096, 1, tiny, 0).unwrap_or((2, estimate));
        assert!(smaller >= 2);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn write_fake_hf(dir: &Path, script: &str) -> PathBuf {
        let path = dir.join("hf");
        std::fs::write(&path, script).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut permissions = std::fs::metadata(&path).unwrap().permissions();
            permissions.set_mode(0o755);
            std::fs::set_permissions(&path, permissions).unwrap();
        }
        path
    }

    #[test]
    fn download_command_validates_and_runs_fake_hf() {
        assert!(execute_hf_download("", Path::new("/bin/true"), true).is_err());
        assert!(execute_hf_download("--flag", Path::new("/bin/true"), true).is_err());
        assert!(execute_hf_download("bad id", Path::new("/bin/true"), true).is_err());
        let root = std::env::temp_dir().join(format!("oxide-hf-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let marker = root.join("marker");
        let script = write_fake_hf(
            &root,
            &format!(
                "#!/bin/sh\nprintf '%s' \"$*\" > '{}'\nif [ /dev/stdout -ef /dev/null ]; then printf quiet > '{}'; else printf noisy > '{}'; fi\n",
                marker.display(),
                root.join("mode").display(),
                root.join("mode").display()
            ),
        );
        execute_hf_download("Org/Model", &script, true).unwrap();
        assert_eq!(
            std::fs::read_to_string(&marker).unwrap(),
            "download Org/Model"
        );
        assert_eq!(std::fs::read_to_string(root.join("mode")).unwrap(), "quiet");
        let fail = write_fake_hf(&root, "#!/bin/sh\necho hf failure >&2\nexit 3\n");
        let error = execute_hf_download("Org/Model", &fail, true).expect_err("nonzero exit");
        assert!(error.to_string().contains("Org/Model"));
        assert!(error.to_string().contains("exit status"));
        let missing = execute_hf_download("Org/Model", &root.join("missing-hf"), true)
            .expect_err("missing hf");
        assert!(missing.to_string().contains("`hf` is required"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn chunked_http_bodies_are_decoded() {
        assert_eq!(
            decode_chunked("4\r\n{\"a\"\r\n2\r\n:1\r\n1\r\n}\r\n0\r\n\r\n"),
            "{\"a\":1}"
        );
    }
}
