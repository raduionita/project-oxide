//! The engine actor.
//!
//! Serving is a single-owner problem: one thread owns the model state, the
//! scheduler, and every buffer those touch. HTTP handlers never reach into a
//! model; they submit a request over a bounded channel and read tokens back from
//! a bounded channel of their own. That keeps `oxide-serve` free of shared
//! mutable state and keeps the decode loop off the async runtime.
//!
//! Requests are served through [`Scheduler`], so the 30 ms turn quantum, the
//! admission rule and the prefix cache are the same mechanisms the rest of the
//! engine uses, not a second implementation.

use std::collections::VecDeque;
use std::fmt::{self, Write as _};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use flume::{Receiver, Sender};
use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use oxide_engine::reasoning::{
    PostThinking, ReasoningConfig, ReasoningSplitter, Section, StreamChunk,
};
use oxide_engine::sampler::{Sampler, SamplerConfig};
use oxide_engine::session::StopSequences;
use oxide_engine::slots::{Scheduler, SlotId, SlotProgress, TURN_QUANTUM};
use oxide_engine::stats::{GenerationStats, RunLog, hash_tokens, new_request_id, new_session_id};
use oxide_engine::{EngineError, ProposalState, Proposer, Result};
use oxide_models::{Checkpoint, ReferenceConfig, ReferenceModel};

/// Text to tokens.
pub type Encoder = Arc<dyn Fn(&str) -> Vec<u32> + Send + Sync>;
/// Attention taps captured during one prefill.
pub type TapCapture = Vec<Vec<Vec<f32>>>;
/// Attention taps captured during one forward pass.
pub type TapFrame = Vec<Vec<f32>>;

/// Generated ids to text.
pub type Decoder = Arc<dyn Fn(&[u32]) -> String + Send + Sync>;

/// The slice of a model the scheduler drives.
pub trait ChatModel {
    /// Clears conversation state.
    fn reset(&mut self);
    /// Runs every prompt token and returns the last logits.
    fn prefill(&mut self, tokens: &[u32]) -> std::result::Result<Vec<f32>, String>;
    /// Runs one token and returns the logits.
    fn forward(&mut self, token: u32) -> std::result::Result<Vec<f32>, String>;
    /// Copies the cache for prefix reuse.
    fn checkpoint(&self) -> Checkpoint;
    /// Restores a cache, or explains why it cannot.
    fn restore(&mut self, checkpoint: &Checkpoint) -> std::result::Result<(), String>;
    /// Current position.
    fn position(&self) -> usize;
    /// Prefills while capturing attention taps.
    fn prefill_taps(
        &mut self,
        tokens: &[u32],
    ) -> std::result::Result<(Vec<f32>, TapCapture), String> {
        self.prefill(tokens).map(|logits| (logits, Vec::new()))
    }
    /// Forwards one token while capturing attention taps.
    fn forward_taps(
        &mut self,
        token: u32,
    ) -> std::result::Result<(Vec<f32>, Vec<Vec<f32>>), String> {
        self.forward(token).map(|logits| (logits, Vec::new()))
    }
}

impl ChatModel for ReferenceModel {
    fn reset(&mut self) {
        Self::reset(self);
    }

    fn prefill(&mut self, tokens: &[u32]) -> std::result::Result<Vec<f32>, String> {
        Self::prefill(self, tokens).map_err(|error| error.to_string())
    }

    fn forward(&mut self, token: u32) -> std::result::Result<Vec<f32>, String> {
        Self::forward(self, token).map_err(|error| error.to_string())
    }

    fn checkpoint(&self) -> Checkpoint {
        Self::checkpoint(self)
    }

    fn restore(&mut self, checkpoint: &Checkpoint) -> std::result::Result<(), String> {
        Self::restore(self, checkpoint).map_err(|error| error.to_string())
    }

    fn position(&self) -> usize {
        Self::position(self)
    }
}

impl ChatModel for Qwen4Model {
    fn reset(&mut self) {
        Self::reset(self);
    }

    fn prefill(&mut self, tokens: &[u32]) -> std::result::Result<Vec<f32>, String> {
        Self::prefill(self, tokens).map_err(|error| error.to_string())
    }

    fn forward(&mut self, token: u32) -> std::result::Result<Vec<f32>, String> {
        Self::forward(self, token).map_err(|error| error.to_string())
    }

    fn checkpoint(&self) -> Checkpoint {
        Checkpoint::empty(self.config().vocab)
    }

    fn restore(&mut self, _checkpoint: &Checkpoint) -> std::result::Result<(), String> {
        Err("Qwen4 KV checkpoints are not implemented".to_string())
    }

    fn position(&self) -> usize {
        Self::position(self)
    }
    fn prefill_taps(
        &mut self,
        tokens: &[u32],
    ) -> std::result::Result<(Vec<f32>, TapCapture), String> {
        oxide_engine::LanguageModel::prefill_taps(self, tokens).map_err(|error| error.to_string())
    }
    fn forward_taps(
        &mut self,
        token: u32,
    ) -> std::result::Result<(Vec<f32>, Vec<Vec<f32>>), String> {
        oxide_engine::LanguageModel::forward_taps(self, token).map_err(|error| error.to_string())
    }
}

/// Weights loaded once and shared by every request.
#[derive(Clone)]
pub enum SharedModel {
    /// Dense reference weights.
    Dense(Arc<ReferenceModel>),
    /// `Qwen4` `MoE` weights.
    Qwen4(Arc<Qwen4Weights>),
    /// `Qwen4` weights with attention taps and a pinned draft checkpoint.
    Qwen4Spec {
        /// Shared target weights.
        weights: Arc<Qwen4Weights>,
        /// Layers whose attention input feeds the draft.
        taps: Vec<usize>,
        /// Draft checkpoint directory.
        draft: PathBuf,
        /// Draft proposal depth.
        depth: usize,
    },
}

/// Why a generation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model reached the end of its context or an end-of-sequence token.
    Eos,
    /// The caller's token cap was reached.
    Length,
    /// A stop sequence appeared in the decoded text.
    Stop,
    /// The client went away or the request was refused.
    Cancelled,
}

impl FinishReason {
    /// The string the `OpenAI` dialect uses for this reason.
    #[must_use]
    pub fn openai(self) -> &'static str {
        match self {
            Self::Eos | Self::Stop | Self::Cancelled => "stop",
            Self::Length => "length",
        }
    }

    /// The finish label used in stats and run logs.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Eos => "eos",
            Self::Length => "length",
            Self::Stop => "stop",
            Self::Cancelled => "cancelled",
        }
    }
}

/// One increment of progress a handler can forward to a client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// A section of text, already attributed to the reasoning or content stream.
    Chunk {
        /// Which stream the text belongs to.
        section: Section,
        /// The text itself.
        text: String,
    },
    /// Generation finished.
    Done {
        /// Why it finished.
        reason: FinishReason,
        /// Tokens produced.
        tokens: usize,
        /// Tokens classified as reasoning.
        reasoning_tokens: usize,
        /// Visible tokens emitted, in order, for callers that need raw ids.
        ids: Vec<u32>,
        /// Timing and session metadata, absent for a refusal.
        stats: Option<Box<GenerationStats>>,
    },
}

/// What a draft request reports back.
#[derive(Debug, Clone, PartialEq)]
pub struct Draft {
    /// The token the model would emit next.
    pub token: u32,
    /// The checkpoint covering `prompt + token`.
    pub checkpoint: Checkpoint,
    /// Tokens covered by the checkpoint.
    pub position: usize,
}

/// A point-in-time view of the engine, for `/status`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Status {
    /// Slots the engine can run at once.
    pub capacity: usize,
    /// Slots currently holding a request.
    pub active: usize,
    /// Prompts held in the prefix cache.
    pub cached_prefixes: usize,
    /// Turn quantum in milliseconds.
    pub quantum_ms: u64,
    /// Code path the engine is running. Never blank: a reference build says so.
    pub path: String,
    /// Whether this build runs the synthetic reference model.
    pub reference: bool,
    /// Context the engine will accept.
    pub max_context: usize,
}

/// Counters for `/metrics`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Counters {
    /// Requests accepted.
    pub requests: u64,
    /// Requests refused (bad prompt or no free slot).
    pub refused: u64,
    /// Tokens produced across all requests.
    pub tokens: u64,
    /// Prefix-cache hits.
    pub cache_hits: u64,
    /// Prompt tokens prefilled.
    pub prompt_tokens: u64,
    /// Visible output tokens produced.
    pub completion_tokens: u64,
    /// Prefill time in nanoseconds.
    pub prefill_nanos: u64,
    /// Decode time in nanoseconds.
    pub decode_nanos: u64,
}

/// Engine settings. Typed and explicit: no environment variables, no knobs that
/// change behaviour behind the operator's back.
#[derive(Clone)]
pub struct EngineConfig {
    /// Slots the engine runs at once.
    pub capacity: usize,
    /// Largest position the model will accept.
    pub max_context: usize,
    /// Seed for the reference weights.
    pub seed: u64,
    /// Shape of the reference model, ignored when `checkpoint` is set.
    pub model: ReferenceConfig,
    /// Directory whose weights the engine loads, `None` for synthetic weights.
    pub checkpoint: Option<PathBuf>,
    /// Packed slab to read instead of the checkpoint shards.
    pub slab: Option<PathBuf>,
    /// Every token that ends generation, empty to run to the cap.
    pub stop_tokens: Vec<u32>,
    /// Weights loaded once at startup and shared by every request.
    pub shared: Option<SharedModel>,
    /// Turn quantum.
    pub quantum: Duration,
    /// Reasoning markers and budget.
    pub reasoning: ReasoningConfig,
    /// Id of the opening marker when the tokenizer marks it special, `None` otherwise.
    ///
    /// A special marker is dropped by the decoder, so the engine has to read it
    /// from the token ids instead of the text stream.
    pub reasoning_open_token: Option<u32>,
    /// Id of the closing marker when the tokenizer marks it special.
    pub reasoning_close_token: Option<u32>,
    /// What to do with the reasoning span afterwards.
    pub post_thinking: PostThinking,
    /// Generated ids to text. The engine turns the result into deltas, so a
    /// byte-level tokenizer can finish a multi-byte character across tokens.
    pub decode: Decoder,
    /// Display name for the code path, reported by `/status`.
    pub path: String,
    /// Name reported to clients and written to run logs.
    pub model_name: String,
    /// Append-only per-session log, disabled when unset.
    pub run_log: Option<Arc<RunLog>>,
}

impl fmt::Debug for EngineConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EngineConfig")
            .field("capacity", &self.capacity)
            .field("max_context", &self.max_context)
            .field("seed", &self.seed)
            .field("checkpoint", &self.checkpoint)
            .field("slab", &self.slab)
            .field("stop_tokens", &self.stop_tokens)
            .field("shared", &self.shared.is_some())
            .field("quantum", &self.quantum)
            .field("reasoning", &self.reasoning)
            .field("reasoning_open_token", &self.reasoning_open_token)
            .field("reasoning_close_token", &self.reasoning_close_token)
            .field("post_thinking", &self.post_thinking)
            .field("path", &self.path)
            .field("model_name", &self.model_name)
            .field("run_log", &self.run_log.as_ref().map(|log| log.dir()))
            .finish_non_exhaustive()
    }
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            capacity: 4,
            max_context: 8192,
            seed: 42,
            model: ReferenceConfig::tiny(),
            checkpoint: None,
            slab: None,
            stop_tokens: Vec::new(),
            shared: None,
            quantum: TURN_QUANTUM,
            reasoning: ReasoningConfig::default(),
            reasoning_open_token: None,
            reasoning_close_token: None,
            post_thinking: PostThinking::Prune,
            decode: Arc::new(|tokens| {
                tokens.iter().fold(String::new(), |mut out, token| {
                    let _ = write!(out, "<{token}>");
                    out
                })
            }),
            path: "reference".to_string(),
            model_name: "oxide".to_string(),
            run_log: None,
        }
    }
}

/// A generation request, already validated by the caller's dialect layer.
#[derive(Debug, Clone)]
pub struct Generate {
    /// Prompt tokens.
    pub prompt: Vec<u32>,
    /// Token cap.
    pub max_tokens: usize,
    /// Sampler settings.
    pub sampling: SamplerConfig,
    /// Stop sequences applied to decoded text.
    pub stop: Vec<String>,
    /// Whether to split reasoning out of the content stream.
    pub reasoning: bool,
    /// Restore this checkpoint instead of prefilling the prompt from scratch.
    pub resume: Option<Checkpoint>,
    /// Id shared by the response and the log line.
    pub request_id: String,
    /// Chat session that selects the log file.
    pub session_id: String,
    /// Override the reasoning token budget for this request.
    pub reasoning_budget: Option<usize>,
    /// Client dialect, stored in the log.
    pub transport: String,
    /// Whether the client asked for SSE.
    pub streamed: bool,
}

impl Generate {
    /// A request with default sampling.
    #[must_use]
    pub fn new(prompt: Vec<u32>, max_tokens: usize) -> Self {
        Self {
            prompt,
            max_tokens,
            sampling: SamplerConfig::default(),
            stop: Vec::new(),
            reasoning: true,
            resume: None,
            request_id: String::new(),
            session_id: String::new(),
            reasoning_budget: None,
            transport: "engine".to_string(),
            streamed: false,
        }
    }
}

/// Handle the HTTP layer holds. Cloneable, and the only way to reach the actor.
#[derive(Clone)]
pub struct EngineHandle {
    tx: Sender<Command>,
    counters: Arc<CountersCell>,
}

#[derive(Debug)]
enum Command {
    Generate {
        request: Generate,
        events: Sender<Event>,
    },
    Draft {
        prompt: Vec<u32>,
        reply: Sender<Result<Draft>>,
    },
    Status {
        reply: Sender<Status>,
    },
    Cancel,
    Shutdown,
}

struct CountersCell {
    requests: AtomicU64,
    refused: AtomicU64,
    tokens: AtomicU64,
    cache_hits: AtomicU64,
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    prefill_nanos: AtomicU64,
    decode_nanos: AtomicU64,
}

impl EngineHandle {
    /// Submits a request and returns the stream of its events.
    ///
    /// The channel is bounded, so a slow client applies backpressure to the
    /// engine instead of growing a queue.
    ///
    /// # Errors
    /// Returns [`oxide_engine::EngineError::Config`] when the actor is gone.
    pub fn generate(&self, request: Generate) -> Result<Receiver<Event>> {
        let (tx, rx) = flume::bounded(STREAM_DEPTH);
        self.counters.requests.fetch_add(1, Ordering::Relaxed);
        self.tx
            .send(Command::Generate {
                request,
                events: tx,
            })
            .map_err(|_| stopped())?;
        Ok(rx)
    }

    /// Prefills `prompt` and returns the next token plus a checkpoint.
    ///
    /// # Errors
    /// Returns [`oxide_engine::EngineError::Config`] when the actor is gone, the
    /// prompt is empty, or it exceeds the engine's context.
    pub fn draft(&self, prompt: Vec<u32>) -> Result<Draft> {
        let (tx, rx) = flume::bounded(1);
        self.tx
            .send(Command::Draft { prompt, reply: tx })
            .map_err(|_| stopped())?;
        rx.recv().map_err(|_| stopped())?
    }

    /// Current engine state.
    ///
    /// # Errors
    /// Returns [`oxide_engine::EngineError::Config`] when the actor is gone.
    pub fn status(&self) -> Result<Status> {
        let (tx, rx) = flume::bounded(1);
        self.tx
            .send(Command::Status { reply: tx })
            .map_err(|_| stopped())?;
        rx.recv().map_err(|_| stopped())
    }

    /// Cancels every active request, keeping the actor alive for shutdown.
    pub fn cancel(&self) {
        let _ = self.tx.send(Command::Cancel);
    }

    /// A snapshot of the counters.
    #[must_use]
    pub fn counters(&self) -> Counters {
        Counters {
            requests: self.counters.requests.load(Ordering::Relaxed),
            refused: self.counters.refused.load(Ordering::Relaxed),
            tokens: self.counters.tokens.load(Ordering::Relaxed),
            cache_hits: self.counters.cache_hits.load(Ordering::Relaxed),
            prompt_tokens: self.counters.prompt_tokens.load(Ordering::Relaxed),
            completion_tokens: self.counters.completion_tokens.load(Ordering::Relaxed),
            prefill_nanos: self.counters.prefill_nanos.load(Ordering::Relaxed),
            decode_nanos: self.counters.decode_nanos.load(Ordering::Relaxed),
        }
    }
}

/// One request's model: shared weights plus a fresh cache.
fn build_model(config: &EngineConfig) -> Result<Box<dyn ChatModel>> {
    if let Some(shared) = &config.shared {
        return Ok(match shared {
            SharedModel::Dense(model) => Box::new(model.share()),
            SharedModel::Qwen4(weights) => Box::new(Qwen4Model::from_weights(weights.clone())),
            SharedModel::Qwen4Spec { weights, taps, .. } => {
                Box::new(Qwen4Model::from_weights_with_context_taps(
                    weights.clone(),
                    config.max_context,
                    taps,
                ))
            }
        });
    }
    load_model(config)
}

/// Loads a slab, a checkpoint, or the synthetic weights, in that order.
fn load_model(config: &EngineConfig) -> Result<Box<dyn ChatModel>> {
    if let Some(slab) = &config.slab {
        let dir = config
            .checkpoint
            .as_deref()
            .ok_or_else(|| EngineError::Config("a slab needs its config directory".to_string()))?;
        return ReferenceModel::from_slab(slab, dir)
            .map(|model| Box::new(model) as Box<dyn ChatModel>)
            .map_err(|error| EngineError::Config(error.to_string()));
    }
    if let Some(dir) = &config.checkpoint {
        return ReferenceModel::from_checkpoint(dir)
            .map(|model| Box::new(model) as Box<dyn ChatModel>)
            .map_err(|error| EngineError::Config(error.to_string()));
    }
    ReferenceModel::random(config.model, config.max_context, config.seed)
        .map(|model| Box::new(model) as Box<dyn ChatModel>)
        .map_err(|error| EngineError::Config(error.to_string()))
}

fn stopped() -> oxide_engine::EngineError {
    oxide_engine::EngineError::Config("the engine actor has stopped".to_string())
}

/// The actor thread. Dropping it asks the thread to stop and waits for it.
pub struct Engine {
    handle: EngineHandle,
    thread: Option<JoinHandle<()>>,
    config: EngineConfig,
}

impl Engine {
    /// Starts the actor.
    ///
    /// # Errors
    /// Returns [`oxide_engine::EngineError::Config`] for a degenerate
    /// configuration or a model that cannot be built.
    pub fn start(config: EngineConfig) -> Result<Self> {
        if config.capacity == 0 {
            return Err(oxide_engine::EngineError::Config(
                "the engine needs at least one slot".to_string(),
            ));
        }
        if config.max_context == 0 {
            return Err(oxide_engine::EngineError::Config(
                "the engine needs a non-zero context".to_string(),
            ));
        }
        config.reasoning.validate()?;
        // Fail at boot when the checkpoint is unusable; a caller that loaded
        // shared weights has already paid the cost.
        if config.shared.is_none() {
            let _ = load_model(&config)?;
        }

        let (tx, rx) = flume::bounded(COMMAND_DEPTH);
        let counters = Arc::new(CountersCell {
            requests: AtomicU64::new(0),
            refused: AtomicU64::new(0),
            tokens: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            completion_tokens: AtomicU64::new(0),
            prefill_nanos: AtomicU64::new(0),
            decode_nanos: AtomicU64::new(0),
        });
        let handle = EngineHandle {
            tx,
            counters: Arc::clone(&counters),
        };
        let worker = config.clone();
        let thread = thread::Builder::new()
            .name("oxide-engine-actor".to_string())
            .spawn(move || run(&worker, &rx, &counters))
            .map_err(|error| {
                oxide_engine::EngineError::Config(format!(
                    "could not start the engine thread: {error}"
                ))
            })?;
        Ok(Self {
            handle,
            thread: Some(thread),
            config,
        })
    }

    /// A handle for the HTTP layer.
    #[must_use]
    pub fn handle(&self) -> EngineHandle {
        self.handle.clone()
    }

    /// The configuration this engine was started with.
    #[must_use]
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Stops the actor and waits for it.
    pub fn shutdown(&mut self) {
        let _ = self.handle.tx.send(Command::Shutdown);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.handle.tx.send(Command::Shutdown);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

const COMMAND_DEPTH: usize = 64;
const STREAM_DEPTH: usize = 64;
const IDLE_WAIT: Duration = Duration::from_millis(5);

/// Per-slot state the scheduler advances.
struct SlotEngine {
    model: Box<dyn ChatModel>,
    sampler: Sampler,
    stop: StopSequences,
    events: Option<Sender<Event>>,
    decode: Decoder,
    splitter: Option<ReasoningSplitter>,
    /// Close marker id and text, when the tokenizer marks it special.
    close_marker: Option<(u32, String)>,
    history: Vec<u32>,
    generated: Vec<u32>,
    decoded: String,
    stop_tokens: Vec<u32>,
    prefilled: usize,
    max_tokens: usize,
    produced: usize,
    prefill_done: bool,
    finished: Option<FinishReason>,
    pending: Option<Vec<f32>>,
    reasoning_tokens: usize,
    resume: Option<Checkpoint>,
    prompt_checkpoint: Option<Checkpoint>,
    proposer: Option<Box<dyn Proposer>>,
    taps: TapCapture,
    drafted: VecDeque<u32>,
    spec_depth: usize,
    greedy: bool,
    observed_history: usize,
    post: PostThinking,
    admitted_at: Instant,
    prefill: Duration,
    prefill_tokens: usize,
    first_token_at: Option<Instant>,
    prompt_tokens: usize,
    input_hash: String,
    request_id: String,
    session_id: String,
    transport: String,
    streamed: bool,
}

/// What one scheduler turn produced.
enum Turn {
    /// Nothing to report (the prefill ran).
    Idle,
    /// One token.
    Token(u32),
    /// The slot is done.
    Finished,
}

impl SlotEngine {
    /// One scheduler turn: finish the prefill, or produce one token.
    fn advance(&mut self, prompt: &[u32]) -> Turn {
        if self.finished.is_some() {
            return Turn::Finished;
        }
        if !self.prefill_done {
            return self.prefill(prompt);
        }
        let Some(mut logits) = self.pending.take() else {
            self.finished = Some(FinishReason::Eos);
            return Turn::Finished;
        };
        // Speculative drafts are accepted only when greedy sampling matches the exact target argmax.
        let drafted = if self.greedy {
            self.drafted.pop_front()
        } else {
            None
        };
        let token = match drafted {
            Some(candidate) if argmax_token(&logits) == candidate => candidate,
            Some(_) => {
                self.drafted.clear();
                let Ok(token) = self.sampler.sample(&mut logits, &self.history) else {
                    self.finished = Some(FinishReason::Cancelled);
                    return Turn::Finished;
                };
                token
            }
            None => {
                let Ok(token) = self.sampler.sample(&mut logits, &self.history) else {
                    self.finished = Some(FinishReason::Cancelled);
                    return Turn::Finished;
                };
                token
            }
        };
        self.history.push(token);
        self.produced += 1;
        self.first_token_at.get_or_insert_with(Instant::now);

        // Any configured stop token ends the turn and never reaches the stream.
        if self.stop_tokens.contains(&token) {
            self.finished = Some(FinishReason::Eos);
        } else {
            self.generated.push(token);
            self.deliver_close_marker(token);
            let text = self.next_text();
            self.deliver(&text, false);
            if self.produced >= self.max_tokens {
                self.finished = Some(FinishReason::Length);
            } else if self.stop.observe(&text) {
                self.finished = Some(FinishReason::Stop);
            }
        }

        if self.finished.is_none() {
            if self.proposer.is_some() {
                match self.model.forward_taps(token) {
                    Ok((next, taps)) => {
                        self.pending = Some(next);
                        if !taps.is_empty() {
                            self.taps.push(taps);
                        }
                        self.refresh_drafts();
                    }
                    Err(_) => self.finished = Some(FinishReason::Eos),
                }
            } else {
                match self.model.forward(token) {
                    Ok(next) => self.pending = Some(next),
                    Err(_) => self.finished = Some(FinishReason::Eos),
                }
            }
        }
        if self.finished.is_some() {
            self.deliver("", true);
            return Turn::Finished;
        }
        Turn::Token(token)
    }

    /// Hands a special close marker to the splitter, since decode drops it.
    fn deliver_close_marker(&mut self, token: u32) {
        let Some((id, marker)) = self.close_marker.clone() else {
            return;
        };
        if token != id {
            return;
        }
        let Some(splitter) = self.splitter.as_mut() else {
            return;
        };
        // A budget-forced close already ended the block, so the marker is redundant.
        if !splitter.in_reasoning() {
            return;
        }
        let mut done: Vec<StreamChunk> = Vec::new();
        splitter.push(&marker, &mut done);
        for chunk in done {
            self.emit(chunk.section, &chunk.text);
        }
    }

    /// Decodes the generated prefix and returns what has not been sent yet.
    fn next_text(&mut self) -> String {
        let full = (self.decode)(&self.generated);
        // A byte-level tokenizer can rewrite earlier text, so send the new suffix only.
        let delta = full
            .strip_prefix(self.decoded.as_str())
            .map_or_else(|| full.clone(), str::to_string);
        self.decoded = full;
        delta
    }

    /// Restores a checkpoint if the request carried one, then prefills the rest.
    fn prefill(&mut self, prompt: &[u32]) -> Turn {
        self.prefill_done = true;
        if let Some(checkpoint) = self.resume.take() {
            if self.model.restore(&checkpoint).is_err() {
                self.finished = Some(FinishReason::Cancelled);
                return Turn::Finished;
            }
            self.prefilled = checkpoint.position();
        }
        let start = self.prefilled.min(prompt.len());
        if start >= prompt.len() {
            // The checkpoint already covers the whole prompt. There are no
            // logits in a checkpoint, so the honest move is to prefill the
            // prompt again rather than guess: a cache hit is an optimisation,
            // never a different answer.
            self.model.reset();
            self.history.clear();
            self.prefilled = 0;
            return self.prefill_whole(prompt);
        }
        let tail = &prompt[start..];
        let started = Instant::now();
        let Ok((logits, taps)) = self.prefill_model(tail) else {
            self.finished = Some(FinishReason::Cancelled);
            return Turn::Finished;
        };
        self.prefill += started.elapsed();
        self.prefill_tokens += tail.len();
        self.history.extend_from_slice(tail);
        self.taps = taps;
        self.pending = Some(logits);
        // Kept so `Prune` can drop the reasoning span while keeping the prompt
        // prefix: the policy needs a checkpoint taken *before* any reasoning was
        // decoded.
        self.prompt_checkpoint = Some(self.model.checkpoint());
        Turn::Idle
    }

    /// Prefills the prompt from an empty cache.
    fn prefill_whole(&mut self, prompt: &[u32]) -> Turn {
        let started = Instant::now();
        let Ok((logits, taps)) = self.prefill_model(prompt) else {
            self.finished = Some(FinishReason::Cancelled);
            return Turn::Finished;
        };
        self.prefill += started.elapsed();
        self.prefill_tokens += prompt.len();
        self.history.extend_from_slice(prompt);
        self.taps = taps;
        self.pending = Some(logits);
        if let Some(proposer) = self.proposer.as_mut() {
            proposer.reset();
            proposer.observe(prompt);
        }
        self.observed_history = prompt.len();
        self.prompt_checkpoint = Some(self.model.checkpoint());
        Turn::Idle
    }

    fn prefill_model(
        &mut self,
        tokens: &[u32],
    ) -> std::result::Result<(Vec<f32>, TapCapture), String> {
        if self.proposer.is_some() {
            self.model.prefill_taps(tokens)
        } else {
            self.model
                .prefill(tokens)
                .map(|logits| (logits, Vec::new()))
        }
    }

    /// Refreshes the draft queue from captured taps for the next greedy positions.
    fn refresh_drafts(&mut self) {
        let Some(proposer) = self.proposer.as_mut() else {
            return;
        };
        if !self.greedy || self.taps.len() < 2 {
            return;
        }
        if self.observed_history < self.history.len() {
            proposer.observe(&self.history[self.observed_history..]);
            self.observed_history = self.history.len();
        }
        // The last tap row is the current anchor, so it is not context yet.
        let context_len = self.taps.len() - 1;
        if proposer.observe_taps(&self.taps[..context_len]).is_err() {
            return;
        }
        let state = ProposalState {
            history: &self.history,
            hidden: None,
            depth: self.spec_depth,
        };
        let drafts = proposer.propose(&state);
        self.drafted = drafts
            .into_iter()
            .flat_map(|draft| draft.tokens)
            .take(self.spec_depth)
            .collect();
    }

    /// Runs decoded text through the splitter and forwards the chunks.
    fn deliver(&mut self, text: &str, final_flush: bool) {
        if self.splitter.is_none() {
            self.emit(Section::Content, text);
            return;
        }
        let mut done: Vec<StreamChunk> = Vec::new();
        if let Some(splitter) = self.splitter.as_mut() {
            splitter.push(text, &mut done);
            if final_flush {
                splitter.finish(&mut done);
            }
            self.reasoning_tokens = splitter.reasoning_tokens();
        }
        for chunk in done {
            self.emit(chunk.section, &chunk.text);
        }
    }

    fn emit(&mut self, section: Section, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Some(events) = self.events.as_ref() {
            // A closed receiver means the client left; the slot finishes on the
            // next turn rather than blocking the scheduler.
            if events
                .send(Event::Chunk {
                    section,
                    text: text.to_string(),
                })
                .is_err()
            {
                self.finished = Some(FinishReason::Cancelled);
            }
        }
    }
}

fn argmax_token(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .filter(|(_, logit)| logit.is_finite())
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map_or(0, |(index, _)| index as u32)
}

fn run(config: &EngineConfig, commands: &Receiver<Command>, counters: &CountersCell) {
    let Ok(mut scheduler) = Scheduler::with_quantum(config.capacity, config.quantum) else {
        return;
    };
    let mut clock = Instant::now;

    // `stopping` outlives one turn: a shutdown read while the actor is idle must
    // still be honoured on the next iteration, after the slots have drained.
    let mut stopping = false;
    loop {
        while let Ok(command) = commands.try_recv() {
            stopping |= handle(command, config, counters, &mut scheduler);
        }
        if stopping && scheduler.active() == 0 {
            return;
        }

        let step = scheduler.step(&mut clock, |slot| {
            let prompt = slot.tokens().to_vec();
            let turn = match slot.data_mut() {
                Ok(state) => state.advance(&prompt),
                Err(_) => return SlotProgress::finished(),
            };
            match turn {
                Turn::Token(token) => {
                    slot.push_token(token);
                    SlotProgress::running(1)
                }
                Turn::Idle => SlotProgress::running(0),
                Turn::Finished => SlotProgress::finished(),
            }
        });

        for &id in &step.ran {
            let decoding = scheduler
                .slot(id)
                .is_ok_and(|slot| slot.data().is_ok_and(|state| state.prefill_done));
            if decoding {
                let _ = scheduler.begin_decoding(id);
            }
        }
        for &id in &step.finished {
            finalize(config, counters, &mut scheduler, id);
        }

        // Nothing was runnable this turn, so the only progress possible is a
        // new command. Waiting here instead of spinning keeps the actor off the
        // CPU while a request is idle.
        if step.ran.is_empty() && !stopping {
            if let Ok(command) = commands.recv_timeout(IDLE_WAIT) {
                stopping |= handle(command, config, counters, &mut scheduler);
            }
        }
        if stopping && scheduler.active() == 0 {
            return;
        }
    }
}

/// Executes one command. Returns true when the actor should stop.
fn handle(
    command: Command,
    config: &EngineConfig,
    counters: &CountersCell,
    scheduler: &mut Scheduler<SlotEngine>,
) -> bool {
    match command {
        Command::Generate { request, events } => {
            admit(config, counters, scheduler, request, &events);
            false
        }
        Command::Draft { prompt, reply } => {
            let _ = reply.send(draft(config, &prompt));
            false
        }
        Command::Status { reply } => {
            let _ = reply.send(Status {
                capacity: scheduler.capacity(),
                active: scheduler.active(),
                cached_prefixes: scheduler.cached_prefixes(),
                quantum_ms: scheduler.quantum().as_millis() as u64,
                path: config.path.clone(),
                reference: config.path == "reference",
                max_context: config.max_context,
            });
            false
        }
        Command::Cancel => {
            // Force every held slot to finish so shutdown drains promptly.
            for raw in 0..scheduler.capacity() {
                let id = SlotId::from_index(raw);
                if let Ok(slot) = scheduler.slot_mut(id) {
                    if let Ok(state) = slot.data_mut() {
                        if state.finished.is_none() {
                            state.finished = Some(FinishReason::Cancelled);
                        }
                    }
                }
            }
            false
        }
        Command::Shutdown => true,
    }
}

fn admit(
    config: &EngineConfig,
    counters: &CountersCell,
    scheduler: &mut Scheduler<SlotEngine>,
    request: Generate,
    events: &Sender<Event>,
) {
    // Every accepted `Generate` ends with exactly one `Done`; a refusal is a
    // `Done` with `Cancelled`, not a dropped channel, so a caller never has to
    // distinguish "refused" from "the server died".
    let refuse = |events: &Sender<Event>| {
        counters.refused.fetch_add(1, Ordering::Relaxed);
        let _ = events.send(Event::Done {
            reason: FinishReason::Cancelled,
            tokens: 0,
            reasoning_tokens: 0,
            ids: Vec::new(),
            stats: None,
        });
    };

    if request.prompt.is_empty() || request.prompt.len() >= config.max_context {
        refuse(events);
        return;
    }
    let admitted_at = Instant::now();
    let Ok(model) = build_model(config) else {
        refuse(events);
        return;
    };
    let Ok(sampler) = Sampler::new(request.sampling) else {
        refuse(events);
        return;
    };
    let resume = request.resume;
    let prefilled = resume.as_ref().map_or(0, Checkpoint::position);
    let prompt_tokens = request.prompt.len();
    let input_hash = hash_tokens(&request.prompt);
    let request_id = if request.request_id.is_empty() {
        new_request_id()
    } else {
        request.request_id
    };
    let session_id = if request.session_id.is_empty() {
        new_session_id("chat")
    } else {
        request.session_id
    };
    // Draft proposers load with the exact taps planned on the target model.
    let (proposer, spec_depth) = match config.shared.as_ref() {
        Some(SharedModel::Qwen4Spec {
            weights,
            draft,
            depth,
            ..
        }) => match oxide_engine::dflash2::Dflash2Proposer::load(draft, weights.clone()) {
            Ok(proposer) => (Some(Box::new(proposer) as Box<dyn Proposer>), *depth),
            Err(error) => {
                tracing::warn!(%error, "draft proposer failed to load; using plain decoding");
                (None, 0)
            }
        },
        _ => (None, 0),
    };
    let greedy = request.sampling.temperature == 0.0;
    let state = SlotEngine {
        model,
        sampler,
        stop: StopSequences::new(request.stop),
        events: Some(events.clone()),
        decode: Arc::clone(&config.decode),
        stop_tokens: config.stop_tokens.clone(),
        splitter: if request.reasoning {
            // A template that prefills the open marker leaves the turn inside reasoning.
            // The marker may be a special id or plain text, so check both.
            let tail = &request.prompt[request.prompt.len().saturating_sub(4)..];
            let open_id = config.reasoning_open_token;
            let prefilled = open_id.is_some_and(|id| request.prompt.last() == Some(&id))
                || (config.decode)(tail)
                    .trim_end()
                    .ends_with(config.reasoning.open.trim_start());
            let mut reasoning = config.reasoning.clone();
            if let Some(budget) = request.reasoning_budget {
                reasoning.budget = budget;
            }
            if prefilled {
                ReasoningSplitter::new_open(reasoning).ok()
            } else {
                ReasoningSplitter::new(reasoning).ok()
            }
        } else {
            None
        },
        close_marker: config
            .reasoning_close_token
            .map(|id| (id, config.reasoning.close.clone())),
        history: Vec::new(),
        generated: Vec::new(),
        decoded: String::new(),
        prefilled,
        max_tokens: request.max_tokens.max(1),
        produced: 0,
        prefill_done: false,
        finished: None,
        pending: None,
        reasoning_tokens: 0,
        resume,
        prompt_checkpoint: None,
        proposer,
        taps: Vec::new(),
        drafted: VecDeque::new(),
        spec_depth,
        greedy,
        observed_history: 0,
        post: config.post_thinking,
        admitted_at,
        prefill: Duration::ZERO,
        prefill_tokens: 0,
        first_token_at: None,
        prompt_tokens,
        input_hash,
        request_id,
        session_id,
        transport: request.transport,
        streamed: request.streamed,
    };
    let Ok(admitted) = scheduler.admit(&request.prompt, state) else {
        refuse(events);
        return;
    };
    if admitted.prefilled > 0 {
        counters.cache_hits.fetch_add(1, Ordering::Relaxed);
        // The cache hands back a checkpoint; install it so the slot skips the
        // prefix it already has. A checkpoint the caller supplied wins.
        if let Ok(slot) = scheduler.slot_mut(admitted.id) {
            if let Ok(state) = slot.data_mut() {
                if state.resume.is_none() {
                    state.resume = admitted.checkpoint;
                }
            }
        }
    }
}

/// Sends the terminal event, then frees the slot (caching its prefix if the KV
/// policy says the span should be kept).
fn finalize(
    config: &EngineConfig,
    counters: &CountersCell,
    scheduler: &mut Scheduler<SlotEngine>,
    id: SlotId,
) {
    let mut events = None;
    let mut reason = FinishReason::Eos;
    let mut tokens = 0;
    let mut reasoning_tokens = 0;
    let mut ids = Vec::new();
    let mut stats = None;
    let mut keep = None;
    if let Ok(slot) = scheduler.slot(id) {
        if let Ok(state) = slot.data() {
            events.clone_from(&state.events);
            reason = state.finished.unwrap_or(FinishReason::Eos);
            tokens = state.generated.len();
            reasoning_tokens = state.reasoning_tokens;
            ids.clone_from(&state.generated);
            let finished = Instant::now();
            let first = state.first_token_at.unwrap_or(finished);
            stats = Some(GenerationStats {
                request_id: state.request_id.clone(),
                session_id: state.session_id.clone(),
                model: config.model_name.clone(),
                path: config.path.clone(),
                prompt_tokens: state.prompt_tokens,
                completion_tokens: tokens,
                reasoning_tokens,
                prefill: state.prefill,
                decode: first.elapsed(),
                ttft: first - state.admitted_at,
                total: finished - state.admitted_at,
                finish_reason: reason.label().to_string(),
                log_file: None,
            });
            keep = match state.post {
                // The whole turn, reasoning included, stays addressable.
                PostThinking::Keep => Some(state.model.checkpoint()),
                // The prompt prefix stays; the reasoning span does not.
                PostThinking::Prune => state.prompt_checkpoint.clone(),
                // Nothing is cached; a follow-up re-prefills from scratch.
                PostThinking::DropAndReprefill => None,
            };
            if let (Some(log), Some(stats)) = (&config.run_log, stats.as_mut()) {
                let record = stats.record(&state.input_hash, &state.transport, state.streamed);
                match log.append(&record) {
                    Ok(path) => stats.log_file = Some(path),
                    Err(error) => tracing::warn!(%error, "could not append the run log"),
                }
            }
            counters
                .prompt_tokens
                .fetch_add(state.prompt_tokens as u64, Ordering::Relaxed);
            counters
                .completion_tokens
                .fetch_add(tokens as u64, Ordering::Relaxed);
            counters
                .prefill_nanos
                .fetch_add(state.prefill.as_nanos() as u64, Ordering::Relaxed);
            // Decode is measured after the first token, not from admission.
            let decode_nanos = stats
                .as_ref()
                .map_or(0, |stats| stats.decode.as_nanos() as u64);
            counters
                .decode_nanos
                .fetch_add(decode_nanos, Ordering::Relaxed);
        }
    }
    if reason == FinishReason::Cancelled {
        let _ = scheduler.release(id);
    } else {
        let _ = scheduler.finish(id, keep);
    }
    counters.tokens.fetch_add(tokens as u64, Ordering::Relaxed);
    if let Some(events) = events {
        let _ = events.send(Event::Done {
            reason,
            tokens,
            reasoning_tokens,
            ids,
            stats: stats.map(Box::new),
        });
    }
}

fn draft(config: &EngineConfig, prompt: &[u32]) -> Result<Draft> {
    if prompt.is_empty() || prompt.len() >= config.max_context {
        return Err(oxide_engine::EngineError::Config(
            "a draft prompt must be non-empty and inside the context".to_string(),
        ));
    }
    let mut model = build_model(config)?;
    let mut logits = model
        .prefill(prompt)
        .map_err(|error| EngineError::Config(error.clone()))?;
    let mut sampler = Sampler::new(SamplerConfig::default())
        .map_err(|error| EngineError::Config(error.to_string()))?;
    let token = sampler
        .sample(&mut logits, prompt)
        .map_err(|error| EngineError::Config(error.to_string()))?;
    logits.clear();
    let _ = model
        .forward(token)
        .map_err(|error| EngineError::Config(error.clone()))?;
    let checkpoint = model.checkpoint();
    Ok(Draft {
        token,
        position: checkpoint.position(),
        checkpoint,
    })
}
