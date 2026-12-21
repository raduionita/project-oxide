//! Server supervisor: model state, admission, switching, and usage snapshots.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use oxide_engine::stats::GenerationStats;
use oxide_io::{ModelEntry, OxidePaths, ResolvedModel, StoreKind};
use tokio::sync::RwLock;

use crate::engine::{Counters, Encoder, Engine, EngineHandle, Event, Generate};
use crate::http::{ChatTemplate, ServeConfig};
use crate::loader::{self, LoadRequest, LoadedModel};
use crate::log;
use crate::reasoning::{ReasoningLevel, ThinkingMode};

/// Lifecycle phase reported to clients.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Phase {
    /// No model is loaded.
    Idle,
    /// A model is being loaded.
    Loading,
    /// A model is loaded and accepting requests.
    Ready,
    /// The last load failed.
    Error,
}

impl Phase {
    /// Stable lowercase label.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Loading => "loading",
            Self::Ready => "ready",
            Self::Error => "error",
        }
    }
}

/// A refusal from the supervisor or engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerError {
    /// HTTP status.
    pub status: u16,
    /// Machine-readable error type.
    pub kind: String,
    /// Human-readable message.
    pub message: String,
}

impl ServerError {
    /// A 404 or 400 style client error.
    #[must_use]
    pub fn bad(kind: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            status: 400,
            kind: kind.into(),
            message: message.into(),
        }
    }

    /// A 404 error.
    #[must_use]
    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: 404,
            kind: "not_found".into(),
            message: message.into(),
        }
    }

    /// A 409 error.
    #[must_use]
    pub fn conflict(kind: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            status: 409,
            kind: kind.into(),
            message: message.into(),
        }
    }

    /// A 503 error.
    #[must_use]
    pub fn unavailable(kind: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            status: 503,
            kind: kind.into(),
            message: message.into(),
        }
    }
}

/// Live model metadata.
#[derive(Clone, Debug)]
pub struct ModelMeta {
    /// Name reported on the wire.
    pub model_name: String,
    /// Prompt template.
    pub template: ChatTemplate,
    /// Effective context.
    pub context: usize,
    /// Reference path in use.
    pub reference: bool,
    /// Whether reasoning effort can be selected.
    pub reasoning_supported: bool,
    /// Effective default reasoning level.
    pub reasoning_default: ReasoningLevel,
    /// Effective thinking mode.
    pub thinking_mode: ThinkingMode,
    /// Draft checkpoint pinning the model.
    pub draft: Option<PathBuf>,
    /// `LoRA` adapter pinning the model.
    pub lora: Option<PathBuf>,
    /// Checkpoint directory.
    pub dir: Option<PathBuf>,
}

/// A loaded model with its engine actor.
pub struct Active {
    /// Engine owner, dropped on switch or shutdown.
    pub engine: Option<Engine>,
    /// Selected code path label.
    pub path_id: String,
    /// Engine slot capacity.
    pub capacity: usize,
    /// Cloneable engine handle.
    pub handle: EngineHandle,
    /// Text encoder.
    pub encode: Encoder,
    /// Model metadata.
    pub meta: ModelMeta,
    /// Requests submitted to this model and not yet finished.
    in_flight: AtomicUsize,
}

impl Active {
    fn from_loaded(
        loaded: LoadedModel,
        reasoning_default: Option<ReasoningLevel>,
        thinking_mode: ThinkingMode,
    ) -> Result<Self, ServerError> {
        let engine = Engine::start(loaded.engine.clone()).map_err(|error| engine_error(&error))?;
        let handle = engine.handle();
        let path_id = loaded.engine.path.clone();
        let capacity = loaded.engine.capacity;
        Ok(Self {
            handle,
            engine: Some(engine),
            path_id,
            capacity,
            encode: loaded.encode,
            meta: ModelMeta {
                model_name: loaded.model_name,
                template: loaded.chat_template,
                context: loaded.context,
                reference: loaded.reference,
                reasoning_supported: loaded.reasoning_supported,
                reasoning_default: reasoning_default.unwrap_or(loaded.reasoning_default),
                thinking_mode,
                draft: loaded.draft,
                lora: loaded.lora,
                dir: Some(loaded.dir),
            },
            in_flight: AtomicUsize::new(0),
        })
    }

    fn from_config(config: &ServeConfig) -> Result<Self, ServerError> {
        let engine = Engine::start(config.engine.clone()).map_err(|error| engine_error(&error))?;
        let handle = engine.handle();
        Ok(Self {
            handle,
            engine: Some(engine),
            path_id: config.engine.path.clone(),
            capacity: config.engine.capacity,
            encode: Arc::clone(&config.encode),
            meta: ModelMeta {
                model_name: config.model_name.clone(),
                template: config.chat_template,
                context: config.engine.max_context,
                reference: config.engine.path == "reference",
                reasoning_supported: config.chat_template == ChatTemplate::Qwen
                    || config.engine.reasoning_open_token.is_some()
                    || config.engine.reasoning_close_token.is_some(),
                reasoning_default: config.reasoning_default.unwrap_or(
                    if config.chat_template == ChatTemplate::Qwen {
                        ReasoningLevel::XHigh
                    } else {
                        ReasoningLevel::Off
                    },
                ),
                thinking_mode: config.thinking,
                draft: None,
                lora: None,
                dir: config.engine.checkpoint.clone(),
            },
            in_flight: AtomicUsize::new(0),
        })
    }

    /// Whether the checkpoint supports reasoning.
    #[must_use]
    pub fn reasoning_supported(&self) -> bool {
        self.meta.reasoning_supported
    }

    /// Whether the engine actor is still warming its model.
    #[must_use]
    pub(crate) fn warming(&self) -> bool {
        self.engine.as_ref().is_some_and(Engine::warming)
    }

    /// Prefetches immutable prompt tables while the actor is warming.
    pub(crate) fn prefetch_ple(&self, tokens: Vec<u32>) {
        if let Some(engine) = self.engine.as_ref() {
            engine.prefetch_ple(tokens);
        }
    }
}

fn engine_error(error: &oxide_engine::EngineError) -> ServerError {
    ServerError::unavailable("engine_error", error.to_string())
}

struct State {
    phase: Phase,
    active: Option<Arc<Active>>,
    error: Option<String>,
    loading: Option<String>,
    pinned: bool,
}

/// Snapshot of one completed generation.
#[derive(Debug, Clone)]
struct LastUsage {
    model: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    prefill_ms: f64,
    ttft_ms: f64,
    decode_ms: f64,
    total_ms: f64,
    pp_tps: f64,
    tg_tps: f64,
    finish_reason: String,
}

struct UsageCell {
    requests: AtomicU64,
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    prefill_nanos: AtomicU64,
    ttft_nanos: AtomicU64,
    decode_nanos: AtomicU64,
    total_nanos: AtomicU64,
    last: std::sync::Mutex<Option<LastUsage>>,
}

impl UsageCell {
    fn new() -> Self {
        Self {
            requests: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            completion_tokens: AtomicU64::new(0),
            prefill_nanos: AtomicU64::new(0),
            ttft_nanos: AtomicU64::new(0),
            decode_nanos: AtomicU64::new(0),
            total_nanos: AtomicU64::new(0),
            last: std::sync::Mutex::new(None),
        }
    }

    fn record(&self, stats: &GenerationStats) {
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.prompt_tokens
            .fetch_add(stats.prompt_tokens as u64, Ordering::Relaxed);
        self.completion_tokens
            .fetch_add(stats.completion_tokens as u64, Ordering::Relaxed);
        self.prefill_nanos
            .fetch_add(stats.prefill.as_nanos() as u64, Ordering::Relaxed);
        self.ttft_nanos
            .fetch_add(stats.ttft.as_nanos() as u64, Ordering::Relaxed);
        self.decode_nanos
            .fetch_add(stats.decode.as_nanos() as u64, Ordering::Relaxed);
        self.total_nanos
            .fetch_add(stats.total.as_nanos() as u64, Ordering::Relaxed);
        if let Ok(mut last) = self.last.lock() {
            *last = Some(LastUsage {
                model: stats.model.clone(),
                prompt_tokens: stats.prompt_tokens,
                completion_tokens: stats.completion_tokens,
                prefill_ms: stats.prefill.as_secs_f64() * 1e3,
                ttft_ms: stats.ttft_ms(),
                decode_ms: stats.decode.as_secs_f64() * 1e3,
                total_ms: stats.total.as_secs_f64() * 1e3,
                pp_tps: stats.pp_tps(),
                tg_tps: stats.tg_tps(),
                finish_reason: stats.finish_reason.clone(),
            });
        }
    }
}

/// Defaults applied when loading another model.
#[derive(Clone)]
pub struct LoadDefaults {
    /// Concurrent slots.
    pub capacity: usize,
    /// Requested context cap.
    pub max_context: usize,
    /// Sampling seed.
    pub seed: u64,
    /// Allow the generic reference path.
    pub allow_reference_fallback: bool,
    /// Optional run log.
    pub run_log: Option<Arc<oxide_engine::stats::RunLog>>,
    /// Server reasoning override, absent for the model default.
    pub reasoning_default: Option<ReasoningLevel>,
    /// Server thinking mode.
    pub thinking: ThinkingMode,
}

struct Inner {
    state: RwLock<State>,
    paths: Option<OxidePaths>,
    defaults: LoadDefaults,
    closing: AtomicBool,
    bind: std::net::SocketAddr,
    started: Instant,
    usage: UsageCell,
    api_key: std::sync::Mutex<Option<String>>,
}

/// Shared server supervisor.
#[derive(Clone)]
pub struct Server {
    inner: Arc<Inner>,
}

impl Server {
    /// Builds a server from an already constructed configuration.
    ///
    /// # Errors
    /// Returns [`ServerError`] when the engine cannot start.
    pub fn from_config(config: &ServeConfig) -> Result<Self, ServerError> {
        let active = Arc::new(Active::from_config(config)?);
        let pinned = active.meta.draft.is_some() || active.meta.lora.is_some();
        let paths = OxidePaths::discover().ok();
        Ok(Self {
            inner: Arc::new(Inner {
                state: RwLock::new(State {
                    phase: Phase::Ready,
                    active: Some(active),
                    error: None,
                    loading: None,
                    pinned,
                }),
                paths,
                defaults: LoadDefaults {
                    capacity: config.engine.capacity,
                    max_context: config.engine.max_context,
                    seed: config.engine.seed,
                    allow_reference_fallback: config.allow_reference_fallback,
                    run_log: config.engine.run_log.clone(),
                    reasoning_default: config.reasoning_default,
                    thinking: config.thinking,
                },
                closing: AtomicBool::new(false),
                bind: config.bind,
                started: Instant::now(),
                usage: UsageCell::new(),
                api_key: std::sync::Mutex::new(
                    config.api_key.clone().filter(|key| !key.trim().is_empty()),
                ),
            }),
        })
    }

    /// Builds a server around an externally owned engine handle (tests and embedding).
    #[must_use]
    pub fn from_handle(
        handle: EngineHandle,
        encode: Encoder,
        model_name: String,
        reference: bool,
        template: ChatTemplate,
        context: usize,
    ) -> Self {
        let active = Arc::new(Active {
            engine: None,
            path_id: if reference {
                "reference".into()
            } else {
                "external".into()
            },
            capacity: 4,
            handle,
            encode,
            meta: ModelMeta {
                model_name,
                template,
                context,
                reference,
                reasoning_supported: template == ChatTemplate::Qwen,
                reasoning_default: if template == ChatTemplate::Qwen {
                    ReasoningLevel::XHigh
                } else {
                    ReasoningLevel::Off
                },
                thinking_mode: ThinkingMode::Auto,
                draft: None,
                lora: None,
                dir: None,
            },
            in_flight: AtomicUsize::new(0),
        });
        Self {
            inner: Arc::new(Inner {
                state: RwLock::new(State {
                    phase: Phase::Ready,
                    active: Some(active),
                    error: None,
                    loading: None,
                    pinned: false,
                }),
                paths: OxidePaths::discover().ok(),
                defaults: LoadDefaults {
                    capacity: 4,
                    max_context: context,
                    seed: 42,
                    allow_reference_fallback: true,
                    run_log: None,
                    reasoning_default: None,
                    thinking: ThinkingMode::Auto,
                },
                closing: AtomicBool::new(false),
                bind: "127.0.0.1:0".parse().expect("valid loopback bind"),
                started: Instant::now(),
                usage: UsageCell::new(),
                api_key: std::sync::Mutex::new(None),
            }),
        }
    }

    /// Builds a server from a loaded model.
    ///
    /// # Errors
    /// Returns [`ServerError`] when the engine cannot start.
    pub fn from_loaded(
        loaded: LoadedModel,
        bind: std::net::SocketAddr,
        paths: Option<OxidePaths>,
        defaults: LoadDefaults,
    ) -> Result<Self, ServerError> {
        let active = Arc::new(Active::from_loaded(
            loaded,
            defaults.reasoning_default,
            defaults.thinking,
        )?);
        let pinned = active.meta.draft.is_some() || active.meta.lora.is_some();
        Ok(Self {
            inner: Arc::new(Inner {
                state: RwLock::new(State {
                    phase: Phase::Ready,
                    active: Some(active),
                    error: None,
                    loading: None,
                    pinned,
                }),
                paths,
                defaults,
                closing: AtomicBool::new(false),
                bind,
                started: Instant::now(),
                usage: UsageCell::new(),
                api_key: std::sync::Mutex::new(None),
            }),
        })
    }

    /// Marks the server as closing so new requests are refused.
    pub fn begin_shutdown(&self) {
        self.inner.closing.store(true, Ordering::SeqCst);
    }

    /// Sets or clears the API key after construction.
    pub fn set_api_key(&self, key: Option<String>) {
        if let Ok(mut slot) = self.inner.api_key.lock() {
            *slot = key.filter(|key| !key.trim().is_empty());
        }
    }

    /// Current API key, if authentication is enabled.
    #[must_use]
    pub fn api_key(&self) -> Option<String> {
        self.inner.api_key.lock().ok().and_then(|slot| slot.clone())
    }

    /// Whether the server started shutting down.
    #[must_use]
    pub fn is_closing(&self) -> bool {
        self.inner.closing.load(Ordering::SeqCst)
    }

    /// Milliseconds since server construction.
    #[must_use]
    pub fn uptime_ms(&self) -> u64 {
        self.inner.started.elapsed().as_millis() as u64
    }

    /// Current lifecycle phase.
    pub async fn phase(&self) -> Phase {
        self.inner.state.read().await.phase.clone()
    }

    /// Whether the server is pinned by adapters.
    pub async fn pinned(&self) -> bool {
        self.inner.state.read().await.pinned
    }

    /// Returns the active model when ready.
    ///
    /// # Errors
    /// Returns a 503 while loading or after a failed load.
    pub async fn active(&self) -> Result<Arc<Active>, ServerError> {
        if self.inner.closing.load(Ordering::SeqCst) {
            return Err(ServerError::unavailable(
                "shutting_down",
                "the server is shutting down",
            ));
        }
        let state = self.inner.state.read().await;
        match (&state.active, &state.phase) {
            (Some(active), Phase::Ready) => Ok(Arc::clone(active)),
            (_, Phase::Loading) => Err(ServerError::unavailable(
                "model_loading",
                "a model is loading",
            )),
            (_, Phase::Error) => Err(ServerError::unavailable(
                "model_error",
                state
                    .error
                    .clone()
                    .unwrap_or_else(|| "the last model load failed".into()),
            )),
            _ => Err(ServerError::unavailable("model_idle", "no model is loaded")),
        }
    }

    /// Verifies that an optional request model matches the active model.
    ///
    /// # Errors
    /// Returns 404 when another model was requested.
    pub async fn active_for(&self, model: Option<&str>) -> Result<Arc<Active>, ServerError> {
        let active = self.active().await?;
        if let Some(requested) = model.map(str::trim).filter(|name| !name.is_empty()) {
            if requested != active.meta.model_name && requested != "oxide" {
                return Err(ServerError::not_found(format!(
                    "model `{requested}` is not loaded; active model is `{}`",
                    active.meta.model_name
                )));
            }
        }
        Ok(active)
    }

    /// Submits a generation against the active model and returns a lease.
    ///
    /// # Errors
    /// Refuses when the model changed concurrently or admission is closed.
    pub async fn submit(
        &self,
        active: &Arc<Active>,
        request: Generate,
    ) -> Result<(flume::Receiver<Event>, RequestLease), ServerError> {
        if self.inner.closing.load(Ordering::SeqCst) {
            return Err(ServerError::unavailable(
                "shutting_down",
                "the server is shutting down",
            ));
        }
        let state = self.inner.state.read().await;
        let current = state
            .active
            .as_ref()
            .filter(|current| Arc::ptr_eq(current, active))
            .ok_or_else(|| ServerError::conflict("model_changed", "the model changed"))?;
        let events = current
            .handle
            .generate(request)
            .map_err(|error| engine_error(&error))?;
        current.in_flight.fetch_add(1, Ordering::SeqCst);
        drop(state);
        Ok((
            events,
            RequestLease {
                active: Arc::clone(active),
                inner: Arc::clone(&self.inner),
            },
        ))
    }

    /// Records completed generation usage.
    pub fn record_usage(&self, stats: Option<&GenerationStats>) {
        if let Some(stats) = stats {
            self.inner.usage.record(stats);
        }
    }

    /// Current engine counters.
    pub async fn counters(&self) -> Counters {
        let state = self.inner.state.read().await;
        state
            .active
            .as_ref()
            .map_or_else(Counters::default, |active| active.handle.counters())
    }

    /// Writes the runtime discovery file.
    ///
    /// # Errors
    /// Returns an IO error when the file cannot be created.
    pub async fn write_runtime_file(&self, port: u16) -> std::io::Result<Option<PathBuf>> {
        let Some(paths) = &self.inner.paths else {
            return Ok(None);
        };
        paths.ensure().map_err(std::io::Error::other)?;
        let state = self.inner.state.read().await;
        let model = state
            .active
            .as_ref()
            .map(|active| active.meta.model_name.clone());
        let value = serde_json::json!({
            "pid": std::process::id(),
            "port": port,
            "bind": self.inner.bind.to_string(),
            "model": model,
            "started_at": std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |duration| duration.as_secs()),
            "protocol": 1,
        });
        let path = paths.run.join(format!("server-{port}.json"));
        let tmp = paths.run.join(format!("server-{port}.json.tmp"));
        std::fs::write(&tmp, value.to_string())?;
        std::fs::rename(&tmp, &path)?;
        Ok(Some(path))
    }

    /// Removes the runtime discovery file.
    pub fn remove_runtime_file(&self, port: u16) {
        if let Some(paths) = &self.inner.paths {
            let _ = std::fs::remove_file(paths.run.join(format!("server-{port}.json")));
        }
    }

    /// Loads another model, refusing while requests are active or adapters pin the server.
    ///
    /// # Errors
    /// Returns conflict for busy or pinned servers and load failures for bad models.
    pub async fn switch(
        &self,
        query: &str,
        draft: Option<&str>,
        lora: Option<&str>,
    ) -> Result<ResolvedModel, ServerError> {
        if self.inner.closing.load(Ordering::SeqCst) {
            return Err(ServerError::unavailable(
                "shutting_down",
                "the server is shutting down",
            ));
        }
        let paths = self.inner.paths.as_ref().ok_or_else(|| {
            ServerError::unavailable("no_paths", "the Oxide home could not be resolved")
        })?;
        let resolved = paths.resolve_model(query).map_err(|error| {
            let message = error.to_string();
            if message.contains("ambiguous") {
                ServerError::bad("ambiguous_model", message)
            } else {
                ServerError::not_found(message)
            }
        })?;
        let draft_path = resolve_adapter(paths, draft)?;
        let lora_path = resolve_adapter(paths, lora)?;
        let mut state = self.inner.state.write().await;
        if let Some(active) = &state.active {
            if state.pinned {
                let same = active
                    .meta
                    .dir
                    .as_ref()
                    .is_some_and(|dir| same_path(dir, &resolved.path));
                if !same {
                    return Err(ServerError::conflict(
                        "model_pinned",
                        "this server was started with --draft or --lora and cannot switch models",
                    ));
                }
                if draft_path.is_none() && lora_path.is_none() {
                    return Ok(resolved);
                }
                return Err(ServerError::conflict(
                    "model_pinned",
                    "live adapter overrides need a restart",
                ));
            }
            if active.in_flight.load(Ordering::SeqCst) > 0 {
                return Err(ServerError::conflict(
                    "model_busy",
                    "active requests must finish before the model can switch",
                ));
            }
        }
        if state.phase == Phase::Loading {
            return Err(ServerError::conflict(
                "model_loading",
                "a model is already loading",
            ));
        }
        let old = state.active.take();
        state.phase = Phase::Loading;
        state.loading = Some(resolved.name.clone());
        state.error = None;
        let defaults = self.inner.defaults.clone();
        log::line(format!(
            "loading model {} with context {}",
            resolved.name, defaults.max_context
        ));
        let request = LoadRequest {
            path: resolved.path.clone(),
            capacity: defaults.capacity,
            max_context: defaults.max_context,
            seed: defaults.seed,
            allow_reference_fallback: defaults.allow_reference_fallback,
            draft: draft_path,
            lora: lora_path,
            run_log: defaults.run_log,
        };
        drop(state);
        // Release the old weights before allocating the replacement.
        drop(old);
        let loaded = tokio::task::spawn_blocking(move || {
            loader::load_model(&request).and_then(|loaded| {
                Active::from_loaded(loaded, defaults.reasoning_default, defaults.thinking)
                    .map_err(|error| loader::LoadError::Engine(error.message))
            })
        })
        .await;
        let mut state = self.inner.state.write().await;
        state.loading = None;
        match loaded {
            Ok(Ok(active)) => {
                state.pinned = active.meta.draft.is_some() || active.meta.lora.is_some();
                state.active = Some(Arc::new(active));
                state.phase = Phase::Ready;
                log::line(format!("model {} ready", resolved.name));
                Ok(resolved)
            }
            Ok(Err(error)) => {
                let message = error.to_string();
                log::line(format!("model load failed: {message}"));
                state.phase = Phase::Error;
                state.error = Some(message.clone());
                Err(ServerError::unavailable("model_load_failed", message))
            }
            Err(error) => {
                let message = format!("model load task failed: {error}");
                log::line(format!("model load failed: {message}"));
                state.phase = Phase::Error;
                state.error = Some(message.clone());
                Err(ServerError::unavailable("model_load_failed", message))
            }
        }
    }

    /// Metadata and status JSON.
    pub async fn meta(&self) -> serde_json::Value {
        let state = self.inner.state.read().await;
        let active = state
            .active
            .as_ref()
            .filter(|_| state.phase == Phase::Ready);
        let model = active.map(|active| {
            serde_json::json!({
                "id": active.meta.model_name,
                "path": active.meta.dir.as_ref().map_or_else(
                    || if active.meta.reference { "reference".to_string() } else { String::new() },
                    |path| path.display().to_string(),
                ),
                "template": active.meta.template.label(),
                "context": active.meta.context,
                "reference": active.meta.reference,
                "reasoning": active.meta.reasoning_supported,
                "reasoning_supported": active.meta.reasoning_supported,
                "reasoning_default": active.meta.reasoning_default.label(),
                "thinking": active.meta.thinking_mode.label(),
                "draft": active.meta.draft.as_ref().map(|path| path.display().to_string()),
                "lora": active.meta.lora.as_ref().map(|path| path.display().to_string()),
                "pinned": state.pinned,
                "status": "ready",
                "path_id": active.path_id,
                "capacity": active.capacity,
                "max_context": active.meta.context,
            })
        });
        let loaded = active.map(|active| {
            serde_json::json!({
                "path_id": active.path_id,
                "capacity": active.capacity,
                "slots": active.in_flight.load(Ordering::Relaxed),
                "reference": active.meta.reference,
            })
        });
        serde_json::json!({
            "protocol": 1,
            "version": env!("CARGO_PKG_VERSION"),
            "status": state.phase.label(),
            "phase": state.phase.label(),
            "model": model,
            "models": model,
            "active_model": model,
            "engine": loaded,
            "loading": state.loading,
            "error": state.error,
            "pinned": state.pinned,
            "port": self.inner.bind.port(),
            "bind": self.inner.bind.to_string(),
            "uptime_ms": self.inner.started.elapsed().as_millis() as u64,
            "capabilities": {
                "stateless_completion": true,
                "streaming": true,
                "switching": !state.pinned,
                "reasoning_levels": ReasoningLevel::ALL.iter().map(|level| level.label()).collect::<Vec<_>>(),
                "reasoning_default": active.map(|active| active.meta.reasoning_default.label()),
                "thinking": active.map(|active| active.meta.thinking_mode.label()),
                "auth": self.api_key().is_some(),
                "openai": true,
                "anthropic": true,
                "ollama": true,
            },
            "endpoints": {
                "health": "/health",
                "ready": "/ready",
                "complete": "/oxide/v1/complete",
                "meta": "/oxide/v1/meta",
                "models": "/oxide/v1/models",
                "load": "/oxide/v1/models/load",
                "usage": "/oxide/v1/usage",
                "status": "/status",
            }
        })
    }

    /// Local model catalog and active flags.
    pub async fn models(&self) -> serde_json::Value {
        let entries = self
            .inner
            .paths
            .as_ref()
            .map(OxidePaths::discover_models)
            .unwrap_or_default();
        let state = self.inner.state.read().await;
        let active_dir = state
            .active
            .as_ref()
            .and_then(|active| active.meta.dir.clone());
        let active_name = state
            .active
            .as_ref()
            .map(|active| active.meta.model_name.clone());
        let mut models: Vec<serde_json::Value> = entries
            .iter()
            .map(|entry| {
                let active = active_dir
                    .as_ref()
                    .is_some_and(|dir| same_path(dir, &entry.path));
                model_entry_json(
                    entry,
                    active,
                    active.then_some(active_name.as_deref()).flatten(),
                )
            })
            .collect();
        if models.is_empty() {
            if let Some(active) = state
                .active
                .as_ref()
                .filter(|_| state.phase == Phase::Ready)
            {
                models.push(serde_json::json!({
                    "id": active.meta.model_name,
                    "name": active.meta.model_name,
                    "repo_id": null,
                    "revision": null,
                    "kind": if active.meta.reference { "reference" } else { "checkpoint" },
                    "size": 0,
                    "active": true,
                    "available": true,
                    "pinned": state.pinned,
                }));
            }
        }
        serde_json::json!({
            "models": models,
            "active": active_name,
            "status": state.phase.label(),
            "pinned": state.pinned,
            "loading": state.loading,
        })
    }

    /// Usage JSON with timings and live memory samples.
    pub async fn usage(&self) -> serde_json::Value {
        let counters = self.counters().await;
        let state = self.inner.state.read().await;
        let active = state
            .active
            .as_ref()
            .filter(|_| state.phase == Phase::Ready);
        let busy = active.map_or(0, |active| active.in_flight.load(Ordering::SeqCst));
        let model = state
            .active
            .as_ref()
            .map(|active| active.meta.model_name.clone());
        drop(state);
        let last = self
            .inner
            .usage
            .last
            .lock()
            .ok()
            .and_then(|last| last.clone())
            .map(|last| {
                serde_json::json!({
                    "model": last.model,
                    "prompt_tokens": last.prompt_tokens,
                    "completion_tokens": last.completion_tokens,
                    "prefill_ms": last.prefill_ms,
                    "ttft_ms": last.ttft_ms,
                    "decode_ms": last.decode_ms,
                    "total_ms": last.total_ms,
                    "pp_tps": last.pp_tps,
                    "tg_tps": last.tg_tps,
                    "finish_reason": last.finish_reason,
                })
            });
        let totals = serde_json::json!({
            "requests": self.inner.usage.requests.load(Ordering::Relaxed),
            "prompt_tokens": self.inner.usage.prompt_tokens.load(Ordering::Relaxed),
            "completion_tokens": self.inner.usage.completion_tokens.load(Ordering::Relaxed),
            "prefill_ms": self.inner.usage.prefill_nanos.load(Ordering::Relaxed) as f64 / 1e6,
            "ttft_ms": self.inner.usage.ttft_nanos.load(Ordering::Relaxed) as f64 / 1e6,
            "decode_ms": self.inner.usage.decode_nanos.load(Ordering::Relaxed) as f64 / 1e6,
            "total_ms": self.inner.usage.total_nanos.load(Ordering::Relaxed) as f64 / 1e6,
        });
        let ram = oxide_metal::resident_memory();
        let metal =
            oxide_metal::Device::system_default().map_or(0, |device| device.allocated_memory());
        serde_json::json!({
            "model": model,
            "busy": busy,
            "last": last,
            "totals": totals,
            "usage": last,
            "memory": {
                "ram_bytes": ram,
                "metal_bytes": metal,
                "sampled_at_ms": std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |duration| duration.as_millis() as u64),
            },
            "live": {
                "active_requests": busy,
                "ram_bytes": ram,
                "metal_bytes": metal,
            },
            "counters": {
                "requests": counters.requests,
                "refused": counters.refused,
                "tokens": counters.tokens,
                "cache_hits": counters.cache_hits,
                "prompt_tokens": counters.prompt_tokens,
                "completion_tokens": counters.completion_tokens,
                "prefill_nanos": counters.prefill_nanos,
                "decode_nanos": counters.decode_nanos,
            }
        })
    }

    /// Cancels every active request without stopping the actor.
    pub async fn cancel_active(&self) {
        let active = self.inner.state.read().await.active.clone();
        if let Some(active) = active {
            active.handle.cancel();
        }
    }

    /// Emits a shutdown event and stops scheduling new work.
    pub async fn shutdown_engine(&self) {
        self.inner.closing.store(true, Ordering::SeqCst);
        log::line("shutting down");
        // Give active streams a brief chance to finish before cancelling.
        for _ in 0..20 {
            let busy = {
                let state = self.inner.state.read().await;
                state
                    .active
                    .as_ref()
                    .map_or(0, |active| active.in_flight.load(Ordering::SeqCst))
            };
            if busy == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        let active = {
            let mut state = self.inner.state.write().await;
            let active = state.active.take();
            state.phase = Phase::Idle;
            active
        };
        if let Some(active) = active {
            active.handle.cancel();
            // Dropping the owner joins the actor thread after cancellation.
            let _ = tokio::task::spawn_blocking(move || drop(active)).await;
        }
    }
}

/// Keeps a model busy while a request or stream is alive.
pub struct RequestLease {
    active: Arc<Active>,
    inner: Arc<Inner>,
}

impl RequestLease {
    /// Active model metadata for this request.
    #[must_use]
    pub fn active(&self) -> &Arc<Active> {
        &self.active
    }

    /// Records the final usage.
    pub fn record(&self, stats: Option<&GenerationStats>) {
        self.inner.usage.record_opt(stats);
    }
}

impl Drop for RequestLease {
    fn drop(&mut self) {
        self.active.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

impl UsageCell {
    fn record_opt(&self, stats: Option<&GenerationStats>) {
        if let Some(stats) = stats {
            self.record(stats);
        }
    }
}

fn resolve_adapter(
    paths: &OxidePaths,
    query: Option<&str>,
) -> Result<Option<PathBuf>, ServerError> {
    let Some(query) = query.map(str::trim).filter(|query| !query.is_empty()) else {
        return Ok(None);
    };
    paths
        .resolve_artifact(query)
        .map(|resolved| Some(resolved.path))
        .map_err(|error| {
            let message = error.to_string();
            if message.contains("ambiguous") {
                ServerError::bad("ambiguous_model", message)
            } else {
                ServerError::not_found(message)
            }
        })
}

fn model_entry_json(
    entry: &ModelEntry,
    active: bool,
    active_name: Option<&str>,
) -> serde_json::Value {
    serde_json::json!({
        "id": entry.name,
        "name": entry.name,
        "repo_id": entry.repo_id,
        "revision": entry.revision,
        "kind": match entry.kind {
            StoreKind::Oxide => "oxide",
            StoreKind::HuggingFace => "huggingface",
        },
        "size": entry.size,
        "active": active,
        "available": true,
        "active_model_name": active_name,
    })
}

fn same_path(left: &Path, right: &Path) -> bool {
    match (left.canonicalize(), right.canonicalize()) {
        (Ok(left), Ok(right)) => left == right,
        _ => left == right,
    }
}

/// Unused placeholder for future catalog filtering.
pub fn entry_path(entry: &ResolvedModel) -> &Path {
    &entry.path
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_cached_adapter_queries_and_rejects_missing() {
        let root =
            std::env::temp_dir().join(format!("oxide-server-adapter-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let repo = root.join("hf/models--org--adapter");
        let snapshot = repo.join("snapshots/abc12345");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(snapshot.join("adapter_config.json"), "{}").unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), "abc12345").unwrap();
        let paths = OxidePaths {
            home: root.clone(),
            models: root.join("models"),
            cache: root.join("cache"),
            logs: root.join("logs"),
            chats: root.join("chats"),
            run: root.join("run"),
            settings: root.join("settings.json"),
            hf_cache: root.join("hf"),
        };
        let resolved = resolve_adapter(&paths, Some("org/adapter"))
            .unwrap()
            .unwrap();
        assert_eq!(resolved, snapshot);
        assert!(resolve_adapter(&paths, Some("org/missing")).is_err());
        assert!(resolve_adapter(&paths, Some("  ")).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&root);
    }
}
