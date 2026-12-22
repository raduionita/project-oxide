//! HTTP transport.
//!
//! Every route validates its body, turns it into one [`Generate`], and either
//! collects the engine's events into a single response or forwards them as SSE.
//! No handler touches model state directly; that is what keeps concurrent
//! requests isolated.

use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use axum::extract::{Request, State};
use axum::http::header::{AUTHORIZATION, WWW_AUTHENTICATE};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;
use tokio_stream::wrappers::ReceiverStream;

use crate::engine::{EngineConfig, EngineHandle, Event, FinishReason, Generate};
use crate::log;
use crate::reasoning::resolve_thinking;
pub use crate::reasoning::{ReasoningLevel, ThinkingMode};
use crate::server::{RequestLease, Server, ServerError};
use crate::wire::{
    self, ChatRequest, Dialect, DraftRequest, DraftResponse, StreamState, WireError,
};
use oxide_engine::reasoning::Section;

/// JSON map of checkpoint id to checkpoint, shared by the handlers.
type Drafts = Arc<Mutex<HashMap<String, oxide_models::Checkpoint>>>;

pub use crate::engine::Encoder;

/// How a chat request becomes the model's prompt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChatTemplate {
    /// Role-prefixed plain text, for the synthetic reference model.
    #[default]
    Plain,
    /// `ChatML` markers, used by Qwen and Qwen4 checkpoints.
    Qwen,
    /// Llama 3 header markers.
    Llama3,
}

impl ChatTemplate {
    /// Picks the template a checkpoint ships, if it ships one.
    #[must_use]
    pub fn detect(dir: &std::path::Path) -> Option<(Self, &'static str)> {
        let jinja = dir.join("chat_template.jinja");
        if let Ok(source) = std::fs::read_to_string(&jinja) {
            if let Some(template) = Self::from_source(&source) {
                return Some((template, "chat_template.jinja"));
            }
        }
        let config = dir.join("tokenizer_config.json");
        let text = std::fs::read_to_string(&config).ok()?;
        let value: serde_json::Value = serde_json::from_str(&text).ok()?;
        let source = value.get("chat_template")?.as_str()?;
        Self::from_source(source).map(|template| (template, "tokenizer_config.json"))
    }

    /// Classifies a Jinja source by the markers it emits.
    #[must_use]
    pub fn from_source(source: &str) -> Option<Self> {
        if source.contains("<|start_header_id|>") {
            Some(Self::Llama3)
        } else if source.contains("<|im_start|>") {
            Some(Self::Qwen)
        } else {
            None
        }
    }

    /// Stable label for startup output.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Qwen => "chatml",
            Self::Llama3 => "llama3",
        }
    }
}

/// Server settings.
pub struct ServeConfig {
    /// Engine settings.
    pub engine: EngineConfig,
    /// Text to tokens. Installed by the CLI alongside the model's tokenizer.
    pub encode: Encoder,
    /// Model name reported in responses.
    pub model_name: String,
    /// Template that turns messages into the checkpoint's prompt.
    pub chat_template: ChatTemplate,
    /// Address to bind.
    pub bind: SocketAddr,
    /// Whether the reference path may be served at all. Served only when the
    /// operator asked for it, and always reported by `/status`.
    pub allow_reference_fallback: bool,
    /// Diagnostics-only override. **Refused in serve mode** (PLAN §2.5).
    pub force_path: Option<String>,
    /// Server default reasoning override, absent to use the model default.
    pub reasoning_default: Option<ReasoningLevel>,
    /// Server default thinking mode.
    pub thinking: ThinkingMode,
    /// Optional API key; empty disables authentication.
    pub api_key: Option<String>,
}

impl std::fmt::Debug for ServeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServeConfig")
            .field("model_name", &self.model_name)
            .field("chat_template", &self.chat_template)
            .field("bind", &self.bind)
            .field("allow_reference_fallback", &self.allow_reference_fallback)
            .field("force_path", &self.force_path)
            .finish_non_exhaustive()
    }
}

impl ServeConfig {
    /// Checks the refusal policy before anything is bound.
    ///
    /// # Errors
    /// Returns [`WireError`] when `force_path` is set: forcing a code path is a
    /// diagnostic tool and must never be reachable from a listening server.
    pub fn validate(&self) -> Result<(), WireError> {
        if let Some(path) = self.force_path.as_deref() {
            return Err(WireError::bad_request(format!(
                "--force-path {path} is diagnostics-only and is not available in serve mode"
            )));
        }
        if self.engine.path == "reference" && !self.allow_reference_fallback {
            return Err(WireError::bad_request(
                "the reference path requires --allow-reference-fallback",
            ));
        }
        Ok(())
    }
}

fn request_mode(request: &ChatRequest, default: ThinkingMode) -> Result<ThinkingMode, WireError> {
    match request.thinking.as_deref() {
        Some(text) => ThinkingMode::parse(text)
            .ok_or_else(|| WireError::bad_request(format!("unknown thinking mode `{text}`"))),
        None => Ok(default),
    }
}

fn explicit_reasoning_level(request: &ChatRequest) -> Result<Option<ReasoningLevel>, WireError> {
    if let Some(text) = request.reasoning_effort.as_deref() {
        return ReasoningLevel::parse(text)
            .map(Some)
            .ok_or_else(|| WireError::bad_request(format!("unknown reasoning effort `{text}`")));
    }
    if let Some(reasoning) = request.reasoning.as_ref() {
        let text = reasoning
            .as_str()
            .or_else(|| reasoning.get("effort").and_then(serde_json::Value::as_str));
        if let Some(text) = text {
            return ReasoningLevel::parse(text).map(Some).ok_or_else(|| {
                WireError::bad_request(format!("unknown reasoning effort `{text}`"))
            });
        }
        if let Some(enabled) = reasoning
            .get("enabled")
            .and_then(serde_json::Value::as_bool)
        {
            return Ok((!enabled).then_some(ReasoningLevel::Off));
        }
    }
    Ok(None)
}

fn resolve_request_reasoning(
    request: &ChatRequest,
    reasoning_supported: bool,
    default: ReasoningLevel,
    thinking_mode: ThinkingMode,
) -> Result<(ReasoningLevel, bool), WireError> {
    let explicit = explicit_reasoning_level(request)?;
    if !reasoning_supported {
        if explicit.is_some_and(|level| level != ReasoningLevel::Off)
            || request.think == Some(true)
            || request
                .thinking
                .as_deref()
                .and_then(ThinkingMode::parse)
                .is_some_and(|mode| mode == ThinkingMode::On)
        {
            return Err(WireError::bad_request(
                "this model does not support reasoning effort selection",
            ));
        }
        return Ok((ReasoningLevel::Off, false));
    }
    let mode = request_mode(request, thinking_mode)?;
    resolve_thinking(explicit, default, mode, request.think).map_err(WireError::bad_request)
}

/// Shared handler state.
#[derive(Clone)]
pub struct AppState {
    server: Server,
    drafts: Drafts,
}

impl AppState {
    /// Builds state over an engine handle.
    #[must_use]
    pub fn new(
        engine: EngineHandle,
        encode: Encoder,
        model_name: impl Into<String>,
        reference: bool,
        chat_template: ChatTemplate,
    ) -> Self {
        let server = Server::from_handle(
            engine,
            encode,
            model_name.into(),
            reference,
            chat_template,
            8192,
        );
        Self {
            server,
            drafts: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Builds state around a supervised server.
    #[must_use]
    pub fn from_server(server: Server) -> Self {
        Self {
            server,
            drafts: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// The server supervisor.
    #[must_use]
    pub fn server(&self) -> &Server {
        &self.server
    }

    /// The checkpoint store, for tests that want to inspect it.
    #[must_use]
    pub fn drafts(&self) -> Drafts {
        Arc::clone(&self.drafts)
    }
}

/// Builds the full router.
pub fn router(state: AppState) -> Router {
    let public = Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready));
    let protected = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages))
        .route("/api/chat", post(ollama_chat))
        .route("/v1/models", get(openai_models))
        .route("/v1/draft", post(draft))
        .route("/oxide/v1/complete", post(oxide_complete))
        .route("/oxide/v1/meta", get(oxide_meta))
        .route("/oxide/v1/models", get(oxide_models))
        .route("/oxide/v1/models/load", post(oxide_load))
        .route("/oxide/v1/usage", get(oxide_usage))
        .route("/status", get(status))
        .route("/metrics", get(metrics))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            auth_middleware,
        ));
    public.merge(protected).with_state(state)
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    let max = left.len().max(right.len());
    let mut diff = left.len() ^ right.len();
    for index in 0..max {
        let a = left.get(index).copied().unwrap_or(0);
        let b = right.get(index).copied().unwrap_or(0);
        diff |= usize::from(a ^ b);
    }
    diff == 0
}

fn request_key(headers: &HeaderMap) -> Option<String> {
    if let Some(value) = headers
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
    {
        if let Some((scheme, token)) = value.trim().split_once(' ') {
            if scheme.eq_ignore_ascii_case("bearer") && !token.trim().is_empty() {
                return Some(token.trim().to_string());
            }
        }
    }
    headers
        .get("x-api-key")
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

async fn auth_middleware(State(state): State<AppState>, request: Request, next: Next) -> Response {
    let Some(expected) = state.server.api_key() else {
        return next.run(request).await;
    };
    let valid = request_key(request.headers())
        .is_some_and(|provided| constant_time_eq(provided.as_bytes(), expected.as_bytes()));
    if valid {
        return next.run(request).await;
    }
    (
        StatusCode::UNAUTHORIZED,
        [(WWW_AUTHENTICATE, "Bearer realm=\"oxide\"")],
        Json(json!({
            "error": {
                "message": "invalid or missing API key",
                "type": "authentication_error",
                "code": "unauthorized",
            }
        })),
    )
        .into_response()
}

async fn health(State(state): State<AppState>) -> Response {
    let phase = state.server.phase().await;
    Json(json!({
        "status": "ok",
        "protocol": 1,
        "version": env!("CARGO_PKG_VERSION"),
        "pid": std::process::id(),
        "uptime_ms": state.server.uptime_ms(),
        "state": phase.label(),
        "closing": state.server.is_closing(),
    }))
    .into_response()
}

async fn ready(State(state): State<AppState>) -> Response {
    match state.server.active().await {
        Ok(active) if active.warming() => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "ready": false,
                "status": "warming",
                "error": "engine is warming its model",
            })),
        )
            .into_response(),
        Ok(active) => Json(json!({
            "ready": true,
            "status": "ready",
            "model": active.meta.model_name,
        }))
        .into_response(),
        Err(error) => {
            let status = if state.server.is_closing() {
                "shutting_down".to_string()
            } else {
                state.server.phase().await.label().to_string()
            };
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "ready": false,
                    "status": status,
                    "error": error.message,
                })),
            )
                .into_response()
        }
    }
}

/// Starts the engine and serves until the returned future is dropped.
///
/// # Errors
/// Returns [`WireError`] when the configuration violates the refusal policy or
/// the listener cannot be bound.
pub async fn serve(config: ServeConfig) -> Result<(), WireError> {
    config.validate()?;
    let server =
        Server::from_config(&config).map_err(|error| WireError::unavailable(error.message))?;
    serve_server(server, config.bind).await
}

/// Binds and serves a supervised server until shutdown.
///
/// # Errors
/// Returns [`WireError`] when the listener cannot bind or the server fails.
pub async fn serve_server(server: Server, bind: SocketAddr) -> Result<(), WireError> {
    let state = AppState::from_server(server.clone());
    let app = router(state);
    let listener = tokio::net::TcpListener::bind(bind)
        .await
        .map_err(|error| WireError::unavailable(format!("cannot bind {bind}: {error}")))?;
    let port = listener
        .local_addr()
        .map_err(|error| WireError::internal(error.to_string()))?
        .port();
    let runtime_file = server
        .write_runtime_file(port)
        .await
        .map_err(|error| WireError::internal(format!("cannot write runtime file: {error}")))?;
    log::line(format!("listening on http://{bind} (port {port})"));
    let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
    spawn_signal_handler(shutdown_tx.clone(), server.clone());
    let drain_server = server.clone();
    let mut drain_rx = shutdown_tx.subscribe();
    tokio::spawn(async move {
        while drain_rx.changed().await.is_ok() {
            if !*drain_rx.borrow() {
                continue;
            }
            drain_server.begin_shutdown();
            // Give graceful streams a short drain window before cancelling slots.
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            drain_server.cancel_active().await;
            break;
        }
    });
    if std::env::var_os("OXIDE_STDIN_LIFELINE").is_some() {
        let sender = shutdown_tx.clone();
        std::thread::Builder::new()
            .name("oxide-stdin-lifeline".into())
            .spawn(move || {
                use std::io::Read as _;
                let mut stdin = std::io::stdin();
                let mut byte = [0u8; 1];
                while matches!(stdin.read(&mut byte), Ok(count) if count > 0) {}
                let _ = sender.send(true);
            })
            .map_err(|error| WireError::internal(error.to_string()))?;
    }
    let app = app;
    let result = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            while shutdown_rx.changed().await.is_ok() {
                if *shutdown_rx.borrow() {
                    break;
                }
            }
        })
        .await
        .map_err(|error| WireError::internal(error.to_string()));
    server.shutdown_engine().await;
    server.remove_runtime_file(port);
    if let Some(path) = runtime_file {
        let _ = path;
    }
    result
}

fn spawn_signal_handler(sender: tokio::sync::watch::Sender<bool>, server: Server) {
    tokio::spawn(async move {
        wait_for_signal().await;
        server.begin_shutdown();
        let _ = sender.send(true);
        wait_for_signal().await;
        std::process::exit(130);
    });
}

async fn wait_for_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut terminate = signal(SignalKind::terminate()).ok();
        let ctrl_c = tokio::signal::ctrl_c();
        match &mut terminate {
            Some(terminate) => {
                tokio::select! {
                    _ = ctrl_c => {}
                    _ = terminate.recv() => {}
                }
            }
            None => {
                let _ = ctrl_c.await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// Runs [`serve_server`] on a fresh runtime for synchronous callers.
///
/// # Errors
/// Returns whatever [`serve_server`] returns.
pub fn serve_server_blocking(server: Server, bind: SocketAddr) -> Result<(), WireError> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|error| WireError::internal(format!("cannot start the runtime: {error}")))?;
    runtime.block_on(serve_server(server, bind))
}

/// Runs [`serve`] on a fresh runtime, for the CLI's synchronous entry point.
///
/// # Errors
/// Returns whatever [`serve`] returns.
pub fn serve_blocking(config: ServeConfig) -> Result<(), WireError> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|error| WireError::internal(format!("cannot start the runtime: {error}")))?;
    runtime.block_on(serve(config))
}

fn error_response(error: &WireError) -> Response {
    let status = StatusCode::from_u16(error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (
        status,
        Json(json!({"error": {"message": error.message, "type": "invalid_request_error"}})),
    )
        .into_response()
}

/// Concatenates the conversation into one prompt.
fn prompt_text(
    request: &ChatRequest,
    template: ChatTemplate,
    level: ReasoningLevel,
    thinking: bool,
) -> String {
    // The tokenizer registers the reasoning markers as special tokens, so they are written exactly.
    const OPEN: &str = "\u{3C}think\u{3E}";
    const CLOSE: &str = "\u{3C}/think\u{3E}";
    let mut out = String::new();
    match template {
        ChatTemplate::Plain => {
            if let Some(system) = request.system.as_ref() {
                out.push_str(&system.text());
                out.push('\n');
            }
            for message in &request.messages {
                out.push_str(&message.role);
                out.push_str(": ");
                out.push_str(&message.content.text());
                out.push('\n');
            }
        }
        ChatTemplate::Qwen => {
            // The template always opens with a system turn that states the reasoning effort.
            let effort = if level == ReasoningLevel::Off {
                "off"
            } else {
                level.label()
            };
            out.push_str("<|im_start|>system\nReasoning effort is set to ");
            out.push_str(effort);
            out.push_str(".<|im_end|>\n");
            if let Some(system) = request.system.as_ref() {
                out.push_str("<|im_start|>system\n");
                out.push_str(&system.text());
                out.push_str("<|im_end|>\n");
            }
            for message in &request.messages {
                out.push_str("<|im_start|>");
                out.push_str(&message.role);
                out.push('\n');
                // Assistant turns carry an explicit (empty) thinking block.
                if message.role == "assistant" {
                    out.push_str(OPEN);
                    out.push_str(CLOSE);
                    out.push('\n');
                }
                out.push_str(&message.content.text());
                out.push_str("<|im_end|>\n");
            }
            // The generation prompt prefills the open marker; off closes it at once.
            out.push_str("<|im_start|>assistant\n");
            out.push_str(OPEN);
            if !thinking || level == ReasoningLevel::Off {
                out.push_str(CLOSE);
            }
        }
        ChatTemplate::Llama3 => {
            if let Some(system) = request.system.as_ref() {
                out.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
                out.push_str(&system.text());
                out.push_str("<|eot_id|>");
            }
            for message in &request.messages {
                out.push_str("<|start_header_id|>");
                out.push_str(&message.role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(&message.content.text());
                out.push_str("<|eot_id|>");
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
    }
    out
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<ChatRequest>,
) -> Response {
    handle_chat(state, headers, request, Dialect::OpenAi).await
}

async fn messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<ChatRequest>,
) -> Response {
    handle_chat(state, headers, request, Dialect::Anthropic).await
}

async fn ollama_chat(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<ChatRequest>,
) -> Response {
    handle_chat(state, headers, request, Dialect::Ollama).await
}

fn server_error_response(error: &ServerError) -> Response {
    let status = StatusCode::from_u16(error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (
        status,
        Json(json!({
            "error": {
                "message": error.message,
                "type": error.kind,
                "code": error.kind,
            }
        })),
    )
        .into_response()
}

fn build_generate(
    request: &ChatRequest,
    headers: &HeaderMap,
    dialect: Dialect,
    prompt: Vec<u32>,
    level: ReasoningLevel,
    thinking: bool,
) -> Generate {
    let max_tokens = request.max_tokens.unwrap_or(256).clamp(1, 8192);
    let mut generate = Generate::new(prompt, max_tokens);
    // A session header groups turns; a missing one becomes a fresh request session.
    generate.session_id = headers
        .get("x-oxide-session")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .trim()
        .to_string();
    generate.transport = dialect.as_str().to_string();
    generate.streamed = request.stream.unwrap_or(false);
    generate.reasoning = thinking && level != ReasoningLevel::Off;
    generate.reasoning_budget = if generate.reasoning {
        level.budget_for(max_tokens)
    } else {
        None
    };
    if let Some(temperature) = request.temperature {
        if temperature >= 0.0 {
            generate.sampling.temperature = temperature;
        }
    }
    if let Some(top_p) = request.top_p {
        if top_p > 0.0 && top_p <= 1.0 {
            generate.sampling.top_p = top_p;
        }
    }
    if let Some(stop) = request.stop.as_ref() {
        generate.stop = stop.sequences();
    }
    generate
}

async fn handle_chat(
    state: AppState,
    headers: HeaderMap,
    request: ChatRequest,
    dialect: Dialect,
) -> Response {
    if request.messages.is_empty() {
        return error_response(&WireError::bad_request("messages must not be empty"));
    }
    let active = match state.server.active_for(request.model.as_deref()).await {
        Ok(active) => active,
        Err(error) => return server_error_response(&error),
    };
    let (level, thinking) = match resolve_request_reasoning(
        &request,
        active.meta.reasoning_supported,
        active.meta.reasoning_default,
        active.meta.thinking_mode,
    ) {
        Ok(resolved) => resolved,
        Err(error) => return error_response(&error),
    };
    let prompt = (active.encode)(&prompt_text(
        &request,
        active.meta.template,
        level,
        thinking,
    ));
    if prompt.is_empty() {
        return error_response(&WireError::bad_request("the prompt tokenized to nothing"));
    }
    let prompt_tokens = prompt.len();
    active.prefetch_ple(prompt.clone());
    let generate = build_generate(&request, &headers, dialect, prompt, level, thinking);
    let streamed = generate.streamed;
    let model = active.meta.model_name.clone();
    log::line(format!(
        "request {} model={} stream={} prompt_tokens={}",
        dialect.as_str(),
        model,
        streamed,
        prompt_tokens
    ));
    let (events, lease) = match state.server.submit(&active, generate).await {
        Ok(result) => result,
        Err(error) => return server_error_response(&error),
    };
    if streamed {
        return stream(model, dialect, events, prompt_tokens, lease);
    }
    collect(model, dialect, events, prompt_tokens, lease).await
}

fn to_sse(frame: wire::Frame) -> SseEvent {
    let mut event = SseEvent::default();
    if let Some(name) = frame.event.as_deref() {
        event = event.event(name);
    }
    event.data(frame.data)
}

fn stream(
    model: String,
    dialect: Dialect,
    events: flume::Receiver<Event>,
    prompt_tokens: usize,
    lease: RequestLease,
) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<SseEvent, Infallible>>(32);
    tokio::spawn(async move {
        let lease = lease;
        let mut state = StreamState::new();
        // Anthropic streams open with a message envelope and explicit content blocks.
        let mut anthropic_index: Option<(bool, usize)> = None;
        let mut next_index = 0usize;
        if dialect == Dialect::Anthropic {
            let start = SseEvent::default().event("message_start").data(
                json!({
                    "type": "message_start",
                    "message": {
                        "id": "msg_oxide",
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": [],
                        "stop_reason": null,
                        "stop_sequence": null,
                        "usage": {"input_tokens": prompt_tokens, "output_tokens": 0}
                    }
                })
                .to_string(),
            );
            if tx.send(Ok(start)).await.is_err() {
                return;
            }
        }
        while let Ok(event) = events.recv_async().await {
            match event {
                Event::Chunk { section, text } => {
                    let reasoning = section == Section::Reasoning;
                    if dialect == Dialect::Anthropic {
                        if anthropic_index.is_none_or(|(current, _)| current != reasoning) {
                            if let Some((_, index)) = anthropic_index {
                                let stop = SseEvent::default().event("content_block_stop").data(
                                    json!({"type": "content_block_stop", "index": index})
                                        .to_string(),
                                );
                                if tx.send(Ok(stop)).await.is_err() {
                                    return;
                                }
                            }
                            let index = next_index;
                            next_index += 1;
                            let block = if reasoning {
                                json!({"type": "thinking", "thinking": ""})
                            } else {
                                json!({"type": "text", "text": ""})
                            };
                            let start = SseEvent::default().event("content_block_start").data(
                                json!({
                                    "type": "content_block_start",
                                    "index": index,
                                    "content_block": block
                                })
                                .to_string(),
                            );
                            if tx.send(Ok(start)).await.is_err() {
                                return;
                            }
                            anthropic_index = Some((reasoning, index));
                        }
                        let index = anthropic_index.map_or(0, |(_, index)| index);
                        let delta = if reasoning {
                            json!({"type": "thinking_delta", "thinking": text})
                        } else {
                            json!({"type": "text_delta", "text": text})
                        };
                        let frame = SseEvent::default().event("content_block_delta").data(
                            json!({
                                "type": "content_block_delta",
                                "index": index,
                                "delta": delta
                            })
                            .to_string(),
                        );
                        if reasoning {
                            state.reasoning.push_str(&text);
                        } else {
                            state.content.push_str(&text);
                        }
                        state.frames += 1;
                        if tx.send(Ok(frame)).await.is_err() {
                            return;
                        }
                        continue;
                    }
                    let frame = wire::chunk_frame(dialect, &model, reasoning, &text, &mut state);
                    if tx.send(Ok(to_sse(frame))).await.is_err() {
                        return;
                    }
                }
                Event::Done { reason, stats, .. } => {
                    lease.record(stats.as_deref());
                    let call = wire::detect_tool_call(&state.content);
                    if dialect == Dialect::Anthropic {
                        if let Some((_, index)) = anthropic_index {
                            let stop = SseEvent::default().event("content_block_stop").data(
                                json!({"type": "content_block_stop", "index": index}).to_string(),
                            );
                            if tx.send(Ok(stop)).await.is_err() {
                                return;
                            }
                        }
                        let completion_tokens = stats
                            .as_ref()
                            .map_or(state.frames.max(1), |stats| stats.completion_tokens);
                        let prompt_tokens = stats
                            .as_ref()
                            .map_or(prompt_tokens, |stats| stats.prompt_tokens);
                        let stop_reason = call.as_ref().map_or_else(
                            || {
                                if reason == FinishReason::Length {
                                    "max_tokens"
                                } else {
                                    "end_turn"
                                }
                            },
                            |_| "tool_use",
                        );
                        let mut delta = json!({
                            "type": "message_delta",
                            "delta": {"stop_reason": stop_reason, "stop_sequence": null},
                            "usage": {
                                "input_tokens": prompt_tokens,
                                "output_tokens": completion_tokens
                            }
                        });
                        if let Some(stats) = stats.as_deref() {
                            delta["oxide"] = stats.wire_json();
                        }
                        let delta_event = SseEvent::default()
                            .event("message_delta")
                            .data(delta.to_string());
                        if tx.send(Ok(delta_event)).await.is_err() {
                            return;
                        }
                        let stop = SseEvent::default()
                            .event("message_stop")
                            .data(json!({"type": "message_stop"}).to_string());
                        let _ = tx.send(Ok(stop)).await;
                        return;
                    }
                    let frame = wire::done_frame(
                        dialect,
                        &model,
                        reason.openai(),
                        call.as_ref(),
                        prompt_tokens,
                        &state,
                        stats.as_deref(),
                    );
                    if tx.send(Ok(to_sse(frame))).await.is_err() {
                        return;
                    }
                    if dialect == Dialect::OpenAi {
                        let _ = tx.send(Ok(SseEvent::default().data("[DONE]"))).await;
                    }
                    return;
                }
            }
        }
    });
    Sse::new(ReceiverStream::new(rx)).into_response()
}

async fn collect(
    model: String,
    dialect: Dialect,
    events: flume::Receiver<Event>,
    prompt_tokens: usize,
    lease: RequestLease,
) -> Response {
    let mut state = StreamState::new();
    let mut reason = FinishReason::Eos;
    let mut completion_tokens = 0;
    let mut done_stats = None;
    while let Ok(event) = events.recv_async().await {
        match event {
            Event::Chunk { section, text } => {
                if section == Section::Reasoning {
                    state.reasoning.push_str(&text);
                } else {
                    state.content.push_str(&text);
                }
                completion_tokens += 1;
            }
            Event::Done {
                reason: finished,
                stats: done,
                ..
            } => {
                lease.record(done.as_deref());
                reason = finished;
                done_stats = done;
                break;
            }
        }
    }
    state.completion_tokens = done_stats
        .as_ref()
        .map_or(completion_tokens, |stats| stats.completion_tokens);
    let call = wire::detect_tool_call(&state.content);
    Json(wire::response(
        dialect,
        &model,
        &state,
        call.as_ref(),
        reason.openai(),
        prompt_tokens,
        done_stats.as_deref(),
    ))
    .into_response()
}

async fn draft(State(state): State<AppState>, Json(request): Json<DraftRequest>) -> Response {
    let active = match state.server.active().await {
        Ok(active) => active,
        Err(error) => return server_error_response(&error),
    };
    let tokens = match request.tokens {
        Some(tokens) if !tokens.is_empty() => tokens,
        _ => (active.encode)(&request.prompt),
    };
    if tokens.is_empty() {
        return error_response(&WireError::bad_request("a draft needs a prompt"));
    }
    match active.handle.draft(tokens) {
        Ok(draft) => {
            let id = format!("cp-{}-{}", draft.position, draft.checkpoint.bytes());
            if let Ok(mut drafts) = state.drafts.lock() {
                drafts.insert(id.clone(), draft.checkpoint.clone());
            }
            Json(DraftResponse {
                token: draft.token,
                position: draft.position,
                checkpoint_id: id,
            })
            .into_response()
        }
        Err(error) => error_response(&WireError::unavailable(error.to_string())),
    }
}

async fn status(State(state): State<AppState>) -> Response {
    let meta = state.server.meta().await;
    if let Ok(active) = state.server.active().await {
        if let Ok(status) = active.handle.status() {
            return Json(json!({
                "status": meta["status"],
                "path": status.path,
                "reference": status.reference || active.meta.reference,
                "capacity": status.capacity,
                "active": status.active,
                "cached_prefixes": status.cached_prefixes,
                "quantum_ms": status.quantum_ms,
                "max_context": status.max_context,
                "fallback_visible": active.meta.reference,
                "model": active.meta.model_name,
                "reasoning_supported": active.meta.reasoning_supported,
                "pinned": meta["pinned"],
            }))
            .into_response();
        }
    }
    Json(json!({
        "status": meta["status"],
        "model": meta["model"],
        "pinned": meta["pinned"],
        "error": meta["error"],
    }))
    .into_response()
}

/// Usage payload shared by stateless completion events and non-streaming replies.
fn usage_json(
    stats: Option<&oxide_engine::stats::GenerationStats>,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> serde_json::Value {
    let prompt = stats.map_or(prompt_tokens, |stats| stats.prompt_tokens);
    let completion = stats.map_or(completion_tokens, |stats| stats.completion_tokens);
    let mut value = json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    });
    if let Some(stats) = stats {
        value["pp_tps"] = json!(stats.pp_tps());
        value["tg_tps"] = json!(stats.tg_tps());
        value["prefill_ms"] = json!(stats.prefill_ms());
        value["decode_ms"] = json!(stats.decode_ms());
        value["ttft_ms"] = json!(stats.ttft_ms());
        value["total_ms"] = json!(stats.total_ms());
        value["oxide"] = stats.wire_json();
    }
    value
}

async fn oxide_meta(State(state): State<AppState>) -> Response {
    Json(state.server.meta().await).into_response()
}

async fn oxide_models(State(state): State<AppState>) -> Response {
    Json(state.server.models().await).into_response()
}

async fn openai_models(State(state): State<AppState>) -> Response {
    let catalog = state.server.models().await;
    let data = catalog["models"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|model| {
            json!({
                "id": model["id"],
                "object": "model",
                "created": 0,
                "owned_by": "oxide",
                "active": model["active"],
            })
        })
        .collect::<Vec<_>>();
    Json(json!({"object": "list", "data": data})).into_response()
}

async fn oxide_load(
    State(state): State<AppState>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    let Some(model) = body
        .get("model")
        .or_else(|| body.get("name"))
        .and_then(serde_json::Value::as_str)
    else {
        return error_response(&WireError::bad_request("`model` is required"));
    };
    let draft = body.get("draft").and_then(serde_json::Value::as_str);
    let lora = body.get("lora").and_then(serde_json::Value::as_str);
    match state.server.switch(model, draft, lora).await {
        Ok(resolved) => {
            let mut meta = state.server.meta().await;
            meta["loaded"] = json!({
                "id": resolved.name,
                "path": resolved.path.display().to_string(),
            });
            Json(meta).into_response()
        }
        Err(error) => server_error_response(&error),
    }
}

async fn oxide_usage(State(state): State<AppState>) -> Response {
    Json(state.server.usage().await).into_response()
}

async fn oxide_complete(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<ChatRequest>,
) -> Response {
    if request.messages.is_empty() {
        return error_response(&WireError::bad_request("messages must not be empty"));
    }
    let active = match state.server.active_for(request.model.as_deref()).await {
        Ok(active) => active,
        Err(error) => return server_error_response(&error),
    };
    let (level, thinking) = match resolve_request_reasoning(
        &request,
        active.meta.reasoning_supported,
        active.meta.reasoning_default,
        active.meta.thinking_mode,
    ) {
        Ok(resolved) => resolved,
        Err(error) => return error_response(&error),
    };
    let prompt = (active.encode)(&prompt_text(
        &request,
        active.meta.template,
        level,
        thinking,
    ));
    if prompt.is_empty() {
        return error_response(&WireError::bad_request("the prompt tokenized to nothing"));
    }
    let prompt_tokens = prompt.len();
    active.prefetch_ple(prompt.clone());
    let generate = build_generate(&request, &headers, Dialect::OpenAi, prompt, level, thinking);
    let streamed = generate.streamed;
    let model = active.meta.model_name.clone();
    log::line(format!(
        "request complete model={model} stream={streamed} prompt_tokens={prompt_tokens}"
    ));
    let (events, lease) = match state.server.submit(&active, generate).await {
        Ok(result) => result,
        Err(error) => return server_error_response(&error),
    };
    if streamed {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<SseEvent, Infallible>>(32);
        tokio::spawn(async move {
            let lease = lease;
            let mut reasoning = String::new();
            let mut content = String::new();
            let events = events;
            while let Ok(event) = events.recv_async().await {
                match event {
                    Event::Chunk { section, text } => {
                        let (name, target) = if section == Section::Reasoning {
                            reasoning.push_str(&text);
                            ("reasoning", "reasoning")
                        } else {
                            content.push_str(&text);
                            ("content", "content")
                        };
                        let frame = SseEvent::default().event(name).data(
                            json!({"type": name, "text": text, "section": target}).to_string(),
                        );
                        if tx.send(Ok(frame)).await.is_err() {
                            return;
                        }
                    }
                    Event::Done { reason, stats, .. } => {
                        lease.record(stats.as_deref());
                        let completion_tokens = stats
                            .as_ref()
                            .map_or(content.split_whitespace().count(), |stats| {
                                stats.completion_tokens
                            });
                        let usage = usage_json(stats.as_deref(), prompt_tokens, completion_tokens);
                        let usage_event = SseEvent::default()
                            .event("usage")
                            .data(json!({"type": "usage", "usage": usage}).to_string());
                        if tx.send(Ok(usage_event)).await.is_err() {
                            return;
                        }
                        let done_event = SseEvent::default().event("done").data(
                            json!({
                                "type": "done",
                                "model": model,
                                "finish_reason": reason.openai(),
                                "reason": reason.label(),
                                "usage": usage,
                            })
                            .to_string(),
                        );
                        let _ = tx.send(Ok(done_event)).await;
                        return;
                    }
                }
            }
        });
        return Sse::new(ReceiverStream::new(rx)).into_response();
    }
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut reason = FinishReason::Eos;
    let mut done_stats = None;
    let mut emitted = 0usize;
    let events = events;
    while let Ok(event) = events.recv_async().await {
        match event {
            Event::Chunk { section, text } => {
                emitted += 1;
                if section == Section::Reasoning {
                    reasoning.push_str(&text);
                } else {
                    content.push_str(&text);
                }
            }
            Event::Done {
                reason: finished,
                stats,
                ..
            } => {
                lease.record(stats.as_deref());
                reason = finished;
                done_stats = stats;
                break;
            }
        }
    }
    let usage = usage_json(done_stats.as_deref(), prompt_tokens, emitted);
    Json(json!({
        "id": "cmpl-oxide",
        "object": "oxide.completion",
        "model": model,
        "reasoning": reasoning,
        "content": content,
        "finish_reason": reason.openai(),
        "done": reason.label(),
        "usage": usage,
    }))
    .into_response()
}

async fn metrics(State(state): State<AppState>) -> Response {
    let counters = state.server.counters().await;
    let body = format!(
        "# HELP oxide_requests_total Requests accepted.\n# TYPE oxide_requests_total counter\noxide_requests_total {}\n# HELP oxide_refused_total Requests refused.\n# TYPE oxide_refused_total counter\noxide_refused_total {}\n# HELP oxide_tokens_total Tokens produced.\n# TYPE oxide_tokens_total counter\noxide_tokens_total {}\n# HELP oxide_prefix_hits_total Prefix-cache hits.\n# TYPE oxide_prefix_hits_total counter\noxide_prefix_hits_total {}\n",
        counters.requests, counters.refused, counters.tokens, counters.cache_hits
    ) + &format!(
        "# HELP oxide_prompt_tokens_total Prompt tokens prefilled.\n# TYPE oxide_prompt_tokens_total counter\noxide_prompt_tokens_total {}\n# HELP oxide_completion_tokens_total Visible output tokens.\n# TYPE oxide_completion_tokens_total counter\noxide_completion_tokens_total {}\n# HELP oxide_prefill_seconds_total Prefill time.\n# TYPE oxide_prefill_seconds_total counter\noxide_prefill_seconds_total {:.6}\n# HELP oxide_decode_seconds_total Decode time.\n# TYPE oxide_decode_seconds_total counter\noxide_decode_seconds_total {:.6}\n",
        counters.prompt_tokens,
        counters.completion_tokens,
        counters.prefill_nanos as f64 / 1e9,
        counters.decode_nanos as f64 / 1e9,
    );
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        body,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn request() -> ChatRequest {
        serde_json::from_value(json!({
            "messages": [
                {"role": "user", "content": "Hi"}
            ]
        }))
        .unwrap()
    }

    #[test]
    fn the_qwen4_fixture_selects_chatml_from_its_jinja_file() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/qwen4-35b-a3b");
        let (template, source) = ChatTemplate::detect(&dir).expect("fixture ships a template");
        assert_eq!(template, ChatTemplate::Qwen);
        assert_eq!(source, "chat_template.jinja");
        let text = prompt_text(&request(), template, ReasoningLevel::High, true);
        assert!(text.contains("<|im_start|>user\nHi<|im_end|>\n"));
        assert!(text.contains("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"));
        assert!(text.ends_with("<|im_start|>assistant\n\u{3C}think\u{3E}"));
    }

    #[test]
    fn qwen_with_thinking_off_closes_the_block_in_the_prompt() {
        let mut request = request();
        request.think = Some(false);
        let text = prompt_text(&request, ChatTemplate::Qwen, ReasoningLevel::Off, false);
        assert!(text.contains("Reasoning effort is set to off."));
        assert!(text.ends_with("<|im_start|>assistant\n\u{3C}think\u{3E}\u{3C}/think\u{3E}"));
    }

    #[test]
    fn llama3_headers_select_the_llama3_template() {
        let template = ChatTemplate::from_source(
            "{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>{% endfor %}",
        );
        assert_eq!(template, Some(ChatTemplate::Llama3));
        let text = prompt_text(&request(), ChatTemplate::Llama3, ReasoningLevel::High, true);
        assert!(text.contains("<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"));
    }

    #[test]
    fn tokenizer_config_is_read_when_no_jinja_file_exists() {
        let dir = std::env::temp_dir().join(format!("oxide-template-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template":"<|im_start|>{{ role }}<|im_end|>"}"#,
        )
        .unwrap();
        let (template, source) = ChatTemplate::detect(&dir).expect("template in config");
        assert_eq!(template, ChatTemplate::Qwen);
        assert_eq!(source, "tokenizer_config.json");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_source_without_chat_markers_is_not_guessed() {
        assert_eq!(ChatTemplate::from_source("{{ messages }}"), None);
    }
}
