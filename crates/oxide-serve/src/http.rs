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

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;
use tokio_stream::wrappers::ReceiverStream;

use crate::engine::{Engine, EngineConfig, EngineHandle, Event, FinishReason, Generate};
use crate::wire::{
    self, ChatRequest, Dialect, DraftRequest, DraftResponse, StreamState, WireError,
};
use oxide_engine::reasoning::Section;

/// JSON map of checkpoint id to checkpoint, shared by the handlers.
type Drafts = Arc<Mutex<HashMap<String, oxide_models::Checkpoint>>>;

/// Text to tokens, installed by the CLI alongside the model's tokenizer.
pub type Encoder = Arc<dyn Fn(&str) -> Vec<u32> + Send + Sync>;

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

/// Shared handler state.
#[derive(Clone)]
pub struct AppState {
    engine: EngineHandle,
    encode: Encoder,
    model_name: String,
    reference: bool,
    chat_template: ChatTemplate,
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
        Self {
            engine,
            encode,
            model_name: model_name.into(),
            reference,
            chat_template,
            drafts: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// The checkpoint store, for tests that want to inspect it.
    #[must_use]
    pub fn drafts(&self) -> Drafts {
        Arc::clone(&self.drafts)
    }
}

/// Builds the full router.
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages))
        .route("/api/chat", post(ollama_chat))
        .route("/v1/draft", post(draft))
        .route("/status", get(status))
        .route("/metrics", get(metrics))
        .with_state(state)
}

/// Starts the engine and serves until the returned future is dropped.
///
/// # Errors
/// Returns [`WireError`] when the configuration violates the refusal policy or
/// the listener cannot be bound.
pub async fn serve(config: ServeConfig) -> Result<(), WireError> {
    config.validate()?;
    let engine = Engine::start(config.engine.clone())
        .map_err(|error| WireError::internal(error.to_string()))?;
    let state = AppState::new(
        engine.handle(),
        Arc::clone(&config.encode),
        config.model_name.clone(),
        config.engine.path == "reference",
        config.chat_template,
    );
    let app = router(state);
    let listener = tokio::net::TcpListener::bind(config.bind)
        .await
        .map_err(|error| WireError::unavailable(format!("cannot bind {}: {error}", config.bind)))?;
    axum::serve(listener, app)
        .await
        .map_err(|error| WireError::internal(error.to_string()))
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
fn prompt_text(request: &ChatRequest, template: ChatTemplate) -> String {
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
            let effort = if request.think == Some(false) {
                "off"
            } else {
                "high"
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
            if effort == "off" {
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

async fn handle_chat(
    state: AppState,
    headers: HeaderMap,
    request: ChatRequest,
    dialect: Dialect,
) -> Response {
    if request.messages.is_empty() {
        return error_response(&WireError::bad_request("messages must not be empty"));
    }
    let prompt = (state.encode)(&prompt_text(&request, state.chat_template));
    if prompt.is_empty() {
        return error_response(&WireError::bad_request("the prompt tokenized to nothing"));
    }
    let prompt_tokens = prompt.len();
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
    generate.reasoning = request.think.unwrap_or(true);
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

    let events = match state.engine.generate(generate) {
        Ok(events) => events,
        Err(error) => return error_response(&WireError::unavailable(error.to_string())),
    };
    if request.stream.unwrap_or(false) {
        return stream(state.model_name.clone(), dialect, events, prompt_tokens);
    }
    collect(state.model_name.clone(), dialect, events, prompt_tokens).await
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
) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<SseEvent, Infallible>>(32);
    tokio::spawn(async move {
        let mut state = StreamState::new();
        while let Ok(event) = events.recv_async().await {
            match event {
                Event::Chunk { section, text } => {
                    let reasoning = section == Section::Reasoning;
                    let frame = wire::chunk_frame(dialect, &model, reasoning, &text, &mut state);
                    if tx.send(Ok(to_sse(frame))).await.is_err() {
                        return;
                    }
                }
                Event::Done { reason, stats, .. } => {
                    let call = wire::detect_tool_call(&state.content);
                    let frame = wire::done_frame(
                        dialect,
                        &model,
                        reason.openai(),
                        call.as_ref(),
                        prompt_tokens,
                        &state,
                        stats.as_deref(),
                    );
                    let _ = tx.send(Ok(to_sse(frame))).await;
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
    let tokens = match request.tokens {
        Some(tokens) if !tokens.is_empty() => tokens,
        _ => (state.encode)(&request.prompt),
    };
    if tokens.is_empty() {
        return error_response(&WireError::bad_request("a draft needs a prompt"));
    }
    match state.engine.draft(tokens) {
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
    match state.engine.status() {
        Ok(status) => Json(json!({
            "status": "ok",
            "path": status.path,
            "reference": status.reference || state.reference,
            "capacity": status.capacity,
            "active": status.active,
            "cached_prefixes": status.cached_prefixes,
            "quantum_ms": status.quantum_ms,
            "max_context": status.max_context,
            "fallback_visible": state.reference,
        }))
        .into_response(),
        Err(error) => error_response(&WireError::unavailable(error.to_string())),
    }
}

async fn metrics(State(state): State<AppState>) -> Response {
    let counters = state.engine.counters();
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
        let text = prompt_text(&request(), template);
        assert!(text.contains("<|im_start|>user\nHi<|im_end|>\n"));
        assert!(text.contains("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"));
        assert!(text.ends_with("<|im_start|>assistant\n\u{3C}think\u{3E}"));
    }

    #[test]
    fn qwen_with_thinking_off_closes_the_block_in_the_prompt() {
        let mut request = request();
        request.think = Some(false);
        let text = prompt_text(&request, ChatTemplate::Qwen);
        assert!(text.contains("Reasoning effort is set to off."));
        assert!(text.ends_with("<|im_start|>assistant\n\u{3C}think\u{3E}\u{3C}/think\u{3E}"));
    }

    #[test]
    fn llama3_headers_select_the_llama3_template() {
        let template = ChatTemplate::from_source(
            "{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>{% endfor %}",
        );
        assert_eq!(template, Some(ChatTemplate::Llama3));
        let text = prompt_text(&request(), ChatTemplate::Llama3);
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
