//! Streaming completion route with frontend-owned checkpoints.
//!
//! The UI host persists the user turn before contacting the inference server,
//! forwards SSE deltas incrementally, checkpoints the assistant reply on a
//! timer/token threshold, and records the final state or interruption.

use std::convert::Infallible;
use std::time::{Duration, Instant};

use axum::Json;
use axum::extract::State;
use axum::http::header::{CONTENT_TYPE, HeaderName};
use axum::http::{HeaderValue, StatusCode};
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use oxide_chats::{AssistantDelta, Chat, ChatStore, MessageState, Role, Settings, Usage};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};
use tokio_stream::wrappers::ReceiverStream;

use crate::auth::MAX_BODY_BYTES;
use crate::routes::{api_error, chat_error, normalize_reasoning, valid_chat_id};
use crate::state::{ActiveMap, AppState};

const CHECKPOINT_INTERVAL: Duration = Duration::from_millis(250);
const CHECKPOINT_TOKENS: usize = 20;
const MAX_UPSTREAM_ERROR_BYTES: usize = 64 * 1024;

/// Request body for `POST /api/complete`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct CompleteRequest {
    #[serde(default)]
    chat_id: Option<String>,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default, alias = "reasoning_effort")]
    reasoning: Option<String>,
    #[serde(default)]
    thinking: Option<String>,
    #[serde(default)]
    think: Option<bool>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    settings: Option<CompleteSettings>,
    #[serde(default)]
    stateless: Option<bool>,
    #[serde(default)]
    persist: Option<bool>,
    #[serde(default)]
    messages: Option<Vec<IncomingMessage>>,
}

#[derive(Debug, Default, Deserialize)]
struct CompleteSettings {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct IncomingMessage {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct UpstreamMessage {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct UpstreamRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    messages: Vec<UpstreamMessage>,
    stream: bool,
    reasoning_effort: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    think: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
}

#[derive(Debug, Clone)]
#[allow(clippy::struct_field_names)]
struct Persisted {
    chat_id: String,
    message_id: String,
    user_message_id: Option<String>,
}

/// Removes the active-completion entry when the request task ends.
struct ActiveGuard {
    active: ActiveMap,
    chat_id: String,
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        if let Ok(mut map) = self.active.lock() {
            map.remove(&self.chat_id);
        }
    }
}

fn claim_active(
    active: &ActiveMap,
    chat_id: &str,
    sender: watch::Sender<bool>,
) -> Result<ActiveGuard, Response> {
    let Ok(mut map) = active.lock() else {
        return Err(api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "state_error",
            "active completion registry is poisoned",
        ));
    };
    if map.contains_key(chat_id) {
        return Err(api_error(
            StatusCode::CONFLICT,
            "chat_busy",
            "a completion is already running for this chat",
        ));
    }
    map.insert(chat_id.to_string(), sender);
    drop(map);
    Ok(ActiveGuard {
        active: active.clone(),
        chat_id: chat_id.to_string(),
    })
}

fn default_reasoning(state: &AppState) -> String {
    let settings = Settings::load(&state.settings_path);
    normalize_reasoning(&settings.reasoning)
        .unwrap_or_else(|| oxide_chats::DEFAULT_REASONING.to_string())
}

fn chat_messages(chat: &Chat) -> Vec<UpstreamMessage> {
    chat.messages
        .iter()
        .filter(|message| !message.content.trim().is_empty())
        .map(|message| UpstreamMessage {
            role: match message.role {
                Role::User => "user".to_string(),
                Role::Assistant => "assistant".to_string(),
            },
            content: message.content.clone(),
        })
        .collect()
}

fn stateless_messages(
    request: &CompleteRequest,
    content: &str,
) -> Result<Vec<UpstreamMessage>, &'static str> {
    if let Some(messages) = request
        .messages
        .as_ref()
        .filter(|messages| !messages.is_empty())
    {
        let mut out = Vec::with_capacity(messages.len());
        for message in messages {
            if !matches!(message.role.as_str(), "user" | "assistant" | "system") {
                return Err("message role must be user, assistant or system");
            }
            out.push(UpstreamMessage {
                role: message.role.clone(),
                content: message.content.clone(),
            });
        }
        return Ok(out);
    }
    if content.trim().is_empty() {
        return Err("content must not be empty");
    }
    Ok(vec![UpstreamMessage {
        role: "user".to_string(),
        content: content.to_string(),
    }])
}

fn parse_usage_value(value: &Value) -> Option<Usage> {
    let usage = value.get("usage").unwrap_or(value);
    if !usage.is_object() {
        return None;
    }
    let has_metric = usage.get("prompt_tokens").is_some()
        || usage.get("completion_tokens").is_some()
        || usage.get("pp_tps").is_some()
        || usage.get("tg_tps").is_some();
    if !has_metric {
        return None;
    }
    Some(Usage {
        pp_tps: usage.get("pp_tps").and_then(Value::as_f64),
        ttft_ms: usage.get("ttft_ms").and_then(Value::as_f64),
        tg_tps: usage.get("tg_tps").and_then(Value::as_f64),
        prompt_tokens: usage
            .get("prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        completion_tokens: usage
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        ram_bytes: usage.get("ram_bytes").and_then(Value::as_u64),
    })
}

fn parse_usage_data(data: &str) -> Option<Usage> {
    serde_json::from_str::<Value>(data)
        .ok()
        .and_then(|value| parse_usage_value(&value))
}

fn event_text(data: &str) -> String {
    let Ok(value) = serde_json::from_str::<Value>(data) else {
        return String::new();
    };
    value
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

async fn read_bounded_error(response: reqwest::Response) -> String {
    let mut bytes = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(Ok(chunk)) = stream.next().await {
        let remaining = MAX_UPSTREAM_ERROR_BYTES.saturating_sub(bytes.len());
        if remaining == 0 {
            break;
        }
        if chunk.len() > remaining {
            bytes.extend_from_slice(&chunk[..remaining]);
            break;
        }
        bytes.extend_from_slice(&chunk);
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn upstream_error_message(status: StatusCode, body: &str) -> String {
    let trimmed = body.trim();
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        if let Some(message) = value
            .get("error")
            .and_then(|error| error.get("message").or(Some(error)))
            .and_then(Value::as_str)
            .filter(|message| !message.is_empty())
        {
            return message.to_string();
        }
        if let Some(message) = value
            .get("message")
            .and_then(Value::as_str)
            .filter(|message| !message.is_empty())
        {
            return message.to_string();
        }
    }
    if trimmed.is_empty() {
        format!("inference server returned {status}")
    } else {
        trimmed.chars().take(2048).collect()
    }
}

fn mark_error(store: &ChatStore, persisted: Option<&Persisted>, message: &str) {
    if let Some(persisted) = persisted {
        let _ = store.finish_assistant(
            &persisted.chat_id,
            &persisted.message_id,
            None,
            MessageState::Error,
            Some(message.to_string()),
        );
    }
}

fn set_header(response: &mut Response, name: &'static str, value: &str) {
    if let Ok(value) = HeaderValue::from_str(value) {
        response
            .headers_mut()
            .insert(HeaderName::from_static(name), value);
    }
}

fn with_persisted_headers(mut response: Response, persisted: Option<&Persisted>) -> Response {
    if let Some(persisted) = persisted {
        set_header(&mut response, "x-oxide-chat-id", &persisted.chat_id);
        set_header(&mut response, "x-oxide-message-id", &persisted.message_id);
        if let Some(user_id) = persisted.user_message_id.as_deref() {
            set_header(&mut response, "x-oxide-user-message-id", user_id);
        }
    }
    response
}

async fn send_sse(
    tx: &mpsc::Sender<Result<SseEvent, Infallible>>,
    event: &str,
    data: String,
) -> bool {
    let frame = SseEvent::default().event(event).data(data);
    tx.send(Ok(frame)).await.is_ok()
}

fn flush_checkpoint(
    store: &ChatStore,
    persisted: Option<&Persisted>,
    pending_reasoning: &mut String,
    pending_content: &mut String,
) -> Result<(), String> {
    let Some(persisted) = persisted else {
        pending_reasoning.clear();
        pending_content.clear();
        return Ok(());
    };
    if pending_reasoning.is_empty() && pending_content.is_empty() {
        return Ok(());
    }
    store
        .append_assistant_delta(
            &persisted.chat_id,
            &persisted.message_id,
            AssistantDelta::new(pending_reasoning, pending_content),
        )
        .map_err(|error| error.to_string())?;
    pending_reasoning.clear();
    pending_content.clear();
    Ok(())
}

/// Handles `POST /api/complete`.
pub(crate) async fn complete(
    State(state): State<AppState>,
    Json(request): Json<CompleteRequest>,
) -> Response {
    let settings = request.settings.as_ref();
    let model = request
        .model
        .clone()
        .or_else(|| settings.and_then(|settings| settings.model.clone()))
        .map(|model| model.trim().to_string())
        .filter(|model| !model.is_empty());
    let max_tokens = request
        .max_tokens
        .or_else(|| settings.and_then(|settings| settings.max_tokens));
    let temperature = request
        .temperature
        .or_else(|| settings.and_then(|settings| settings.temperature));
    let top_p = request
        .top_p
        .or_else(|| settings.and_then(|settings| settings.top_p));
    let explicit_reasoning = match request
        .reasoning
        .clone()
        .or_else(|| settings.and_then(|settings| settings.reasoning.clone()))
    {
        Some(value) => match normalize_reasoning(&value) {
            Some(reasoning) => Some(reasoning),
            None => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_reasoning",
                    "reasoning must be none, low, medium, high, xhigh or max",
                );
            }
        },
        None => None,
    };
    let stateless = request.stateless.unwrap_or(false) || request.persist == Some(false);
    if stateless && request.chat_id.is_some() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "stateless completion cannot target a chat",
        );
    }
    let content = request.content.clone().unwrap_or_default();
    if !stateless && content.trim().is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "empty_content",
            "content must not be empty",
        );
    }

    // Claim the active slot before persisting anything for an existing chat.
    let mut guard: Option<ActiveGuard> = None;
    let mut persisted: Option<Persisted> = None;
    let messages: Vec<UpstreamMessage>;
    let reasoning: String;
    let requested_chat = if stateless {
        None
    } else {
        request.chat_id.clone()
    };
    if !stateless {
        if let Some(chat_id) = requested_chat.as_deref() {
            if !valid_chat_id(chat_id) {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_chat_id",
                    "chat id must be 1-128 ASCII letters, digits, '-' or '_'",
                );
            }
        }
    }
    let (cancel_tx, cancel_rx) = watch::channel(false);

    if stateless {
        messages = match stateless_messages(&request, &content) {
            Ok(messages) => messages,
            Err(message) => {
                return api_error(StatusCode::BAD_REQUEST, "invalid_request", message);
            }
        };
        reasoning = explicit_reasoning.unwrap_or_else(|| default_reasoning(&state));
    } else if let Some(chat_id) = requested_chat {
        let active_guard = match claim_active(&state.active, &chat_id, cancel_tx.clone()) {
            Ok(guard) => guard,
            Err(response) => return response,
        };
        guard = Some(active_guard);
        let user = match state.store.append_user_message(&chat_id, &content) {
            Ok(message) => message,
            Err(error) => return chat_error(error),
        };
        let chat = match state.store.load(&chat_id) {
            Ok(chat) => chat,
            Err(error) => return chat_error(error),
        };
        reasoning = explicit_reasoning
            .or_else(|| normalize_reasoning(&chat.reasoning))
            .unwrap_or_else(|| default_reasoning(&state));
        messages = chat_messages(&chat);
        let assistant =
            match state
                .store
                .begin_assistant(&chat_id, model.as_deref(), Some(&reasoning))
            {
                Ok(message) => message,
                Err(error) => return chat_error(error),
            };
        persisted = Some(Persisted {
            chat_id,
            message_id: assistant.id,
            user_message_id: Some(user.id),
        });
    } else {
        reasoning = explicit_reasoning.unwrap_or_else(|| {
            match normalize_reasoning(&Settings::load(&state.settings_path).reasoning) {
                Some(value) => value,
                None => oxide_chats::DEFAULT_REASONING.to_string(),
            }
        });
        let chat = match state.store.create_with_user(model.as_deref(), &content) {
            Ok(chat) => chat,
            Err(error) => return chat_error(error),
        };
        let active_guard = match claim_active(&state.active, &chat.id, cancel_tx.clone()) {
            Ok(guard) => guard,
            Err(response) => return response,
        };
        guard = Some(active_guard);
        let user_message_id = chat.messages.last().map(|message| message.id.clone());
        messages = chat_messages(&chat);
        let assistant =
            match state
                .store
                .begin_assistant(&chat.id, model.as_deref(), Some(&reasoning))
            {
                Ok(message) => message,
                Err(error) => return chat_error(error),
            };
        persisted = Some(Persisted {
            chat_id: chat.id.clone(),
            message_id: assistant.id,
            user_message_id,
        });
    }

    let think = request
        .think
        .or_else(|| (reasoning == "none").then_some(false));
    let upstream_body = UpstreamRequest {
        model,
        messages,
        stream: true,
        reasoning_effort: reasoning,
        thinking: request.thinking.clone(),
        think,
        max_tokens,
        temperature,
        top_p,
    };
    // A body built purely from local fields fits far below the limit.
    let encoded = match serde_json::to_vec(&upstream_body) {
        Ok(bytes) if bytes.len() <= MAX_BODY_BYTES => bytes,
        Ok(_) => {
            if let Some(persisted) = persisted.as_ref() {
                mark_error(&state.store, Some(persisted), "request body too large");
            }
            return with_persisted_headers(
                api_error(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "body_too_large",
                    "request body exceeds the 4 MiB limit",
                ),
                persisted.as_ref(),
            );
        }
        Err(error) => {
            if let Some(persisted) = persisted.as_ref() {
                mark_error(&state.store, Some(persisted), &error.to_string());
            }
            return with_persisted_headers(
                api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "encode_error",
                    format!("failed to encode completion request: {error}"),
                ),
                persisted.as_ref(),
            );
        }
    };

    let Some(upstream) = state.ensure_upstream().await else {
        let message = "no inference server is running; start one from the server panel";
        if let Some(persisted) = persisted.as_ref() {
            mark_error(&state.store, Some(persisted), message);
        }
        return with_persisted_headers(
            api_error(StatusCode::SERVICE_UNAVAILABLE, "server_offline", message),
            persisted.as_ref(),
        );
    };
    let response = upstream
        .client
        .post(upstream.url("/oxide/v1/complete"))
        .header(CONTENT_TYPE, "application/json")
        .header(axum::http::header::ACCEPT, "text/event-stream")
        .body(encoded)
        .send()
        .await;
    let response = match response {
        Ok(response) => response,
        Err(error) => {
            let message = format!("inference server unavailable: {error}");
            if let Some(persisted) = persisted.as_ref() {
                mark_error(&state.store, Some(persisted), &message);
            }
            return with_persisted_headers(
                api_error(StatusCode::BAD_GATEWAY, "upstream_unavailable", message),
                persisted.as_ref(),
            );
        }
    };
    if !response.status().is_success() {
        let status =
            StatusCode::from_u16(response.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        let body = read_bounded_error(response).await;
        let message = upstream_error_message(status, &body);
        if let Some(persisted) = persisted.as_ref() {
            mark_error(&state.store, Some(persisted), &message);
        }
        return with_persisted_headers(
            api_error(status, "upstream_error", message),
            persisted.as_ref(),
        );
    }

    let (tx, rx) = mpsc::channel::<Result<SseEvent, Infallible>>(256);
    if let Some(persisted) = persisted.as_ref() {
        let start = json!({
            "type": "start",
            "chat_id": persisted.chat_id,
            "message_id": persisted.message_id,
            "user_message_id": persisted.user_message_id,
        });
        let _ = tx.try_send(Ok(SseEvent::default()
            .event("start")
            .data(start.to_string())));
    }

    let store = state.store.clone();
    let job_persisted = persisted.clone();
    let job_guard = guard.take();
    tokio::spawn(async move {
        let _guard = job_guard;
        let _cancel_keepalive = cancel_tx;
        let response = response;
        let mut stream = response.bytes_stream();
        let mut parser = SseParser::default();
        let mut pending_reasoning = String::new();
        let mut pending_content = String::new();
        let mut pending_events = 0usize;
        let mut last_flush = Instant::now();
        let mut dirty = false;
        let mut usage: Option<Usage> = None;
        let mut completed = false;
        let mut interrupted = false;
        let mut error_message: Option<String> = None;
        let mut ticker = tokio::time::interval(CHECKPOINT_INTERVAL);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut cancel_rx = cancel_rx;

        'outer: loop {
            tokio::select! {
                biased;
                changed = cancel_rx.changed() => {
                    if changed.is_ok() && *cancel_rx.borrow() {
                        interrupted = true;
                        break 'outer;
                    }
                    // A closed watch channel means cancellation can no longer arrive.
                }
                () = tx.closed() => {
                    interrupted = true;
                    break 'outer;
                }
                _ = ticker.tick() => {
                    if dirty {
                        if let Err(error) = flush_checkpoint(
                            &store,
                            job_persisted.as_ref(),
                            &mut pending_reasoning,
                            &mut pending_content,
                        ) {
                            error_message = Some(format!("checkpoint failed: {error}"));
                            break 'outer;
                        }
                        dirty = false;
                        pending_events = 0;
                        last_flush = Instant::now();
                    }
                }
                next = stream.next() => {
                    match next {
                        Some(Ok(chunk)) => {
                            for (event, data) in parser.feed(&chunk) {
                                match event.as_str() {
                                    "reasoning" => {
                                        let text = event_text(&data);
                                        if !text.is_empty() {
                                            pending_reasoning.push_str(&text);
                                            pending_events += 1;
                                            dirty = true;
                                        }
                                        if !send_sse(&tx, "reasoning", data).await {
                                            interrupted = true;
                                            break 'outer;
                                        }
                                    }
                                    "content" => {
                                        let text = event_text(&data);
                                        if !text.is_empty() {
                                            pending_content.push_str(&text);
                                            pending_events += 1;
                                            dirty = true;
                                        }
                                        if !send_sse(&tx, "content", data).await {
                                            interrupted = true;
                                            break 'outer;
                                        }
                                    }
                                    "usage" => {
                                        if let Some(parsed) = parse_usage_data(&data) {
                                            usage = Some(parsed);
                                        }
                                        if !send_sse(&tx, "usage", data).await {
                                            interrupted = true;
                                            break 'outer;
                                        }
                                    }
                                    "done" => {
                                        if let Some(parsed) = parse_usage_data(&data) {
                                            usage = Some(parsed);
                                        }
                                        if let Some(persisted) = job_persisted.as_ref() {
                                            let flush = flush_checkpoint(
                                                &store,
                                                Some(persisted),
                                                &mut pending_reasoning,
                                                &mut pending_content,
                                            );
                                            if let Err(error) = flush {
                                                error_message = Some(format!("checkpoint failed: {error}"));
                                                break 'outer;
                                            }
                                            let _ = store.complete_message(
                                                &persisted.chat_id,
                                                &persisted.message_id,
                                                usage.clone(),
                                            );
                                        }
                                        let _ = send_sse(&tx, "done", data).await;
                                        completed = true;
                                        break 'outer;
                                    }
                                    "error" => {
                                        let message = serde_json::from_str::<Value>(&data)
                                            .ok()
                                            .and_then(|value| {
                                                value
                                                    .get("message")
                                                    .and_then(Value::as_str)
                                                    .map(str::to_string)
                                            })
                                            .unwrap_or_else(|| data.clone());
                                        error_message = Some(message.clone());
                                        let payload = json!({"type": "error", "message": message});
                                        let _ = send_sse(&tx, "error", payload.to_string()).await;
                                        break 'outer;
                                    }
                                    other => {
                                        if !send_sse(&tx, other, data).await {
                                            interrupted = true;
                                            break 'outer;
                                        }
                                    }
                                }
                                if pending_events >= CHECKPOINT_TOKENS
                                    || last_flush.elapsed() >= CHECKPOINT_INTERVAL
                                {
                                    if let Err(error) = flush_checkpoint(
                                        &store,
                                        job_persisted.as_ref(),
                                        &mut pending_reasoning,
                                        &mut pending_content,
                                    ) {
                                        error_message = Some(format!("checkpoint failed: {error}"));
                                        break 'outer;
                                    }
                                    pending_events = 0;
                                    dirty = false;
                                    last_flush = Instant::now();
                                }
                            }
                        }
                        Some(Err(error)) => {
                            error_message = Some(format!("inference stream failed: {error}"));
                            break 'outer;
                        }
                        None => {
                            for (event, data) in parser.finish() {
                                match event.as_str() {
                                    "reasoning" => {
                                        pending_reasoning.push_str(&event_text(&data));
                                        if !send_sse(&tx, "reasoning", data).await {
                                            interrupted = true;
                                            break 'outer;
                                        }
                                    }
                                    "content" => {
                                        pending_content.push_str(&event_text(&data));
                                        if !send_sse(&tx, "content", data).await {
                                            interrupted = true;
                                            break 'outer;
                                        }
                                    }
                                    "usage" => {
                                        if let Some(parsed) = parse_usage_data(&data) {
                                            usage = Some(parsed);
                                        }
                                        let _ = send_sse(&tx, "usage", data).await;
                                    }
                                    "done" => {
                                        if let Some(parsed) = parse_usage_data(&data) {
                                            usage = Some(parsed);
                                        }
                                        if let Some(persisted) = job_persisted.as_ref() {
                                            let _ = flush_checkpoint(
                                                &store,
                                                Some(persisted),
                                                &mut pending_reasoning,
                                                &mut pending_content,
                                            );
                                            let _ = store.complete_message(
                                                &persisted.chat_id,
                                                &persisted.message_id,
                                                usage.clone(),
                                            );
                                        }
                                        let _ = send_sse(&tx, "done", data).await;
                                        completed = true;
                                        break 'outer;
                                    }
                                    _ => {}
                                }
                            }
                            break 'outer;
                        }
                    }
                }
            }
        }

        // Persist the final state exactly once.
        if !completed {
            if let Some(message) = error_message {
                if let Some(persisted) = job_persisted.as_ref() {
                    let _ = flush_checkpoint(
                        &store,
                        Some(persisted),
                        &mut pending_reasoning,
                        &mut pending_content,
                    );
                    let _ = store.finish_assistant(
                        &persisted.chat_id,
                        &persisted.message_id,
                        usage.clone(),
                        MessageState::Error,
                        Some(message.clone()),
                    );
                }
                let payload = json!({"type": "error", "message": message});
                let _ = send_sse(&tx, "error", payload.to_string()).await;
            } else if interrupted {
                if let Some(persisted) = job_persisted.as_ref() {
                    let _ = flush_checkpoint(
                        &store,
                        Some(persisted),
                        &mut pending_reasoning,
                        &mut pending_content,
                    );
                    let _ = store.mark_interrupted(&persisted.chat_id, &persisted.message_id);
                }
                let payload = json!({"type": "interrupted"});
                let _ = send_sse(&tx, "interrupted", payload.to_string()).await;
            } else {
                // Stream ended without a done event; keep partial output and label it interrupted.
                if let Some(persisted) = job_persisted.as_ref() {
                    let _ = flush_checkpoint(
                        &store,
                        Some(persisted),
                        &mut pending_reasoning,
                        &mut pending_content,
                    );
                    let _ = store.finish_assistant(
                        &persisted.chat_id,
                        &persisted.message_id,
                        usage.clone(),
                        MessageState::Interrupted,
                        Some("stream ended before completion".to_string()),
                    );
                }
                let payload = json!({
                    "type": "interrupted",
                    "message": "stream ended before completion",
                });
                let _ = send_sse(&tx, "interrupted", payload.to_string()).await;
            }
        }
    });

    let mut response = Sse::new(ReceiverStream::new(rx)).into_response();
    response = with_persisted_headers(response, persisted.as_ref());
    response
}

/// Minimal incremental SSE parser over raw upstream bytes.
#[derive(Debug, Default)]
struct SseParser {
    buffer: Vec<u8>,
    event: Option<String>,
    data: String,
    data_lines: usize,
}

impl SseParser {
    fn feed(&mut self, chunk: &[u8]) -> Vec<(String, String)> {
        self.buffer.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(position) = self.buffer.iter().position(|byte| *byte == b'\n') {
            let line_bytes: Vec<u8> = self.buffer.drain(..=position).collect();
            let mut line_bytes = line_bytes;
            line_bytes.pop();
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            let line = String::from_utf8_lossy(&line_bytes).into_owned();
            self.process_line(&line, &mut out);
        }
        out
    }

    fn finish(&mut self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        if !self.buffer.is_empty() {
            let line_bytes = std::mem::take(&mut self.buffer);
            let mut line_bytes = line_bytes;
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            let line = String::from_utf8_lossy(&line_bytes).into_owned();
            self.process_line(&line, &mut out);
        }
        self.dispatch(&mut out);
        out
    }

    fn process_line(&mut self, line: &str, out: &mut Vec<(String, String)>) {
        if line.is_empty() {
            self.dispatch(out);
            return;
        }
        if line.starts_with(':') {
            return;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            self.event = Some(rest.trim().to_string());
            return;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            if self.data_lines > 0 {
                self.data.push('\n');
            }
            self.data.push_str(rest.strip_prefix(' ').unwrap_or(rest));
            self.data_lines += 1;
        }
    }

    fn dispatch(&mut self, out: &mut Vec<(String, String)>) {
        if self.data_lines == 0 && self.event.is_none() {
            self.data.clear();
            return;
        }
        let event = self.event.take().unwrap_or_else(|| "message".to_string());
        let data = std::mem::take(&mut self.data);
        self.data_lines = 0;
        if !data.is_empty() || event != "message" {
            out.push((event, data));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_parser_handles_split_chunks_and_multiple_events() {
        let mut parser = SseParser::default();
        let first = parser.feed(b"event: reasoning\ndata: {\"text\":\"a\"}\n\n");
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].0, "reasoning");
        assert_eq!(first[0].1, "{\"text\":\"a\"}");
        let split = parser.feed(b"event: content\ndata: {\"text\":");
        assert_eq!(split.len(), 0);
        let rest = parser.feed(b"\"hi\"}\n\nevent: done\ndata: {\"type\":\"done\"}\n\n");
        assert_eq!(rest.len(), 2);
        assert_eq!(rest[0].0, "content");
        assert_eq!(rest[1].0, "done");
    }

    #[test]
    fn sse_parser_handles_crlf_and_final_event() {
        let mut parser = SseParser::default();
        let mut events = parser.feed(b"event: usage\r\ndata: {\"usage\":{}}\r\n\r\n");
        events.extend(parser.feed(b"event: done\ndata: {}"));
        events.extend(parser.finish());
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].0, "usage");
        assert_eq!(events[1].0, "done");
    }

    #[test]
    fn usage_parses_server_shape() {
        let usage = parse_usage_data(
            r#"{"type":"usage","usage":{"prompt_tokens":4,"completion_tokens":9,"pp_tps":12.5,"tg_tps":30.0,"ttft_ms":20.0}}"#,
        )
        .unwrap();
        assert_eq!(usage.prompt_tokens, 4);
        assert_eq!(usage.completion_tokens, 9);
        assert_eq!(usage.pp_tps, Some(12.5));
        assert_eq!(usage.ttft_ms, Some(20.0));
        assert_eq!(usage.tg_tps, Some(30.0));
    }

    #[test]
    fn event_text_ignores_non_json() {
        assert_eq!(event_text(r#"{"text":"hello"}"#), "hello");
        assert_eq!(event_text("not json"), "");
    }

    #[test]
    fn error_message_extracts_nested_and_raw_messages() {
        let status = StatusCode::BAD_REQUEST;
        assert_eq!(
            upstream_error_message(status, r#"{"error":{"message":"context limit reached"}}"#),
            "context limit reached"
        );
        assert_eq!(
            upstream_error_message(status, r#"{"error":"template failed"}"#),
            "template failed"
        );
        assert_eq!(
            upstream_error_message(status, "plain failure"),
            "plain failure"
        );
        assert_eq!(
            upstream_error_message(status, " "),
            "inference server returned 400 Bad Request"
        );
    }
}
