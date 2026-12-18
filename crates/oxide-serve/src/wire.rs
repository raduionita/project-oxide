//! Wire formats.
//!
//! Three dialects, one engine. `OpenAI`, Anthropic and Ollama differ in how a
//! message, a tool call and a stream frame are spelled; they agree on what a
//! request means. This module owns the spelling so the HTTP layer owns only
//! transport.

use oxide_engine::GenerationStats;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Which client dialect a request arrived in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    /// `POST /v1/chat/completions`.
    OpenAi,
    /// `POST /v1/messages`.
    Anthropic,
    /// `POST /api/chat`.
    Ollama,
}

impl Dialect {
    /// Stable name, used in logs and `/status`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
            Self::Ollama => "ollama",
        }
    }
}

/// A refusal a handler can turn into a response.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct WireError {
    /// HTTP status.
    pub status: u16,
    /// Human-readable reason.
    pub message: String,
}

impl WireError {
    /// A 400 with the given reason.
    #[must_use]
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: message.into(),
        }
    }

    /// A 503 with the given reason.
    #[must_use]
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self {
            status: 503,
            message: message.into(),
        }
    }

    /// A 500 with the given reason.
    #[must_use]
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: 500,
            message: message.into(),
        }
    }
}

/// A message body: either a plain string or Anthropic's array of parts.
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum Content {
    /// A single string.
    Text(String),
    /// A list of typed parts; only `text` parts carry inference content.
    Parts(Vec<Part>),
}

impl Content {
    /// The text this body contributes, concatenated in order.
    #[must_use]
    pub fn text(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::Parts(parts) => {
                let mut out = String::new();
                for part in parts {
                    if part.kind == "text" || part.kind.is_empty() {
                        if let Some(text) = part.text.as_deref() {
                            out.push_str(text);
                        }
                    }
                }
                out
            }
        }
    }
}

/// One part of a structured message body.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Part {
    /// `text`, `image`, `tool_use`, `tool_result`, …
    #[serde(rename = "type", default)]
    pub kind: String,
    /// The text, when this part carries any.
    #[serde(default)]
    pub text: Option<String>,
}

/// One conversation message.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Message {
    /// `system`, `user`, `assistant`, or `tool`.
    pub role: String,
    /// The body.
    pub content: Content,
}

/// A tool the client offers.
#[derive(Debug, Clone, Deserialize, PartialEq, Default)]
pub struct ToolSpec {
    /// Tool name.
    #[serde(default)]
    pub name: Option<String>,
    /// `OpenAI` nests the name here.
    #[serde(default)]
    pub function: Option<FunctionSpec>,
    /// Description.
    #[serde(default)]
    pub description: Option<String>,
    /// JSON Schema for the arguments.
    #[serde(default, rename = "input_schema")]
    pub input_schema: Option<Value>,
}

/// The `OpenAI` `function` object inside a tool.
#[derive(Debug, Clone, Deserialize, PartialEq, Default)]
pub struct FunctionSpec {
    /// Tool name.
    #[serde(default)]
    pub name: Option<String>,
    /// Description.
    #[serde(default)]
    pub description: Option<String>,
    /// JSON Schema for the arguments.
    #[serde(default)]
    pub parameters: Option<Value>,
}

impl ToolSpec {
    /// The name under either dialect's spelling.
    #[must_use]
    pub fn name(&self) -> &str {
        self.name
            .as_deref()
            .or_else(|| self.function.as_ref().and_then(|f| f.name.as_deref()))
            .unwrap_or("")
    }

    /// The schema under either dialect's spelling.
    #[must_use]
    pub fn schema(&self) -> Value {
        self.input_schema
            .clone()
            .or_else(|| self.function.as_ref().and_then(|f| f.parameters.clone()))
            .unwrap_or_else(|| json!({"type": "object"}))
    }
}

/// A request body, superset of all three dialects.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct ChatRequest {
    /// Model name; the server runs one model, so this is advisory.
    #[serde(default)]
    pub model: Option<String>,
    /// Conversation.
    #[serde(default)]
    pub messages: Vec<Message>,
    /// Anthropic carries the system prompt out of band.
    #[serde(default)]
    pub system: Option<Content>,
    /// Token cap.
    #[serde(default, alias = "max_completion_tokens", alias = "num_predict")]
    pub max_tokens: Option<usize>,
    /// Whether to stream.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Stop sequences (string or array).
    #[serde(default)]
    pub stop: Option<StopField>,
    /// Tools the client offers.
    #[serde(default)]
    pub tools: Option<Vec<ToolSpec>>,
    /// Ollama asks for reasoning explicitly.
    #[serde(default)]
    pub think: Option<bool>,
    /// Reasoning effort selector (`none`, `low`, `medium`, `high`, `xhigh`, `max`).
    #[serde(default, alias = "reasoningEffort")]
    pub reasoning_effort: Option<String>,
    /// Per-request thinking mode (`on`, `off`, `auto`).
    #[serde(default)]
    pub thinking: Option<String>,
    /// Structured reasoning selection accepted from rich clients.
    #[serde(default)]
    pub reasoning: Option<Value>,
}

/// `stop` is a string in some clients and an array in others.
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum StopField {
    /// One sequence.
    One(String),
    /// Several.
    Many(Vec<String>),
}

impl StopField {
    /// Flattens either spelling.
    #[must_use]
    pub fn sequences(&self) -> Vec<String> {
        match self {
            Self::One(text) => vec![text.clone()],
            Self::Many(list) => list.clone(),
        }
    }
}

/// A body for `POST /v1/draft`.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct DraftRequest {
    /// Prompt text.
    #[serde(default)]
    pub prompt: String,
    /// Prompt tokens, when the client already tokenized.
    #[serde(default)]
    pub tokens: Option<Vec<u32>>,
}

/// A response for `POST /v1/draft`.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct DraftResponse {
    /// Next token.
    pub token: u32,
    /// Tokens covered by the checkpoint.
    pub position: usize,
    /// Checksum identifying the checkpoint, for a later restore.
    pub checkpoint_id: String,
}

/// A tool call the model asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    /// Tool name.
    pub name: String,
    /// Arguments, already parsed.
    pub arguments: Value,
}

/// The text protocol this build speaks for tool calls.
///
/// A model emits a single JSON object whose first key is `tool`; the handler
/// lifts it out of the content stream and answers with the dialect's tool-call
/// shape. Real grammar-constrained decoding lands with the model bindings; until
/// then this is a documented protocol rather than an implicit convention.
#[must_use]
pub fn detect_tool_call(text: &str) -> Option<ToolCall> {
    let start = text.find('{')?;
    let candidate = &text[start..];
    let value: Value = serde_json::from_str(candidate).ok()?;
    let name = value.get("tool")?.as_str()?.to_string();
    if name.is_empty() {
        return None;
    }
    let arguments = value.get("arguments").cloned().unwrap_or_else(|| json!({}));
    Some(ToolCall { name, arguments })
}

/// Renders a finished answer for a dialect.
#[must_use]
pub fn response(
    dialect: Dialect,
    model: &str,
    state: &StreamState,
    tool_call: Option<&ToolCall>,
    reason: &str,
    prompt_tokens: usize,
    generation: Option<&GenerationStats>,
) -> Value {
    let content = state.content.as_str();
    let reasoning = state.reasoning.as_str();
    let prompt_tokens = generation.map_or(prompt_tokens, |stats| stats.prompt_tokens);
    let completion_tokens = generation.map_or(state.completion_tokens.max(state.frames), |stats| {
        stats.completion_tokens
    });
    let mut value = match dialect {
        Dialect::OpenAi => {
            let mut message = json!({
                "role": "assistant",
                "content": if tool_call.is_some() { Value::Null } else { json!(content) },
            });
            if let Some(call) = tool_call {
                message["tool_calls"] = json!([{
                    "id": format!("call_{}", completion_tokens),
                    "type": "function",
                    "function": { "name": call.name, "arguments": call.arguments.to_string() }
                }]);
            }
            if !reasoning.is_empty() {
                message["reasoning_content"] = json!(reasoning);
            }
            json!({
                "id": "chatcmpl-oxide",
                "object": "chat.completion",
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": message,
                    "finish_reason": if tool_call.is_some() { "tool_calls" } else { reason }
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens
                }
            })
        }
        Dialect::Anthropic => {
            let mut blocks = Vec::new();
            if !reasoning.is_empty() {
                blocks.push(json!({"type": "thinking", "thinking": reasoning}));
            }
            if let Some(call) = tool_call {
                blocks.push(json!({
                    "type": "tool_use",
                    "id": "toolu_oxide",
                    "name": call.name,
                    "input": call.arguments
                }));
            } else {
                blocks.push(json!({"type": "text", "text": content}));
            }
            json!({
                "id": "msg_oxide",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": blocks,
                "stop_reason": if tool_call.is_some() {
                    "tool_use"
                } else if reason == "length" {
                    "max_tokens"
                } else {
                    "end_turn"
                },
                "usage": {"input_tokens": prompt_tokens, "output_tokens": completion_tokens}
            })
        }
        Dialect::Ollama => {
            let mut message = json!({"role": "assistant", "content": content});
            if !reasoning.is_empty() {
                message["thinking"] = json!(reasoning);
            }
            if let Some(call) = tool_call {
                message["tool_calls"] = json!([{
                    "function": { "name": call.name, "arguments": call.arguments }
                }]);
            }
            json!({
                "model": model,
                "created_at": "1970-01-01T00:00:00Z",
                "message": message,
                "done": true,
                "done_reason": reason,
                "prompt_eval_count": prompt_tokens,
                "eval_count": completion_tokens
            })
        }
    };
    if let Some(stats) = generation {
        // Ollama clients read their own duration fields before the extension block.
        if dialect == Dialect::Ollama {
            value["prompt_eval_duration"] = json!(stats.prefill.as_nanos() as u64);
            value["eval_duration"] = json!(stats.decode.as_nanos() as u64);
            value["total_duration"] = json!(stats.total.as_nanos() as u64);
        }
        value["oxide"] = stats.wire_json();
    }
    value
}

/// One SSE frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    /// Optional `event:` name.
    pub event: Option<String>,
    /// The `data:` payload.
    pub data: String,
}

/// Accumulates a stream so the terminal frame can report totals.
#[derive(Debug, Default)]
pub struct StreamState {
    /// Reasoning text emitted so far.
    pub reasoning: String,
    /// Content text emitted so far.
    pub content: String,
    /// Frames emitted.
    pub frames: usize,
    /// Tokens the model produced, which is what usage reports.
    pub completion_tokens: usize,
}

impl StreamState {
    /// A fresh state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Renders one chunk as a dialect frame.
#[must_use]
pub fn chunk_frame(
    dialect: Dialect,
    model: &str,
    section_reasoning: bool,
    text: &str,
    state: &mut StreamState,
) -> Frame {
    state.frames += 1;
    if section_reasoning {
        state.reasoning.push_str(text);
    } else {
        state.content.push_str(text);
    }
    match dialect {
        Dialect::OpenAi => {
            let mut delta =
                json!({"content": if section_reasoning { Value::Null } else { json!(text) }});
            if section_reasoning {
                delta["reasoning_content"] = json!(text);
            }
            let value = json!({
                "id": "chatcmpl-oxide",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": Value::Null}]
            });
            Frame {
                event: None,
                data: value.to_string(),
            }
        }
        Dialect::Anthropic => {
            let (event, value) = if section_reasoning {
                (
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "thinking_delta", "thinking": text}
                    }),
                )
            } else {
                (
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": 1,
                        "delta": {"type": "text_delta", "text": text}
                    }),
                )
            };
            Frame {
                event: Some(event.to_string()),
                data: value.to_string(),
            }
        }
        Dialect::Ollama => {
            let mut message =
                json!({"role": "assistant", "content": if section_reasoning { "" } else { text }});
            if section_reasoning {
                message["thinking"] = json!(text);
            }
            let value = json!({"model": model, "message": message, "done": false});
            Frame {
                event: None,
                data: value.to_string(),
            }
        }
    }
}

/// Renders the terminal frame.
#[must_use]
pub fn done_frame(
    dialect: Dialect,
    model: &str,
    reason: &str,
    tool_call: Option<&ToolCall>,
    prompt_tokens: usize,
    state: &StreamState,
    generation: Option<&GenerationStats>,
) -> Frame {
    let prompt_tokens = generation.map_or(prompt_tokens, |stats| stats.prompt_tokens);
    let completion_tokens = generation.map_or(state.frames.max(1), |stats| stats.completion_tokens);
    let (event, mut value) = match dialect {
        Dialect::OpenAi => {
            let choices = tool_call.map_or_else(
                || json!([{"index": 0, "delta": {}, "finish_reason": reason}]),
                |call| {
                    json!([{
                        "index": 0,
                        "delta": {"tool_calls": [{
                            "id": "call_oxide",
                            "type": "function",
                            "function": {"name": call.name, "arguments": call.arguments.to_string()}
                        }]},
                        "finish_reason": "tool_calls"
                    }])
                },
            );
            (
                None,
                json!({
                    "id": "chatcmpl-oxide",
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": choices,
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens
                    }
                }),
            )
        }
        Dialect::Anthropic => (
            Some("message_stop".to_string()),
            json!({
                "type": "message_stop",
                "usage": {"input_tokens": prompt_tokens, "output_tokens": completion_tokens}
            }),
        ),
        Dialect::Ollama => (
            None,
            json!({
                "model": model,
                "message": {"role": "assistant", "content": ""},
                "done": true,
                "done_reason": reason,
                "prompt_eval_count": prompt_tokens,
                "eval_count": completion_tokens
            }),
        ),
    };
    if let Some(stats) = generation {
        // The terminal frame is the only place streamed clients see timings.
        if dialect == Dialect::Ollama {
            value["prompt_eval_duration"] = json!(stats.prefill.as_nanos() as u64);
            value["eval_duration"] = json!(stats.decode.as_nanos() as u64);
            value["total_duration"] = json!(stats.total.as_nanos() as u64);
        }
        value["oxide"] = stats.wire_json();
    }
    Frame {
        event,
        data: value.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tool_call_is_lifted_out_of_the_content_stream() {
        let text = r#"I will look that up. {"tool": "weather", "arguments": {"city": "Oslo"}}"#;
        let call = detect_tool_call(text).expect("a tool call");
        assert_eq!(call.name, "weather");
        assert_eq!(call.arguments, json!({"city": "Oslo"}));
    }

    #[test]
    fn plain_json_is_not_a_tool_call() {
        assert!(detect_tool_call(r#"{"answer": 42}"#).is_none());
        assert!(detect_tool_call("no json here").is_none());
        assert!(detect_tool_call(r#"{"tool": ""}"#).is_none());
    }

    #[test]
    fn each_dialect_spells_a_tool_call_its_own_way() {
        let call = ToolCall {
            name: "weather".to_string(),
            arguments: json!({"city": "Oslo"}),
        };
        let mut state = StreamState::new();
        state.content.push_str("calling");
        state.completion_tokens = 3;

        let openai = response(Dialect::OpenAi, "m", &state, Some(&call), "stop", 5, None);
        assert_eq!(openai["choices"][0]["finish_reason"], "tool_calls");
        assert!(openai["choices"][0]["message"]["content"].is_null());
        assert_eq!(
            openai["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "weather"
        );

        let anthropic = response(
            Dialect::Anthropic,
            "m",
            &state,
            Some(&call),
            "stop",
            5,
            None,
        );
        assert_eq!(anthropic["stop_reason"], "tool_use");
        assert_eq!(anthropic["content"][0]["type"], "tool_use");
        assert_eq!(anthropic["content"][0]["input"]["city"], "Oslo");

        let ollama = response(Dialect::Ollama, "m", &state, Some(&call), "stop", 5, None);
        assert_eq!(
            ollama["message"]["tool_calls"][0]["function"]["name"],
            "weather"
        );
        assert_eq!(ollama["eval_count"], 3);
    }

    #[test]
    fn stats_ride_next_to_usage_and_never_inside_content() {
        let generation = GenerationStats {
            request_id: "1-000001".to_string(),
            session_id: "chat-a".to_string(),
            model: "m".to_string(),
            path: "reference".to_string(),
            prompt_tokens: 10,
            completion_tokens: 5,
            reasoning_tokens: 0,
            prefill: std::time::Duration::from_millis(100),
            decode: std::time::Duration::from_millis(50),
            ttft: std::time::Duration::from_millis(120),
            total: std::time::Duration::from_millis(200),
            finish_reason: "eos".to_string(),
            log_file: None,
        };
        let mut state = StreamState::new();
        state.content = "hello".to_string();
        let openai = response(
            Dialect::OpenAi,
            "m",
            &state,
            None,
            "stop",
            1,
            Some(&generation),
        );
        assert_eq!(openai["choices"][0]["message"]["content"], "hello");
        assert_eq!(openai["usage"]["completion_tokens"], 5);
        assert_eq!(openai["oxide"]["pp_tps"], 100.0);
        assert_eq!(openai["oxide"]["tg_tps"], 100.0);

        let ollama = response(
            Dialect::Ollama,
            "m",
            &state,
            None,
            "stop",
            1,
            Some(&generation),
        );
        assert_eq!(ollama["prompt_eval_duration"], 100_000_000u64);
        assert_eq!(ollama["eval_duration"], 50_000_000u64);
        assert_eq!(ollama["oxide"]["session_id"], "chat-a");

        let frame = done_frame(
            Dialect::OpenAi,
            "m",
            "stop",
            None,
            1,
            &state,
            Some(&generation),
        );
        let value: serde_json::Value = serde_json::from_str(&frame.data).unwrap();
        assert_eq!(value["choices"][0]["delta"], json!({}));
        assert_eq!(value["oxide"]["finish_reason"], "eos");
        assert_eq!(value["usage"]["prompt_tokens"], 10);
    }

    #[test]
    fn the_stop_field_accepts_one_sequence_or_many() {
        let one: ChatRequest = serde_json::from_str(r#"{"messages":[],"stop":"\n"}"#).unwrap();
        assert_eq!(one.stop.expect("stop").sequences(), vec!["\n".to_string()]);
        let many: ChatRequest =
            serde_json::from_str(r#"{"messages":[],"stop":["a","b"]}"#).unwrap();
        assert_eq!(many.stop.expect("stop").sequences(), vec!["a", "b"]);
    }
}
