use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Runtime discovery file written by a serving process.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeInfo {
    #[serde(default)]
    pub pid: u32,
    #[serde(default)]
    pub port: u16,
    #[serde(default)]
    pub bind: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub started_at: u64,
    #[serde(default)]
    pub protocol: u32,
}

impl RuntimeInfo {
    /// Builds a discovery record for the current process.
    #[must_use]
    pub fn for_current_process(port: u16, bind: impl Into<String>, model: Option<String>) -> Self {
        let started_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |duration| duration.as_secs());
        Self {
            pid: std::process::id(),
            port,
            bind: bind.into(),
            model,
            started_at,
            protocol: 1,
        }
    }
}

/// Live model metadata from `/oxide/v1/meta`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Meta {
    #[serde(default)]
    pub protocol: u32,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub phase: String,
    #[serde(default)]
    pub model: Option<ActiveModel>,
    #[serde(default)]
    pub active_model: Option<ActiveModel>,
    #[serde(default)]
    pub engine: Option<EngineInfo>,
    #[serde(default)]
    pub loading: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub port: u16,
    #[serde(default)]
    pub bind: String,
    #[serde(default)]
    pub uptime_ms: u64,
    #[serde(default)]
    pub capabilities: Capabilities,
    #[serde(default)]
    pub endpoints: BTreeMap<String, String>,
}

impl Meta {
    /// Whether the server reports a ready model.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.status == "ready" || self.phase == "ready"
    }

    /// The active model, whichever alias the server populated.
    #[must_use]
    pub fn active(&self) -> Option<&ActiveModel> {
        self.model.as_ref().or(self.active_model.as_ref())
    }
}

/// Metadata for the active model.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ActiveModel {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub template: String,
    #[serde(default)]
    pub context: usize,
    #[serde(default)]
    pub reference: bool,
    #[serde(default)]
    pub reasoning: bool,
    #[serde(default)]
    pub reasoning_supported: bool,
    #[serde(default)]
    pub draft: Option<String>,
    #[serde(default)]
    pub lora: Option<String>,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub path_id: String,
    #[serde(default)]
    pub capacity: usize,
    #[serde(default)]
    pub max_context: usize,
}

/// Engine status block in metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct EngineInfo {
    #[serde(default)]
    pub path_id: String,
    #[serde(default)]
    pub capacity: usize,
    #[serde(default)]
    pub slots: usize,
    #[serde(default)]
    pub reference: bool,
}

/// Server capability flags.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Capabilities {
    #[serde(default)]
    pub stateless_completion: bool,
    #[serde(default)]
    pub streaming: bool,
    #[serde(default)]
    pub switching: bool,
    #[serde(default)]
    pub reasoning_levels: Vec<String>,
    #[serde(default)]
    pub reasoning_default: Option<String>,
    #[serde(default)]
    pub thinking: Option<String>,
    #[serde(default)]
    pub auth: bool,
    #[serde(default)]
    pub openai: bool,
    #[serde(default)]
    pub anthropic: bool,
    #[serde(default)]
    pub ollama: bool,
}

/// Model reference returned after a load request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct LoadedModelInfo {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub path: String,
}

/// Request body for `POST /oxide/v1/models/load`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct LoadRequest {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<String>,
}

impl LoadRequest {
    /// Builds a load request for a model query and optional adapters.
    #[must_use]
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            draft: None,
            lora: None,
        }
    }
}

/// Response from `POST /oxide/v1/models/load`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadResult {
    #[serde(flatten)]
    pub meta: Meta,
    #[serde(default)]
    pub loaded: Option<LoadedModelInfo>,
}

impl std::ops::Deref for LoadResult {
    type Target = Meta;

    fn deref(&self) -> &Self::Target {
        &self.meta
    }
}

/// One catalog entry from `/oxide/v1/models`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ModelInfo {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub repo_id: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub available: bool,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub active_model_name: Option<String>,
}

/// Response from `GET /oxide/v1/models`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ModelsResponse {
    #[serde(default)]
    pub models: Vec<ModelInfo>,
    #[serde(default)]
    pub active: Option<String>,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub loading: Option<String>,
}

/// Response from `GET /oxide/v1/usage`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Usage {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub busy: u64,
    #[serde(default)]
    pub last: Option<UsageSnapshot>,
    #[serde(default)]
    pub usage: Option<UsageSnapshot>,
    #[serde(default)]
    pub totals: UsageTotals,
    #[serde(default)]
    pub memory: MemoryUsage,
    #[serde(default)]
    pub live: LiveUsage,
    #[serde(default)]
    pub counters: UsageCounters,
}

/// One completed request timing snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct UsageSnapshot {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub prefill_ms: f64,
    #[serde(default)]
    pub ttft_ms: f64,
    #[serde(default)]
    pub decode_ms: f64,
    #[serde(default)]
    pub total_ms: f64,
    #[serde(default)]
    pub pp_tps: f64,
    #[serde(default)]
    pub tg_tps: f64,
    #[serde(default)]
    pub finish_reason: String,
}

/// Accumulated request totals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct UsageTotals {
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub prefill_ms: f64,
    #[serde(default)]
    pub ttft_ms: f64,
    #[serde(default)]
    pub decode_ms: f64,
    #[serde(default)]
    pub total_ms: f64,
}

/// Live memory figures sampled by the server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct MemoryUsage {
    #[serde(default)]
    pub ram_bytes: u64,
    #[serde(default)]
    pub metal_bytes: u64,
    #[serde(default)]
    pub sampled_at_ms: u64,
}

/// Live request and memory block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct LiveUsage {
    #[serde(default)]
    pub active_requests: u64,
    #[serde(default)]
    pub ram_bytes: u64,
    #[serde(default)]
    pub metal_bytes: u64,
}

/// Engine counters included in usage payloads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct UsageCounters {
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub refused: u64,
    #[serde(default)]
    pub tokens: u64,
    #[serde(default)]
    pub cache_hits: u64,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub prefill_nanos: u64,
    #[serde(default)]
    pub decode_nanos: u64,
}

/// One conversation message for stateless completion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    /// Builds a message with an explicit role.
    #[must_use]
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }

    /// Builds a user message.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    /// Builds an assistant message.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }

    /// Builds a system message.
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }
}

/// Request body for `POST /oxide/v1/complete`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CompletionRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default)]
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think: Option<bool>,
}

impl CompletionRequest {
    /// Builds a completion request from a message list.
    #[must_use]
    pub fn new(messages: Vec<Message>) -> Self {
        Self {
            messages,
            ..Self::default()
        }
    }

    /// Builds a single user-turn request.
    #[must_use]
    pub fn user(text: impl Into<String>) -> Self {
        Self::new(vec![Message::user(text)])
    }

    /// Sets the advisory model name.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Sets the out-of-band system prompt.
    #[must_use]
    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.system = Some(system.into());
        self
    }

    /// Sets the token cap.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Sets the stream flag.
    #[must_use]
    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = Some(stream);
        self
    }

    /// Sets the sampling temperature.
    #[must_use]
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Sets the nucleus sampling threshold.
    #[must_use]
    pub fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// Sets stop sequences.
    #[must_use]
    pub fn with_stop(mut self, stop: Vec<String>) -> Self {
        self.stop = Some(stop);
        self
    }

    /// Sets the reasoning effort label.
    #[must_use]
    pub fn with_reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    /// Sets the structured reasoning selector.
    #[must_use]
    pub fn with_reasoning(mut self, reasoning: serde_json::Value) -> Self {
        self.reasoning = Some(reasoning);
        self
    }

    /// Sets the request thinking mode (`on`, `off`, `auto`).
    #[must_use]
    pub fn with_thinking(mut self, thinking: impl Into<String>) -> Self {
        self.thinking = Some(thinking.into());
        self
    }

    /// Sets the legacy boolean thinking flag.
    #[must_use]
    pub fn with_think(mut self, think: bool) -> Self {
        self.think = Some(think);
        self
    }
}

/// Token and timing usage returned with a completion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CompletionUsage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pp_tps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tg_tps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oxide: Option<serde_json::Value>,
}

/// Terminal payload from a `done` SSE event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CompletionDone {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub finish_reason: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub usage: CompletionUsage,
}

/// Event emitted while streaming a completion.
#[derive(Debug, Clone, PartialEq)]
pub enum CompletionEvent {
    /// Reasoning text delta.
    Reasoning(String),
    /// Visible content text delta.
    Content(String),
    /// Final usage snapshot.
    Usage(CompletionUsage),
    /// Terminal completion metadata.
    Done(CompletionDone),
}

/// Collected or non-streamed completion result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CompletionResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub reasoning: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub finish_reason: String,
    #[serde(default, alias = "done")]
    pub reason: String,
    #[serde(default)]
    pub usage: CompletionUsage,
}
