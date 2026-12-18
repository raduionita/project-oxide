use serde::{Deserialize, Serialize};

use crate::util::{fresh_id, now_ms};

/// Current on-disk chat schema version.
pub const CHAT_VERSION: u32 = 1;
/// Title used before the first user message arrives.
pub const NEW_CHAT_TITLE: &str = "New chat";
/// Default reasoning level stored on new chats and in settings.
pub const DEFAULT_REASONING: &str = "high";
const MAX_TITLE_CHARS: usize = 60;

/// Who authored a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

/// Completion state of a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageState {
    #[default]
    Complete,
    Streaming,
    Interrupted,
    Error,
}

/// Generation metrics attached to an assistant message.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub pp_tps: Option<f64>,
    #[serde(default)]
    pub ttft_ms: Option<f64>,
    #[serde(default)]
    pub tg_tps: Option<f64>,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub ram_bytes: Option<u64>,
}

/// One transcript turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub id: String,
    pub role: Role,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub reasoning: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub created_at: i64,
    #[serde(default)]
    pub updated_at: i64,
    #[serde(default)]
    pub usage: Option<Usage>,
    #[serde(default)]
    pub state: MessageState,
    #[serde(default)]
    pub error: Option<String>,
}

impl Message {
    /// Builds a completed user message with fresh identifiers and timestamps.
    pub fn user(content: impl Into<String>) -> Self {
        let now = now_ms();
        Self {
            id: fresh_id("msg"),
            role: Role::User,
            content: content.into(),
            reasoning: String::new(),
            model: None,
            reasoning_effort: None,
            created_at: now,
            updated_at: now,
            usage: None,
            state: MessageState::Complete,
            error: None,
        }
    }

    /// Builds a streaming assistant message ready for deltas.
    pub fn assistant(model: Option<String>, reasoning_effort: Option<String>) -> Self {
        let now = now_ms();
        Self {
            id: fresh_id("msg"),
            role: Role::Assistant,
            content: String::new(),
            reasoning: String::new(),
            model,
            reasoning_effort,
            created_at: now,
            updated_at: now,
            usage: None,
            state: MessageState::Streaming,
            error: None,
        }
    }
}

/// Versioned chat document stored as `<id>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Chat {
    pub version: u32,
    pub id: String,
    #[serde(default = "default_title")]
    pub title: String,
    #[serde(default)]
    pub created_at: i64,
    #[serde(default)]
    pub updated_at: i64,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_reasoning")]
    pub reasoning: String,
    #[serde(default)]
    pub messages: Vec<Message>,
    #[serde(default)]
    pub revision: u64,
}

fn default_title() -> String {
    NEW_CHAT_TITLE.to_string()
}

fn default_reasoning() -> String {
    DEFAULT_REASONING.to_string()
}

impl Chat {
    /// Creates an empty chat at revision zero, ready to be saved.
    pub fn new(model: Option<&str>) -> Self {
        let now = now_ms();
        Self {
            version: CHAT_VERSION,
            id: fresh_id("chat"),
            title: NEW_CHAT_TITLE.to_string(),
            created_at: now,
            updated_at: now,
            model: model.map(str::to_owned),
            reasoning: DEFAULT_REASONING.to_string(),
            messages: Vec::new(),
            revision: 0,
        }
    }

    /// Returns true when any message is still marked as streaming.
    pub fn is_streaming(&self) -> bool {
        self.messages
            .iter()
            .any(|message| message.state == MessageState::Streaming)
    }
}

/// Compact chat row stored in the recent index and returned by listings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatSummary {
    pub id: String,
    pub title: String,
    pub updated_at: i64,
    pub model: Option<String>,
    pub message_count: usize,
}

impl ChatSummary {
    pub fn from_chat(chat: &Chat) -> Self {
        Self {
            id: chat.id.clone(),
            title: chat.title.clone(),
            updated_at: chat.updated_at,
            model: chat.model.clone(),
            message_count: chat.messages.len(),
        }
    }
}

/// Non-fatal scan warning for a skipped file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatWarning {
    pub file: String,
    pub message: String,
}

/// Recent listing with skipped-file warnings.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Recent {
    pub chats: Vec<ChatSummary>,
    pub warnings: Vec<ChatWarning>,
}

/// Report returned by recovering interrupted chats.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Recovery {
    pub chats: Vec<String>,
    pub messages_interrupted: usize,
    pub warnings: Vec<ChatWarning>,
}

/// Incremental assistant output for a streaming checkpoint.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AssistantDelta<'a> {
    pub reasoning: &'a str,
    pub content: &'a str,
}

impl<'a> AssistantDelta<'a> {
    pub const fn new(reasoning: &'a str, content: &'a str) -> Self {
        Self { reasoning, content }
    }

    pub const fn content(content: &'a str) -> Self {
        Self {
            reasoning: "",
            content,
        }
    }

    pub const fn reasoning(reasoning: &'a str) -> Self {
        Self {
            reasoning,
            content: "",
        }
    }
}

/// Builds a chat title from text by collapsing whitespace and capping length.
pub fn derive_title(text: &str) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return NEW_CHAT_TITLE.to_string();
    }
    let truncated = collapsed.chars().take(MAX_TITLE_CHARS).collect::<String>();
    let title = truncated.trim_end();
    if title.is_empty() {
        NEW_CHAT_TITLE.to_string()
    } else {
        title.to_string()
    }
}
