//! Pure terminal UI state and key handling.
//!
//! The state model owns no terminal, network client or clock. Network and
//! storage side effects are expressed as [`Action`] values and event methods so
//! the interactive loop and headless tests drive the same code.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use oxide_chats::{Chat, ChatSummary, Message, MessageState, Role, Usage as ChatUsage};
use oxide_client::{
    CompletionRequest, CompletionResult, CompletionUsage, Message as ClientMessage, Meta,
    ModelsResponse, Usage as ServerUsage,
};

use crate::tui::layout;
use crate::tui::transcript::{Row, RowKind, Transcript, sanitize_text};

/// Default port for discovery and spawning.
pub const DEFAULT_SERVER_PORT: u16 = 1234;

/// Streaming delta kind from the completion stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaKind {
    /// Reasoning text.
    Reasoning,
    /// Visible answer text.
    Content,
}

/// Reasoning effort selector levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReasoningLevel {
    /// Reasoning disabled.
    Off,
    /// Short reasoning budget.
    Low,
    /// Moderate reasoning budget.
    Medium,
    /// Full reasoning budget.
    #[default]
    High,
    /// Extra-high reasoning budget.
    XHigh,
    /// Maximum budget bounded by the request limit.
    Max,
}

impl ReasoningLevel {
    /// All selector levels in order.
    pub const ALL: [Self; 6] = [
        Self::Off,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Max,
    ];

    /// Display label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "None",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::XHigh => "XHigh",
            Self::Max => "Max",
        }
    }

    /// Wire label sent as `reasoning_effort`.
    #[must_use]
    pub fn wire(self) -> &'static str {
        match self {
            Self::Off => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    /// Parses a saved settings or wire label.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" => Some(Self::Off),
            "low" | "minimal" => Some(Self::Low),
            "medium" | "med" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" | "x-high" | "extra-high" => Some(Self::XHigh),
            "max" => Some(Self::Max),
            _ => None,
        }
    }

    /// Index in the selector list.
    #[must_use]
    pub fn index(self) -> usize {
        match self {
            Self::Off => 0,
            Self::Low => 1,
            Self::Medium => 2,
            Self::High => 3,
            Self::XHigh => 4,
            Self::Max => 5,
        }
    }

    /// Level for a selector cursor position.
    #[must_use]
    pub fn from_index(index: usize) -> Self {
        Self::ALL.get(index).copied().unwrap_or(Self::High)
    }
}

/// Connection state shown in the header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkState {
    /// Startup connection attempt.
    Connecting,
    /// Server answered the latest check.
    Online,
    /// Server is unreachable and the backend is reconnecting.
    Reconnecting {
        /// Last transport error.
        detail: String,
    },
}

impl LinkState {
    /// Whether the server is reported online.
    #[must_use]
    pub fn is_online(&self) -> bool {
        matches!(self, Self::Online)
    }

    /// Short status label.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Connecting => "connecting",
            Self::Online => "online",
            Self::Reconnecting { .. } => "server lost",
        }
    }
}

/// Severity of a notice line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoticeKind {
    /// Neutral information.
    Info,
    /// Successful action.
    Success,
    /// Non-fatal warning.
    Warning,
    /// Error needing attention.
    Danger,
}

/// One status notice shown under the header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Notice {
    /// Severity.
    pub kind: NoticeKind,
    /// Message text.
    pub text: String,
}

/// State of one model row in the selector panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelBadge {
    /// Currently loaded model.
    Active,
    /// Model load in progress.
    Loading,
    /// Server has active requests.
    Busy,
    /// Server model is pinned by adapters.
    Pinned,
    /// Model files are not available.
    Unavailable,
}

impl ModelBadge {
    /// Lowercase label used in the selector.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Loading => "loading",
            Self::Busy => "busy",
            Self::Pinned => "pinned",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Derived model row for the selector panel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRow {
    /// Model id used for load requests.
    pub id: String,
    /// Display name.
    pub name: String,
    /// State badges.
    pub badges: Vec<ModelBadge>,
    /// Whether selecting this row is blocked locally.
    pub unavailable: bool,
    /// Whether this row is active.
    pub active: bool,
    /// Whether this row is loading.
    pub loading: bool,
}

/// Model selector panel state.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelSelector {
    /// Whether the panel is open.
    pub open: bool,
    /// Selected row index.
    pub cursor: usize,
    /// Last local selection error.
    pub error: Option<String>,
}

impl ModelSelector {
    fn close(&mut self) {
        self.open = false;
    }
}

/// Reasoning selector panel state.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReasoningSelector {
    /// Whether the panel is open.
    pub open: bool,
    /// Selected row index.
    pub cursor: usize,
}

impl ReasoningSelector {
    fn close(&mut self) {
        self.open = false;
    }
}

/// Usage and timing values shown in the usage panel.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UsagePanel {
    /// Prefill throughput in tokens per second.
    pub pp_tps: Option<f64>,
    /// Time to first token in milliseconds.
    pub ttft_ms: Option<f64>,
    /// Decode throughput in tokens per second.
    pub tg_tps: Option<f64>,
    /// Live process resident memory in bytes.
    pub ram_bytes: Option<u64>,
    /// Live Metal allocation in bytes.
    pub metal_bytes: Option<u64>,
    /// Active requests reported by the server.
    pub busy: u64,
    /// Active model name from usage.
    pub model: Option<String>,
    /// Completed request count.
    pub requests: u64,
    /// Prompt tokens in the last request.
    pub prompt_tokens: u64,
    /// Completion tokens in the last request.
    pub completion_tokens: u64,
}

impl UsagePanel {
    /// Applies a `/oxide/v1/usage` snapshot.
    pub fn apply_server(&mut self, usage: &ServerUsage) {
        if let Some(snapshot) = usage.last.as_ref().or(usage.usage.as_ref()) {
            if snapshot.pp_tps > 0.0 {
                self.pp_tps = Some(snapshot.pp_tps);
            }
            if snapshot.ttft_ms > 0.0 {
                self.ttft_ms = Some(snapshot.ttft_ms);
            }
            if snapshot.tg_tps > 0.0 {
                self.tg_tps = Some(snapshot.tg_tps);
            }
            self.prompt_tokens = snapshot.prompt_tokens;
            self.completion_tokens = snapshot.completion_tokens;
        }
        let ram = usage.live.ram_bytes.max(usage.memory.ram_bytes);
        if ram > 0 {
            self.ram_bytes = Some(ram);
        }
        let metal = usage.live.metal_bytes.max(usage.memory.metal_bytes);
        if metal > 0 {
            self.metal_bytes = Some(metal);
        }
        self.busy = usage.live.active_requests.max(usage.busy);
        if usage.model.is_some() {
            self.model.clone_from(&usage.model);
        }
        self.requests = usage.totals.requests;
    }

    /// Applies the timing payload from a finished completion.
    pub fn apply_completion(&mut self, usage: &CompletionUsage) {
        if let Some(pp) = usage.pp_tps.filter(|value| *value > 0.0) {
            self.pp_tps = Some(pp);
        }
        if let Some(ttft) = usage.ttft_ms.filter(|value| *value > 0.0) {
            self.ttft_ms = Some(ttft);
        }
        if let Some(tg) = usage.tg_tps.filter(|value| *value > 0.0) {
            self.tg_tps = Some(tg);
        }
        if usage.prompt_tokens > 0 {
            self.prompt_tokens = usage.prompt_tokens;
        }
        if usage.completion_tokens > 0 {
            self.completion_tokens = usage.completion_tokens;
        }
    }
}

/// Multiline prompt editor with a byte cursor.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Composer {
    text: String,
    cursor: usize,
}

impl Composer {
    /// Current text.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Cursor byte offset, always on a character boundary.
    #[must_use]
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Whether the editor has no text.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// Inserts one printable character or newline.
    pub fn insert_char(&mut self, ch: char) {
        if ch == '\n' {
            self.insert_newline();
        } else if !ch.is_control() {
            self.text.insert(self.cursor, ch);
            self.cursor += ch.len_utf8();
        }
    }

    /// Inserts a newline at the cursor.
    pub fn insert_newline(&mut self) {
        self.text.insert(self.cursor, '\n');
        self.cursor += 1;
    }

    /// Inserts a string, stripping control bytes except newlines.
    pub fn insert_str(&mut self, text: &str) {
        for ch in sanitize_text(text).chars() {
            self.insert_char(ch);
        }
    }

    /// Removes the character before the cursor.
    pub fn backspace(&mut self) {
        if let Some(previous) = self.text[..self.cursor].chars().next_back() {
            self.cursor -= previous.len_utf8();
            self.text.remove(self.cursor);
        }
    }

    /// Removes the character after the cursor.
    pub fn delete(&mut self) {
        if self.text[self.cursor..].chars().next().is_some() {
            self.text.remove(self.cursor);
        }
    }

    /// Moves the cursor one character left.
    pub fn move_left(&mut self) {
        if let Some(previous) = self.text[..self.cursor].chars().next_back() {
            self.cursor -= previous.len_utf8();
        }
    }

    /// Moves the cursor one character right.
    pub fn move_right(&mut self) {
        if let Some(next) = self.text[self.cursor..].chars().next() {
            self.cursor += next.len_utf8();
        }
    }

    /// Moves the cursor to the start of the current logical line.
    pub fn move_home(&mut self) {
        self.cursor = self.text[..self.cursor]
            .rfind('\n')
            .map_or(0, |index| index + 1);
    }

    /// Moves the cursor to the end of the current logical line.
    pub fn move_end(&mut self) {
        self.cursor = self.text[self.cursor..]
            .find('\n')
            .map_or(self.text.len(), |index| self.cursor + index);
    }

    /// Takes the text, leaving the editor empty.
    pub fn take(&mut self) -> String {
        self.cursor = 0;
        std::mem::take(&mut self.text)
    }

    /// Replaces the text and places the cursor at the end.
    pub fn set_text(&mut self, text: impl Into<String>) {
        self.text = sanitize_text(&text.into());
        self.cursor = self.text.len();
    }

    /// Clears the editor.
    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
    }
}

/// A running completion request tied to one chat message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunningTurn {
    /// UI request identifier.
    pub request_id: u64,
    /// Stored chat id.
    pub chat_id: String,
    /// Assistant message id receiving deltas.
    pub message_id: String,
}

/// Result of finishing a streaming assistant message.
#[derive(Debug, Clone, PartialEq)]
pub struct TurnEnd {
    /// Stored chat id.
    pub chat_id: String,
    /// Assistant message id.
    pub message_id: String,
    /// Final usage, when available.
    pub usage: Option<ChatUsage>,
    /// Final message state.
    pub state: MessageState,
    /// Error label, when available.
    pub error: Option<String>,
}

/// Actions requested by key handling for the interactive loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// No side effect.
    None,
    /// Quit the terminal app.
    Quit,
    /// Cancel the active completion.
    Cancel,
    /// Start a lazy new chat.
    NewChat,
    /// Load and continue a stored chat.
    OpenChat(String),
    /// Persist and send the prompt text.
    Submit(String),
    /// Request a model load.
    LoadModel(String),
    /// Persist updated preferences.
    SaveSettings,
}

/// Complete UI state for one terminal frame.
#[derive(Debug)]
pub struct AppState {
    /// Last known terminal width.
    pub layout_width: u16,
    /// Last known terminal height.
    pub layout_height: u16,
    /// Cached wrapped transcript rows.
    pub transcript: Transcript,
    /// Active chat messages in display order.
    pub messages: Vec<Message>,
    /// Stored id of the active chat, absent for an unsaved new chat.
    pub active_chat_id: Option<String>,
    /// Title of the active chat.
    pub active_title: String,
    /// Recent chats, newest first.
    pub sessions: Vec<ChatSummary>,
    /// Selected session row.
    pub session_cursor: usize,
    /// Whether reasoning blocks are expanded.
    pub reasoning_visible: bool,
    /// Preferred reasoning level.
    pub reasoning_level: ReasoningLevel,
    /// Whether the user selected a reasoning level this session.
    pub reasoning_touched: bool,
    /// Whether the active model supports reasoning selection.
    pub reasoning_supported: bool,
    /// Model selector panel state.
    pub model_selector: ModelSelector,
    /// Reasoning selector panel state.
    pub reasoning_selector: ReasoningSelector,
    /// Latest model catalog.
    pub models: Option<ModelsResponse>,
    /// Last model catalog error.
    pub models_error: Option<String>,
    /// Model currently loading, if any.
    pub loading_model: Option<String>,
    /// Latest server metadata.
    pub meta: Option<Meta>,
    /// Connection state.
    pub link: LinkState,
    /// Connected server URL.
    pub server_url: String,
    /// Whether this frontend owns the server process.
    pub server_owned: bool,
    /// Usage panel values.
    pub usage: UsagePanel,
    /// Prompt editor.
    pub composer: Composer,
    /// Rows scrolled back from the tail; zero follows new output.
    pub scroll_back: usize,
    /// Active streaming turn.
    pub running: Option<RunningTurn>,
    /// Latest status notice.
    pub notice: Option<Notice>,
    /// Warnings from skipped chat files.
    pub scan_warnings: Vec<String>,
}

impl Default for AppState {
    fn default() -> Self {
        let metrics = layout::compute(100, 30);
        Self {
            layout_width: 100,
            layout_height: 30,
            transcript: Transcript::new(metrics.transcript_text_width),
            messages: Vec::new(),
            active_chat_id: None,
            active_title: "New chat".into(),
            sessions: Vec::new(),
            session_cursor: 0,
            reasoning_visible: true,
            reasoning_level: ReasoningLevel::High,
            reasoning_touched: false,
            reasoning_supported: false,
            model_selector: ModelSelector::default(),
            reasoning_selector: ReasoningSelector::default(),
            models: None,
            models_error: None,
            loading_model: None,
            meta: None,
            link: LinkState::Connecting,
            server_url: String::new(),
            server_owned: false,
            usage: UsagePanel::default(),
            composer: Composer::default(),
            scroll_back: 0,
            running: None,
            notice: None,
            scan_warnings: Vec::new(),
        }
    }
}

impl AppState {
    /// Builds empty state at the default viewport.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Updates viewport geometry, rewrapping and clamping scroll when needed.
    pub fn resize(&mut self, width: u16, height: u16) {
        let old_view = self.view_rows();
        let old_len = self.transcript.len();
        let old_max = old_len.saturating_sub(old_view);
        let old_back = self.scroll_back.min(old_max);
        let wrap = layout::compute(width, height).transcript_text_width;
        let wrap_changed = wrap != self.transcript.width();
        self.layout_width = width;
        self.layout_height = height;
        if wrap_changed {
            self.transcript
                .rebuild(&self.messages, self.reasoning_visible, wrap);
            let new_max = self.max_scroll();
            if old_max > 0 && old_back > 0 {
                let scaled =
                    (old_back as u128 * new_max as u128 + old_max as u128 / 2) / old_max as u128;
                self.scroll_back = usize::try_from(scaled).unwrap_or(new_max).min(new_max);
            } else {
                self.scroll_back = 0;
            }
        } else {
            self.scroll_back = old_back;
        }
        self.clamp_scroll();
    }

    /// Text wrap width for the current layout.
    #[must_use]
    pub fn transcript_text_width(&self) -> usize {
        layout::compute(self.layout_width, self.layout_height).transcript_text_width
    }

    /// Number of transcript rows visible in the current layout.
    #[must_use]
    pub fn view_rows(&self) -> usize {
        layout::compute(self.layout_width, self.layout_height).transcript_view_rows
    }

    /// Maximum scrollback in rows.
    #[must_use]
    pub fn max_scroll(&self) -> usize {
        self.transcript.len().saturating_sub(self.view_rows())
    }

    /// Rows to draw for the current scroll offset.
    #[must_use]
    pub fn visible_rows(&self) -> &[Row] {
        self.transcript.viewport(self.view_rows(), self.scroll_back)
    }

    fn clamp_scroll(&mut self) {
        self.scroll_back = self.scroll_back.min(self.max_scroll());
    }

    /// Scrolls toward older rows.
    pub fn scroll_up(&mut self, rows: usize) {
        self.scroll_back = self.scroll_back.saturating_add(rows).min(self.max_scroll());
    }

    /// Scrolls toward the tail; zero resumes follow mode.
    pub fn scroll_down(&mut self, rows: usize) {
        self.scroll_back = self.scroll_back.saturating_sub(rows);
    }

    /// Scrolls one page toward older rows.
    pub fn page_up(&mut self) {
        let step = self.view_rows().saturating_sub(1).max(1);
        self.scroll_up(step);
    }

    /// Scrolls one page toward the tail.
    pub fn page_down(&mut self) {
        let step = self.view_rows().saturating_sub(1).max(1);
        self.scroll_down(step);
    }

    /// Resumes following the tail.
    pub fn follow_tail(&mut self) {
        self.scroll_back = 0;
    }

    fn sort_sessions(sessions: &mut [ChatSummary]) {
        sessions.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| b.id.cmp(&a.id))
        });
    }

    /// Replaces the session list, ordering recent first.
    pub fn set_sessions(&mut self, mut sessions: Vec<ChatSummary>) {
        Self::sort_sessions(&mut sessions);
        self.sessions = sessions;
        if let Some(active) = self.active_chat_id.as_deref() {
            if let Some(index) = self.sessions.iter().position(|chat| chat.id == active) {
                self.session_cursor = index;
                return;
            }
        }
        self.session_cursor = self
            .session_cursor
            .min(self.sessions.len().saturating_sub(1));
    }

    /// Inserts or updates one recent-chat summary.
    pub fn upsert_session(&mut self, summary: ChatSummary) {
        self.sessions.retain(|chat| chat.id != summary.id);
        self.sessions.push(summary);
        Self::sort_sessions(&mut self.sessions);
        if let Some(active) = self.active_chat_id.as_deref() {
            if let Some(index) = self.sessions.iter().position(|chat| chat.id == active) {
                self.session_cursor = index;
            }
        }
    }

    /// Loads a stored chat into the active view.
    pub fn load_chat(&mut self, chat: Chat) {
        self.active_chat_id = Some(chat.id.clone());
        self.active_title = chat.title;
        self.messages = chat.messages;
        self.running = None;
        self.composer.clear();
        self.model_selector.close();
        self.reasoning_selector.close();
        self.scroll_back = 0;
        let wrap = self.transcript_text_width();
        self.transcript
            .rebuild(&self.messages, self.reasoning_visible, wrap);
        if let Some(index) = self.sessions.iter().position(|item| item.id == chat.id) {
            self.session_cursor = index;
        }
    }

    /// Clears the active view for a lazy new chat.
    pub fn start_new_chat(&mut self) {
        self.active_chat_id = None;
        self.active_title = "New chat".into();
        self.messages.clear();
        self.transcript.clear();
        self.running = None;
        self.composer.clear();
        self.model_selector.close();
        self.reasoning_selector.close();
        self.scroll_back = 0;
        self.notice = None;
        self.reasoning_selector.open = false;
    }

    /// Adds a persisted user/assistant turn and enters streaming mode.
    #[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
    pub fn begin_turn(
        &mut self,
        chat_id: String,
        title: String,
        model: Option<String>,
        user: Message,
        assistant: Message,
        request_id: u64,
    ) {
        self.active_chat_id = Some(chat_id.clone());
        self.active_title.clone_from(&title);
        self.messages.push(user.clone());
        self.messages.push(assistant.clone());
        self.transcript.append_block(RowKind::User, &user.content);
        self.transcript.begin_stream(&assistant.id);
        self.scroll_back = 0;
        self.running = Some(RunningTurn {
            request_id,
            chat_id: chat_id.clone(),
            message_id: assistant.id.clone(),
        });
        self.notice = None;
        self.model_selector.close();
        self.reasoning_selector.close();
        let updated_at = user.created_at.max(assistant.created_at);
        let existing_model = self
            .sessions
            .iter()
            .find(|chat| chat.id == chat_id)
            .and_then(|chat| chat.model.clone());
        let summary = ChatSummary {
            id: chat_id,
            title,
            updated_at,
            model: model.or(existing_model),
            message_count: self.messages.len(),
        };
        self.upsert_session(summary);
    }

    /// Restores draft text after a failed local submit.
    pub fn restore_draft(&mut self, text: String) {
        self.composer.set_text(text);
    }

    /// Sets a notice line.
    pub fn set_notice(&mut self, kind: NoticeKind, text: impl Into<String>) {
        self.notice = Some(Notice {
            kind,
            text: text.into(),
        });
    }

    /// Applies server metadata and capability flags.
    pub fn apply_meta(&mut self, meta: Meta) {
        self.reasoning_supported = meta
            .active()
            .is_some_and(|model| model.reasoning_supported || model.reasoning);
        if !self.reasoning_touched && self.reasoning_level == ReasoningLevel::High {
            if let Some(default) = meta
                .capabilities
                .reasoning_default
                .as_deref()
                .and_then(ReasoningLevel::parse)
            {
                self.reasoning_level = default;
            }
        }
        if let Some(loading) = meta.loading.as_deref().filter(|text| !text.is_empty()) {
            self.loading_model = Some(loading.to_owned());
        } else if meta.is_ready() || meta.status == "error" {
            self.loading_model = None;
        }
        self.meta = Some(meta);
    }

    /// Applies the model catalog.
    pub fn set_models(&mut self, models: ModelsResponse) {
        if let Some(loading) = models.loading.clone().filter(|text| !text.is_empty()) {
            self.loading_model = Some(loading);
        }
        self.models_error = None;
        self.models = Some(models);
        let rows = self.model_rows().len();
        self.model_selector.cursor = self.model_selector.cursor.min(rows.saturating_sub(1));
    }

    /// Records a model catalog fetch error.
    pub fn set_models_error(&mut self, message: impl Into<String>) {
        self.models_error = Some(message.into());
    }

    /// Applies live server usage.
    pub fn apply_usage(&mut self, usage: &ServerUsage) {
        self.usage.apply_server(usage);
    }

    /// Updates the connection state.
    pub fn set_link(&mut self, link: LinkState) {
        self.link = link;
    }

    /// Marks a model as loading locally.
    pub fn set_model_loading(&mut self, model: &str) {
        self.loading_model = Some(model.to_owned());
        self.model_selector.error = None;
        self.set_notice(NoticeKind::Info, format!("loading model {model}"));
    }

    /// Applies a successful model load response.
    pub fn apply_model_loaded(&mut self, model: &str, meta: Meta) {
        self.loading_model = None;
        self.model_selector.error = None;
        self.apply_meta(meta);
        self.set_notice(NoticeKind::Success, format!("loaded model {model}"));
    }

    /// Applies a failed model load response.
    pub fn apply_model_failed(&mut self, model: &str, message: &str) {
        self.loading_model = None;
        self.model_selector.error = Some(message.to_owned());
        self.set_notice(
            NoticeKind::Danger,
            format!("could not load {model}: {message}"),
        );
    }

    /// Active model id from metadata or the model catalog.
    #[must_use]
    pub fn active_model_id(&self) -> Option<String> {
        if let Some(meta) = &self.meta {
            if let Some(active) = meta.active() {
                if !active.id.is_empty() {
                    return Some(active.id.clone());
                }
            }
        }
        self.models
            .as_ref()
            .and_then(|models| models.active.clone())
            .filter(|active| !active.is_empty())
    }

    /// Display label for the active model, preferring the catalog name.
    #[must_use]
    pub fn active_model_label(&self) -> Option<String> {
        if let Some(rows) = self.models.as_ref().map(|_| self.model_rows()) {
            if let Some(row) = rows.iter().find(|row| row.active) {
                return Some(row.name.clone());
            }
        }
        self.active_model_id()
    }

    /// Whether the server reports active requests.
    #[must_use]
    pub fn server_busy(&self) -> bool {
        self.usage.busy > 0
            || self
                .models
                .as_ref()
                .is_some_and(|models| models.status == "busy")
    }

    /// Whether the served model is pinned by adapters.
    #[must_use]
    pub fn server_pinned(&self) -> bool {
        self.meta.as_ref().is_some_and(|meta| meta.pinned)
            || self.models.as_ref().is_some_and(|models| models.pinned)
    }

    /// Effective reasoning label for completion requests.
    #[must_use]
    pub fn reasoning_effort_for_request(&self) -> String {
        if self.reasoning_supported {
            self.reasoning_level.wire().to_owned()
        } else {
            "none".to_owned()
        }
    }

    /// Builds the next completion request from persisted history.
    #[must_use]
    pub fn build_completion_request(&self, model: Option<String>) -> CompletionRequest {
        let running_id = self.running.as_ref().map(|turn| turn.message_id.as_str());
        let mut messages = Vec::new();
        for message in &self.messages {
            if Some(message.id.as_str()) == running_id {
                continue;
            }
            let content = message.content.as_str();
            if content.is_empty() {
                continue;
            }
            match message.role {
                Role::User => messages.push(ClientMessage::user(content)),
                Role::Assistant => messages.push(ClientMessage::assistant(content)),
            }
        }
        let mut request = CompletionRequest::new(messages);
        if let Some(model) = model.filter(|name| !name.is_empty()) {
            request = request.with_model(model);
        }
        request = request.with_reasoning_effort(self.reasoning_effort_for_request());
        if self.reasoning_level == ReasoningLevel::Off || !self.reasoning_supported {
            request = request.with_think(false);
        }
        request
    }

    /// Appends a streaming delta to the active assistant message.
    pub fn append_stream_delta(&mut self, id: u64, kind: DeltaKind, text: &str) -> usize {
        let Some(turn) = self.running.as_ref() else {
            return 0;
        };
        if turn.request_id != id {
            return 0;
        }
        let message_id = turn.message_id.clone();
        let sanitized = sanitize_text(text);
        if sanitized.is_empty() {
            return 0;
        }
        let Some(message) = self
            .messages
            .iter_mut()
            .rev()
            .find(|message| message.id == message_id)
        else {
            return 0;
        };
        match kind {
            DeltaKind::Reasoning => message.reasoning.push_str(&sanitized),
            DeltaKind::Content => message.content.push_str(&sanitized),
        }
        let visible = match kind {
            DeltaKind::Content => true,
            DeltaKind::Reasoning => self.reasoning_visible,
        };
        let added = if visible {
            let row_kind = match kind {
                DeltaKind::Reasoning => RowKind::Reasoning,
                DeltaKind::Content => RowKind::Content,
            };
            self.transcript
                .append_stream(&message_id, row_kind, &sanitized)
        } else {
            0
        };
        if added > 0 && self.scroll_back > 0 {
            self.scroll_back = self.scroll_back.saturating_add(added);
        }
        added
    }

    fn take_running(&mut self, id: u64) -> Option<RunningTurn> {
        if self
            .running
            .as_ref()
            .is_some_and(|turn| turn.request_id == id)
        {
            self.running.take()
        } else {
            None
        }
    }

    /// Finishes the active stream successfully.
    pub fn finish_stream_success(&mut self, id: u64, result: &CompletionResult) -> Option<TurnEnd> {
        let turn = self.take_running(id)?;
        let ram = self.usage.ram_bytes;
        let usage = chat_usage_from_completion(&result.usage, ram);
        if let Some(message) = self
            .messages
            .iter_mut()
            .rev()
            .find(|message| message.id == turn.message_id)
        {
            message.state = MessageState::Complete;
            message.error = None;
            if !result.model.is_empty() {
                message.model = Some(result.model.clone());
            }
            message.usage = Some(usage.clone());
        }
        self.usage.apply_completion(&result.usage);
        self.transcript
            .finish_stream(&turn.message_id, MessageState::Complete, None);
        Some(TurnEnd {
            chat_id: turn.chat_id,
            message_id: turn.message_id,
            usage: Some(usage),
            state: MessageState::Complete,
            error: None,
        })
    }

    /// Finishes the active stream as interrupted.
    pub fn finish_stream_interrupted(&mut self, id: u64, error: Option<String>) -> Option<TurnEnd> {
        let turn = self.take_running(id)?;
        let error = error.map(|text| sanitize_text(&text));
        if let Some(message) = self
            .messages
            .iter_mut()
            .rev()
            .find(|message| message.id == turn.message_id)
        {
            message.state = MessageState::Interrupted;
            message.error.clone_from(&error);
        }
        let added = self.transcript.finish_stream(
            &turn.message_id,
            MessageState::Interrupted,
            error.as_deref(),
        );
        if added > 0 && self.scroll_back > 0 {
            self.scroll_back = self.scroll_back.saturating_add(added);
        }
        Some(TurnEnd {
            chat_id: turn.chat_id,
            message_id: turn.message_id,
            usage: None,
            state: MessageState::Interrupted,
            error,
        })
    }

    /// Finishes the active stream with an error label.
    #[allow(clippy::needless_pass_by_value)]
    pub fn finish_stream_error(&mut self, id: u64, error: String) -> Option<TurnEnd> {
        let turn = self.take_running(id)?;
        let error = sanitize_text(&error);
        if let Some(message) = self
            .messages
            .iter_mut()
            .rev()
            .find(|message| message.id == turn.message_id)
        {
            message.state = MessageState::Error;
            message.error = Some(error.clone());
        }
        let added =
            self.transcript
                .finish_stream(&turn.message_id, MessageState::Error, Some(&error));
        if added > 0 && self.scroll_back > 0 {
            self.scroll_back = self.scroll_back.saturating_add(added);
        }
        Some(TurnEnd {
            chat_id: turn.chat_id,
            message_id: turn.message_id,
            usage: None,
            state: MessageState::Error,
            error: Some(error),
        })
    }

    /// Marks a running turn interrupted when the frontend exits.
    pub fn interrupt_for_exit(&mut self) -> Option<TurnEnd> {
        let id = self.running.as_ref()?.request_id;
        self.finish_stream_interrupted(id, Some("client closed".into()))
    }

    /// Snapshot of the streaming message for a periodic storage checkpoint.
    #[must_use]
    pub fn checkpoint_snapshot(&self) -> Option<(String, String, String, String)> {
        let turn = self.running.as_ref()?;
        let message = self
            .messages
            .iter()
            .rev()
            .find(|message| message.id == turn.message_id)?;
        Some((
            turn.chat_id.clone(),
            turn.message_id.clone(),
            message.content.clone(),
            message.reasoning.clone(),
        ))
    }

    /// Derived rows for the model selector panel.
    #[must_use]
    pub fn model_rows(&self) -> Vec<ModelRow> {
        let Some(response) = &self.models else {
            return Vec::new();
        };
        let busy = self.server_busy();
        response
            .models
            .iter()
            .map(|model| {
                let name = if model.name.is_empty() {
                    model.id.clone()
                } else {
                    model.name.clone()
                };
                let active = model.active
                    || response
                        .active
                        .as_deref()
                        .is_some_and(|active| active == model.id || active == model.name);
                let loading = self
                    .loading_model
                    .as_deref()
                    .is_some_and(|loading| loading == model.id || loading == model.name)
                    || response
                        .loading
                        .as_deref()
                        .is_some_and(|loading| loading == model.id || loading == model.name);
                let pinned = model.pinned || (response.pinned && active);
                let unavailable = !model.available;
                let mut badges = Vec::new();
                if active {
                    badges.push(ModelBadge::Active);
                }
                if loading {
                    badges.push(ModelBadge::Loading);
                }
                if busy && !active {
                    badges.push(ModelBadge::Busy);
                }
                if pinned {
                    badges.push(ModelBadge::Pinned);
                }
                if unavailable {
                    badges.push(ModelBadge::Unavailable);
                }
                ModelRow {
                    id: model.id.clone(),
                    name,
                    badges,
                    unavailable,
                    active,
                    loading,
                }
            })
            .collect()
    }

    fn open_model_selector(&mut self) {
        self.model_selector.open = true;
        self.model_selector.error = None;
        let rows = self.model_rows();
        self.model_selector.cursor = rows
            .iter()
            .position(|row| row.active)
            .unwrap_or(0)
            .min(rows.len().saturating_sub(1));
    }

    fn select_model_at_cursor(&mut self) -> Action {
        let rows = self.model_rows();
        let Some(row) = rows.get(self.model_selector.cursor).cloned() else {
            return Action::None;
        };
        if row.unavailable {
            self.model_selector.error = Some(format!("{} is unavailable", row.name));
            return Action::None;
        }
        if self.running.is_some() {
            self.model_selector.error = Some("stop generation before switching models".into());
            return Action::None;
        }
        if row.active {
            self.model_selector.close();
            return Action::None;
        }
        self.model_selector.close();
        self.loading_model = Some(row.id.clone());
        Action::LoadModel(row.id)
    }

    fn open_reasoning_selector(&mut self) {
        self.reasoning_selector.open = true;
        self.reasoning_selector.cursor = if self.reasoning_supported {
            self.reasoning_level.index()
        } else {
            0
        };
    }

    /// Toggles reasoning row visibility and rewraps existing messages.
    pub fn toggle_reasoning_visible(&mut self) {
        let old_max = self.max_scroll();
        let old_back = self.scroll_back.min(old_max);
        self.reasoning_visible = !self.reasoning_visible;
        let wrap = self.transcript_text_width();
        self.transcript
            .rebuild(&self.messages, self.reasoning_visible, wrap);
        let new_max = self.max_scroll();
        if old_max > 0 && old_back > 0 {
            let scaled =
                (old_back as u128 * new_max as u128 + old_max as u128 / 2) / old_max as u128;
            self.scroll_back = usize::try_from(scaled).unwrap_or(new_max).min(new_max);
        } else {
            self.scroll_back = 0;
        }
    }

    fn move_session(&mut self, forward: bool) -> Action {
        if self.running.is_some() {
            self.set_notice(
                NoticeKind::Warning,
                "stop generation before switching chats",
            );
            return Action::None;
        }
        if self.sessions.is_empty() {
            return Action::None;
        }
        let len = self.sessions.len();
        let current = self
            .active_chat_id
            .as_deref()
            .and_then(|active| self.sessions.iter().position(|chat| chat.id == active))
            .unwrap_or_else(|| self.session_cursor.min(len - 1));
        let next = if self.active_chat_id.is_none() {
            if forward { 0 } else { len - 1 }
        } else if forward {
            (current + 1).min(len - 1)
        } else {
            current.saturating_sub(1)
        };
        self.session_cursor = next;
        let id = self.sessions[next].id.clone();
        if self.active_chat_id.as_deref() == Some(id.as_str()) {
            return Action::None;
        }
        Action::OpenChat(id)
    }

    /// Handles one key press and returns the requested side effect.
    pub fn handle_key(&mut self, key: KeyEvent) -> Action {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        if ctrl && matches!(key.code, KeyCode::Char('q')) {
            return Action::Quit;
        }
        if self.model_selector.open {
            return self.handle_model_selector_key(key, ctrl);
        }
        if self.reasoning_selector.open {
            return self.handle_reasoning_selector_key(key, ctrl);
        }
        match key.code {
            KeyCode::Char('c') if ctrl => Action::Cancel,
            KeyCode::Char('n') if ctrl => Action::NewChat,
            KeyCode::Char('m') if ctrl => {
                self.open_model_selector();
                Action::None
            }
            KeyCode::Char('r') if ctrl => {
                self.open_reasoning_selector();
                Action::None
            }
            KeyCode::Char('t') if ctrl => {
                self.toggle_reasoning_visible();
                Action::None
            }
            KeyCode::Char('j') if ctrl => {
                self.composer.insert_newline();
                Action::None
            }
            KeyCode::Up if ctrl => self.move_session(false),
            KeyCode::Down if ctrl => self.move_session(true),
            KeyCode::PageUp => {
                self.page_up();
                Action::None
            }
            KeyCode::PageDown => {
                self.page_down();
                Action::None
            }
            KeyCode::Enter => {
                if shift || ctrl {
                    self.composer.insert_newline();
                    return Action::None;
                }
                let text = self.composer.text().trim().to_owned();
                if text.is_empty() {
                    return Action::None;
                }
                self.composer.clear();
                if text == "/new" {
                    Action::NewChat
                } else {
                    Action::Submit(text)
                }
            }
            KeyCode::Backspace => {
                self.composer.backspace();
                Action::None
            }
            KeyCode::Delete => {
                self.composer.delete();
                Action::None
            }
            KeyCode::Left => {
                self.composer.move_left();
                Action::None
            }
            KeyCode::Right => {
                self.composer.move_right();
                Action::None
            }
            KeyCode::Home => {
                self.composer.move_home();
                Action::None
            }
            KeyCode::End => {
                self.composer.move_end();
                Action::None
            }
            KeyCode::Esc => {
                if self.notice.is_some() {
                    self.notice = None;
                    Action::None
                } else if self.running.is_some() {
                    Action::Cancel
                } else {
                    Action::None
                }
            }
            KeyCode::Char(ch) if !ctrl && !alt => {
                self.composer.insert_char(ch);
                Action::None
            }
            _ => Action::None,
        }
    }

    fn handle_model_selector_key(&mut self, key: KeyEvent, ctrl: bool) -> Action {
        match key.code {
            KeyCode::Esc => {
                self.model_selector.close();
                Action::None
            }
            KeyCode::Char('m') if ctrl => {
                self.model_selector.close();
                Action::None
            }
            KeyCode::Char('c') if ctrl => Action::Cancel,
            KeyCode::Up => {
                self.model_selector.cursor = self.model_selector.cursor.saturating_sub(1);
                Action::None
            }
            KeyCode::Down => {
                let rows = self.model_rows().len();
                self.model_selector.cursor =
                    (self.model_selector.cursor + 1).min(rows.saturating_sub(1));
                Action::None
            }
            KeyCode::Enter => self.select_model_at_cursor(),
            _ => Action::None,
        }
    }

    fn handle_reasoning_selector_key(&mut self, key: KeyEvent, ctrl: bool) -> Action {
        match key.code {
            KeyCode::Esc => {
                self.reasoning_selector.close();
                Action::None
            }
            KeyCode::Char('r') if ctrl => {
                self.reasoning_selector.close();
                Action::None
            }
            KeyCode::Char('c') if ctrl => Action::Cancel,
            _ if !self.reasoning_supported => {
                if matches!(key.code, KeyCode::Enter) {
                    self.reasoning_selector.close();
                    self.set_notice(
                        NoticeKind::Warning,
                        "reasoning is not supported by this model",
                    );
                }
                Action::None
            }
            KeyCode::Up | KeyCode::Left => {
                self.reasoning_selector.cursor = self.reasoning_selector.cursor.saturating_sub(1);
                Action::None
            }
            KeyCode::Down | KeyCode::Right => {
                self.reasoning_selector.cursor =
                    (self.reasoning_selector.cursor + 1).min(ReasoningLevel::ALL.len() - 1);
                Action::None
            }
            KeyCode::Enter => {
                self.reasoning_level = ReasoningLevel::from_index(self.reasoning_selector.cursor);
                self.reasoning_touched = true;
                self.reasoning_selector.close();
                Action::SaveSettings
            }
            _ => Action::None,
        }
    }
}

fn chat_usage_from_completion(usage: &CompletionUsage, ram_bytes: Option<u64>) -> ChatUsage {
    ChatUsage {
        pp_tps: usage.pp_tps,
        ttft_ms: usage.ttft_ms,
        tg_tps: usage.tg_tps,
        prompt_tokens: usage.prompt_tokens,
        completion_tokens: usage.completion_tokens,
        ram_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::event::KeyEvent;
    use oxide_client::{ActiveModel, ModelInfo};

    fn key(code: KeyCode, modifiers: KeyModifiers) -> KeyEvent {
        KeyEvent::new(code, modifiers)
    }

    fn chat_summary(id: &str, title: &str, updated_at: i64) -> ChatSummary {
        ChatSummary {
            id: id.into(),
            title: title.into(),
            updated_at,
            model: Some("model".into()),
            message_count: 1,
        }
    }

    fn model(id: &str, name: &str, active: bool, available: bool, pinned: bool) -> ModelInfo {
        ModelInfo {
            id: id.into(),
            name: name.into(),
            repo_id: None,
            revision: None,
            kind: "checkpoint".into(),
            size: 0,
            active,
            available,
            pinned,
            active_model_name: None,
        }
    }

    fn ready_meta(reasoning: bool) -> Meta {
        Meta {
            protocol: 1,
            status: "ready".into(),
            phase: "ready".into(),
            model: Some(ActiveModel {
                id: "model-a".into(),
                reasoning,
                reasoning_supported: reasoning,
                status: "ready".into(),
                ..ActiveModel::default()
            }),
            capabilities: oxide_client::Capabilities {
                reasoning_levels: vec!["off".into(), "low".into(), "medium".into(), "high".into()],
                ..oxide_client::Capabilities::default()
            },
            ..Meta::default()
        }
    }

    #[test]
    fn sessions_are_recent_first_and_selection_opens_a_chat() {
        let mut state = AppState::new();
        state.set_sessions(vec![
            chat_summary("old", "Old chat", 10),
            chat_summary("new", "Newest chat", 30),
            chat_summary("mid", "Middle chat", 20),
        ]);
        let titles: Vec<&str> = state
            .sessions
            .iter()
            .map(|chat| chat.title.as_str())
            .collect();
        assert_eq!(titles, vec!["Newest chat", "Middle chat", "Old chat"]);
        assert_eq!(
            state.handle_key(key(KeyCode::Down, KeyModifiers::CONTROL)),
            Action::OpenChat("new".into())
        );
        state.active_chat_id = Some("new".into());
        assert_eq!(
            state.handle_key(key(KeyCode::Down, KeyModifiers::CONTROL)),
            Action::OpenChat("mid".into())
        );
        state.active_chat_id = Some("mid".into());
        assert_eq!(
            state.handle_key(key(KeyCode::Up, KeyModifiers::CONTROL)),
            Action::OpenChat("new".into())
        );
    }

    #[test]
    fn model_selector_reports_active_loading_busy_pinned_unavailable_and_loads() {
        let mut state = AppState::new();
        state.set_models(ModelsResponse {
            models: vec![
                model("a", "Alpha", true, true, true),
                model("b", "Beta", false, true, false),
                model("c", "Gamma", false, false, false),
            ],
            active: Some("a".into()),
            status: "ready".into(),
            pinned: true,
            loading: Some("b".into()),
        });
        state.usage.busy = 1;
        let rows = state.model_rows();
        assert!(rows[0].badges.contains(&ModelBadge::Active));
        assert!(rows[0].badges.contains(&ModelBadge::Pinned));
        assert!(rows[1].badges.contains(&ModelBadge::Loading));
        assert!(rows[2].badges.contains(&ModelBadge::Unavailable));
        assert!(rows[1].badges.contains(&ModelBadge::Busy));
        assert!(!rows[0].badges.contains(&ModelBadge::Busy));
        state.active_chat_id = None;
        state.handle_key(key(KeyCode::Char('m'), KeyModifiers::CONTROL));
        assert!(state.model_selector.open);
        state.model_selector.cursor = 2;
        assert_eq!(
            state.handle_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Action::None
        );
        assert!(
            state
                .model_selector
                .error
                .as_deref()
                .is_some_and(|text| text.contains("unavailable"))
        );
        state.model_selector.cursor = 1;
        assert_eq!(
            state.handle_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Action::LoadModel("b".into())
        );
        assert_eq!(state.loading_model.as_deref(), Some("b"));
    }

    #[test]
    fn model_busy_badge_appears_when_server_is_busy() {
        let mut state = AppState::new();
        state.set_models(ModelsResponse {
            models: vec![
                model("a", "Alpha", true, true, false),
                model("b", "Beta", false, true, false),
            ],
            active: Some("a".into()),
            status: "ready".into(),
            pinned: false,
            loading: None,
        });
        state.usage.busy = 2;
        let rows = state.model_rows();
        assert!(rows[1].badges.contains(&ModelBadge::Busy));
    }

    #[test]
    fn reasoning_selector_is_disabled_without_model_support() {
        let mut state = AppState::new();
        state.apply_meta(ready_meta(false));
        assert!(!state.reasoning_supported);
        state.handle_key(key(KeyCode::Char('r'), KeyModifiers::CONTROL));
        assert!(state.reasoning_selector.open);
        state.reasoning_selector.cursor = 2;
        assert_eq!(
            state.handle_key(key(KeyCode::Down, KeyModifiers::NONE)),
            Action::None
        );
        assert_eq!(state.reasoning_selector.cursor, 2);
        assert_eq!(
            state.handle_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Action::None
        );
        assert_eq!(state.reasoning_level, ReasoningLevel::High);
        assert_eq!(state.reasoning_effort_for_request(), "none");
    }

    #[test]
    fn reasoning_selector_changes_level_when_supported() {
        assert_eq!(ReasoningLevel::ALL.len(), 6);
        assert_eq!(ReasoningLevel::parse("off"), Some(ReasoningLevel::Off));
        assert_eq!(ReasoningLevel::parse("max"), Some(ReasoningLevel::Max));
        assert_eq!(ReasoningLevel::parse("xhigh"), Some(ReasoningLevel::XHigh));
        assert_eq!(ReasoningLevel::Max.wire(), "max");
        let mut state = AppState::new();
        state.apply_meta(ready_meta(true));
        state.reasoning_level = ReasoningLevel::High;
        state.handle_key(key(KeyCode::Char('r'), KeyModifiers::CONTROL));
        assert_eq!(state.reasoning_selector.cursor, 3);
        state.handle_key(key(KeyCode::Up, KeyModifiers::NONE));
        assert_eq!(
            state.handle_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Action::SaveSettings
        );
        assert_eq!(state.reasoning_level, ReasoningLevel::Medium);
        assert_eq!(state.reasoning_effort_for_request(), "medium");
        assert!(!state.reasoning_selector.open);
    }

    #[test]
    fn composer_handles_newlines_editing_and_exact_new_command() {
        let mut state = AppState::new();
        for ch in "hello".chars() {
            state.handle_key(key(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert_eq!(
            state.handle_key(key(KeyCode::Enter, KeyModifiers::SHIFT)),
            Action::None
        );
        assert_eq!(state.composer.text(), "hello\n");
        for ch in "world".chars() {
            state.handle_key(key(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert_eq!(
            state.handle_key(key(KeyCode::Char('j'), KeyModifiers::CONTROL)),
            Action::None
        );
        assert_eq!(state.composer.text(), "hello\nworld\n");
        state.handle_key(key(KeyCode::Backspace, KeyModifiers::NONE));
        assert_eq!(state.composer.text(), "hello\nworld");
        state.handle_key(key(KeyCode::Delete, KeyModifiers::NONE));
        assert_eq!(state.composer.text(), "hello\nworld");
        assert_eq!(
            state.handle_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Action::Submit("hello\nworld".into())
        );
        assert!(state.composer.is_empty());
        state.composer.insert_str("/new");
        assert_eq!(
            state.handle_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Action::NewChat
        );
        state.composer.insert_str("/new please");
        assert_eq!(
            state.handle_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Action::Submit("/new please".into())
        );
    }

    #[test]
    fn scroll_preserves_position_when_rows_append() {
        let mut state = AppState::new();
        state.resize(120, 24);
        let mut messages = Vec::new();
        for index in 0..80 {
            let mut message = Message::assistant(Some("model".into()), None);
            message.id = format!("m{index}");
            message.content = format!("row {index}");
            message.state = MessageState::Complete;
            messages.push(message);
        }
        state.messages = messages;
        let wrap = state.transcript_text_width();
        state.transcript.rebuild(&state.messages, true, wrap);
        state.scroll_up(5);
        let back_before = state.scroll_back;
        let top_before = state.visible_rows().first().map(|row| row.text.clone());
        state.transcript.begin_stream("stream");
        let added = state
            .transcript
            .append_stream("stream", RowKind::Content, "new output");
        state.scroll_back += added;
        let top_after = state.visible_rows().first().map(|row| row.text.clone());
        assert!(back_before > 0);
        assert_eq!(top_before, top_after);
        assert_eq!(state.scroll_back, back_before + added);
    }

    #[test]
    fn errors_and_interrupt_labels_are_recorded_without_losing_history() {
        let mut state = AppState::new();
        let user = Message::user("question");
        let assistant = Message::assistant(Some("model".into()), None);
        state.begin_turn(
            "chat".into(),
            "question".into(),
            Some("model".into()),
            user,
            assistant,
            7,
        );
        state.append_stream_delta(7, DeltaKind::Content, "partial");
        let turn = state
            .finish_stream_error(7, "context limit reached".into())
            .expect("turn end");
        assert_eq!(turn.state, MessageState::Error);
        assert_eq!(state.messages.len(), 2);
        assert!(
            state
                .transcript
                .rows()
                .iter()
                .any(|row| row.kind == RowKind::Error && row.text.contains("context limit"))
        );

        let user = Message::user("again");
        let assistant = Message::assistant(Some("model".into()), None);
        state.begin_turn(
            "chat".into(),
            "question".into(),
            Some("model".into()),
            user,
            assistant,
            8,
        );
        state.append_stream_delta(8, DeltaKind::Content, "partial");
        let turn = state
            .finish_stream_interrupted(8, Some("cancelled".into()))
            .expect("interrupted end");
        assert_eq!(turn.state, MessageState::Interrupted);
        assert!(
            state
                .transcript
                .rows()
                .iter()
                .any(|row| row.kind == RowKind::Interrupted && row.text.contains("interrupted"))
        );
    }

    #[test]
    fn resize_rewraps_and_clamps_scroll() {
        let mut state = AppState::new();
        let mut message = Message::assistant(Some("model".into()), None);
        message.id = "m".into();
        message.content = "one two three four five six seven eight nine ten".into();
        message.state = MessageState::Complete;
        state.messages.push(message);
        let wrap = state.transcript_text_width();
        state.transcript.rebuild(&state.messages, true, wrap);
        state.resize(50, 12);
        assert!(state.transcript.rows().iter().all(|row| {
            row.text
                .chars()
                .map(|c| unicode_width::UnicodeWidthChar::width(c).unwrap_or(0))
                .sum::<usize>()
                <= state.transcript.width()
        }));
        state.scroll_back = 10_000;
        state.resize(50, 12);
        assert!(state.scroll_back <= state.max_scroll());
    }

    #[test]
    fn build_completion_request_carries_history_and_reasoning() {
        let mut state = AppState::new();
        state.apply_meta(ready_meta(true));
        state.reasoning_level = ReasoningLevel::Low;
        state.messages.push(Message::user("first"));
        let mut answer = Message::assistant(Some("model".into()), None);
        answer.content = "reply".into();
        answer.state = MessageState::Complete;
        state.messages.push(answer);
        let user = Message::user("second");
        let assistant = Message::assistant(Some("model".into()), None);
        state.begin_turn(
            "chat".into(),
            "first".into(),
            Some("model".into()),
            user,
            assistant,
            1,
        );
        let request = state.build_completion_request(Some("model-a".into()));
        assert_eq!(request.model.as_deref(), Some("model-a"));
        assert_eq!(request.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(request.messages.len(), 3);
        assert_eq!(request.messages[0].role, "user");
        assert_eq!(request.messages[1].content, "reply");
        assert_eq!(request.messages[2].content, "second");
    }

    #[test]
    fn apply_server_usage_updates_usage_panel() {
        let mut state = AppState::new();
        let usage = ServerUsage {
            busy: 1,
            live: oxide_client::LiveUsage {
                ram_bytes: 2 * 1024 * 1024 * 1024,
                ..oxide_client::LiveUsage::default()
            },
            last: Some(oxide_client::UsageSnapshot {
                pp_tps: 1200.0,
                ttft_ms: 42.0,
                tg_tps: 70.0,
                ..oxide_client::UsageSnapshot::default()
            }),
            ..ServerUsage::default()
        };
        state.apply_usage(&usage);
        assert_eq!(state.usage.pp_tps, Some(1200.0));
        assert_eq!(state.usage.ttft_ms, Some(42.0));
        assert_eq!(state.usage.tg_tps, Some(70.0));
        assert_eq!(state.usage.ram_bytes, Some(2 * 1024 * 1024 * 1024));
        assert_eq!(state.usage.busy, 1);
    }
}
