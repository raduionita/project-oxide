//! Interactive terminal lifecycle, panic-safe terminal restoration and event loop.

use std::io::{self, Stdout};
use std::panic;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crossterm::cursor::Show;
use crossterm::event::{self, Event as CrosstermEvent, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use oxide_chats::{ChatStore, Message, Settings};
use oxide_client::{Client, ClientConfig, list_servers};
use oxide_io::OxidePaths;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

use crate::tui::FRAME_DURATION;
use crate::tui::palette::{ColorMode, Theme};
use crate::tui::render;
use crate::tui::state::{
    Action, AppState, DEFAULT_SERVER_PORT, LinkState, NoticeKind, ReasoningLevel, TurnEnd,
};
use crate::tui::worker::{
    BackendHandle, Command as WorkerCommand, Event as WorkerEvent, PersistOp,
};

static TERMINAL_ACTIVE: AtomicBool = AtomicBool::new(false);

type PanicHook = Box<dyn Fn(&panic::PanicHookInfo<'_>) + Sync + Send + 'static>;

/// Options for the interactive terminal frontend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuiOptions {
    /// Explicit server base URL to attach to instead of discovery or spawning.
    pub server: Option<String>,
    /// Port used for discovery and spawning.
    pub port: u16,
    /// Model query used when spawning a server.
    pub model: Option<String>,
    /// Never spawn a server; attach only.
    pub no_spawn: bool,
    /// Optional explicit `oxide` executable used for spawning.
    pub oxide_bin: Option<PathBuf>,
    /// Optional API key for server requests and spawning.
    pub api_key: Option<String>,
}

impl Default for TuiOptions {
    fn default() -> Self {
        Self {
            server: None,
            port: DEFAULT_SERVER_PORT,
            model: None,
            no_spawn: false,
            oxide_bin: None,
            api_key: None,
        }
    }
}

impl TuiOptions {
    /// Default interactive options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Errors returned while starting or running the TUI.
#[derive(Debug)]
pub enum TuiError {
    /// Filesystem error.
    Io(std::io::Error),
    /// Oxide paths error.
    Paths(oxide_io::IoError),
    /// Chat persistence error.
    Chat(oxide_chats::ChatError),
    /// Client or server lifecycle error.
    Client(oxide_client::ClientError),
    /// Invalid configuration or startup state.
    Config(String),
    /// Terminal setup or draw error.
    Terminal(String),
}

impl std::fmt::Display for TuiError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "{error}"),
            Self::Paths(error) => write!(formatter, "{error}"),
            Self::Chat(error) => write!(formatter, "{error}"),
            Self::Client(error) => write!(formatter, "{error}"),
            Self::Config(message) => write!(formatter, "{message}"),
            Self::Terminal(message) => write!(formatter, "terminal error: {message}"),
        }
    }
}

impl std::error::Error for TuiError {}

impl From<std::io::Error> for TuiError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<oxide_io::IoError> for TuiError {
    fn from(error: oxide_io::IoError) -> Self {
        Self::Paths(error)
    }
}

impl From<oxide_chats::ChatError> for TuiError {
    fn from(error: oxide_chats::ChatError) -> Self {
        Self::Chat(error)
    }
}

impl From<oxide_client::ClientError> for TuiError {
    fn from(error: oxide_client::ClientError) -> Self {
        Self::Client(error)
    }
}

/// Connects to, discovers, or spawns an Oxide server according to options.
///
/// This blocks while connecting and spawning so startup errors surface before
/// the terminal enters raw mode.
pub fn connect_client(
    options: &TuiOptions,
    paths: &OxidePaths,
    model_hint: Option<&str>,
) -> Result<Client, TuiError> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| TuiError::Config(format!("tokio runtime: {error}")))?;
    runtime.block_on(async {
        let client = if let Some(server) = options.server.as_deref() {
            let trimmed = server.trim();
            if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
                return Err(TuiError::Config(format!(
                    "invalid --server URL `{server}`, expected http://host:port"
                )));
            }
            let client = Client::attach_with_key(trimmed, options.api_key.as_deref())?;
            if options
                .model
                .as_deref()
                .is_none_or(|model| model.trim().is_empty())
            {
                client.meta().await?;
            }
            client
        } else if options.no_spawn {
            let mut servers = list_servers(paths).await?;
            servers.sort_by_key(|server| {
                (
                    server.runtime.port != options.port,
                    server.runtime.port,
                )
            });
            if let Some(server) = servers.into_iter().next() {
                Client::attach_with_key(server.base_url, options.api_key.as_deref())?
            } else {
                return Err(TuiError::Config(
                    "no live Oxide server found; start `oxide serve` or remove --no-spawn".into(),
                ));
            }
        } else {
            let mut servers = list_servers(paths).await?;
            servers.sort_by_key(|server| (server.runtime.port != options.port, server.runtime.port));
            if let Some(server) = servers.into_iter().next() {
                Client::attach_with_key(server.base_url, options.api_key.as_deref())?
            } else {
                let model = select_spawn_model(options, paths, model_hint).ok_or_else(|| {
                    TuiError::Config(
                        "no running Oxide server and no local models found; pass --model or start `oxide serve`"
                            .into(),
                    )
                })?;
                let mut config = ClientConfig::default()
                    .with_paths(paths.clone())
                    .with_port(options.port);
                if let Some(bin) = &options.oxide_bin {
                    config = config.with_bin(bin);
                }
                if options.api_key.is_some() {
                    config = config.with_api_key(options.api_key.clone());
                }
                Client::connect_or_spawn_with(&model, config).await?
            }
        };
        if let Some(query) = options
            .model
            .as_deref()
            .filter(|text| !text.trim().is_empty())
        {
            ensure_requested_model(&client, paths, query).await?;
        }
        Ok(client)
    })
}

/// Ensures an attached server has the requested model loaded and ready.
async fn ensure_requested_model(
    client: &Client,
    paths: &OxidePaths,
    query: &str,
) -> Result<(), TuiError> {
    let resolved = paths
        .resolve_model(query)
        .map_err(|error| TuiError::Config(error.to_string()))?;
    let want = resolved.path.display().to_string();
    let meta = client.meta().await?;
    let active_matches = meta
        .active()
        .is_some_and(|active| active.path == want && active.status != "error");
    if !active_matches {
        client.load_model(query, None, None).await?;
    }
    Ok(())
}

/// Picks the model query used when spawning a new server.
fn select_spawn_model(
    options: &TuiOptions,
    paths: &OxidePaths,
    model_hint: Option<&str>,
) -> Option<String> {
    if let Some(model) = options
        .model
        .as_deref()
        .filter(|text| !text.trim().is_empty())
    {
        return Some(model.to_owned());
    }
    if let Some(hint) = model_hint.filter(|text| !text.trim().is_empty()) {
        if paths.resolve_model(hint).is_ok() {
            return Some(hint.to_owned());
        }
    }
    for entry in paths.discover_models() {
        if paths.resolve_model(&entry.name).is_ok() {
            return Some(entry.name);
        }
        let path = entry.path.to_string_lossy().into_owned();
        if paths.resolve_model(&path).is_ok() {
            return Some(path);
        }
    }
    None
}

/// Runs the TUI using the default Oxide paths.
///
/// Owned servers are stopped on exit; attached servers are left running.
pub fn run(options: TuiOptions) -> Result<(), TuiError> {
    let paths = OxidePaths::discover()?;
    paths.ensure()?;
    let settings = Settings::load(&paths.settings);
    let client = connect_client(&options, &paths, settings.last_model.as_deref())?;
    let store = ChatStore::new(&paths.chats)?;
    run_with_client(options, paths, store, settings, client)
}

/// Runs the TUI with explicit paths, store and settings, connecting a client.
pub fn run_with(
    options: TuiOptions,
    paths: OxidePaths,
    store: ChatStore,
    settings: Settings,
) -> Result<(), TuiError> {
    let client = connect_client(&options, &paths, settings.last_model.as_deref())?;
    run_with_client(options, paths, store, settings, client)
}

/// Runs the TUI with an already connected client.
///
/// Dropping the client at exit shuts down only a server it spawned.
#[allow(clippy::needless_pass_by_value)]
pub fn run_with_client(
    options: TuiOptions,
    paths: OxidePaths,
    store: ChatStore,
    mut settings: Settings,
    client: Client,
) -> Result<(), TuiError> {
    paths.ensure()?;
    let recovery = store.recover_all()?;
    let recent = store.recent()?;
    let mut state = AppState::new();
    client.server_url().clone_into(&mut state.server_url);
    state.server_owned = client.is_owner();
    state.link = LinkState::Online;
    state.reasoning_level =
        ReasoningLevel::parse(&settings.reasoning).unwrap_or(ReasoningLevel::High);
    let mut warnings: Vec<String> = recovery
        .warnings
        .iter()
        .chain(recent.warnings.iter())
        .map(|warning| format!("{}: {}", warning.file, warning.message))
        .collect();
    if recovery.messages_interrupted > 0 {
        state.set_notice(
            NoticeKind::Warning,
            format!(
                "recovered {} interrupted repl{}",
                recovery.messages_interrupted,
                if recovery.messages_interrupted == 1 {
                    "y"
                } else {
                    "ies"
                }
            ),
        );
    } else if let Some(first) = warnings.first() {
        state.set_notice(NoticeKind::Warning, format!("skipped chat file: {first}"));
    }
    state.set_sessions(recent.chats);
    if let Some(first) = state.sessions.first().cloned() {
        match store.load(&first.id) {
            Ok(chat) => state.load_chat(chat),
            Err(error) => warnings.push(format!("{}: {error}", first.id)),
        }
    }
    state.scan_warnings = warnings;
    let discover_on_reconnect = options.server.is_none();
    let mut handle = BackendHandle::spawn(
        client,
        paths.clone(),
        store.clone(),
        options.port,
        discover_on_reconnect,
    )?;
    let mut session = TerminalSession::enter().map_err(TuiError::Terminal)?;
    let size = session
        .terminal_mut()
        .size()
        .map_err(|error| TuiError::Terminal(error.to_string()))?;
    state.resize(size.width, size.height);
    let theme = Theme::from_mode(ColorMode::detect());
    let result = {
        let mut runtime = Interactive {
            state: &mut state,
            handle: &mut handle,
            settings: &mut settings,
            store: &store,
            next_request_id: 1,
            last_checkpoint_at: Instant::now(),
            last_checkpoint_size: (0, 0),
        };
        runtime.run_loop(session.terminal_mut(), &theme)
    };
    if state.running.is_some() {
        if let Some(turn) = state.interrupt_for_exit() {
            let operation = finish_op(&turn, false);
            let _ = handle.try_persist(operation);
        }
    }
    drop(session);
    handle.close();
    result
}

fn finish_op(turn: &TurnEnd, refresh_sessions: bool) -> PersistOp {
    PersistOp::Finish {
        chat_id: turn.chat_id.clone(),
        message_id: turn.message_id.clone(),
        usage: turn.usage.clone(),
        state: turn.state,
        error: turn.error.clone(),
        refresh_sessions,
    }
}

struct Interactive<'a> {
    state: &'a mut AppState,
    handle: &'a mut BackendHandle,
    settings: &'a mut Settings,
    store: &'a ChatStore,
    next_request_id: u64,
    last_checkpoint_at: Instant,
    last_checkpoint_size: (usize, usize),
}

impl Interactive<'_> {
    fn run_loop(
        &mut self,
        terminal: &mut Terminal<CrosstermBackend<Stdout>>,
        theme: &Theme,
    ) -> Result<(), TuiError> {
        let mut dirty = true;
        let mut next_frame = Instant::now();
        loop {
            let now = Instant::now();
            if now >= next_frame {
                while let Some(event) = self.handle.try_recv() {
                    self.handle_event(event);
                    dirty = true;
                }
                let size = terminal
                    .size()
                    .map_err(|error| TuiError::Terminal(error.to_string()))?;
                if size.width != self.state.layout_width || size.height != self.state.layout_height
                {
                    self.state.resize(size.width, size.height);
                    dirty = true;
                }
                self.checkpoint_if_due();
                if dirty {
                    terminal
                        .draw(|frame| render::draw(frame, self.state, theme))
                        .map_err(|error| TuiError::Terminal(error.to_string()))?;
                    dirty = false;
                }
                next_frame = Instant::now() + FRAME_DURATION;
            }
            let timeout = next_frame
                .saturating_duration_since(Instant::now())
                .min(FRAME_DURATION);
            if event::poll(timeout).map_err(|error| TuiError::Terminal(error.to_string()))? {
                let terminal_event =
                    event::read().map_err(|error| TuiError::Terminal(error.to_string()))?;
                match terminal_event {
                    CrosstermEvent::Key(key)
                        if matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) =>
                    {
                        let action = self.state.handle_key(key);
                        dirty = true;
                        if self.handle_action(action) {
                            break;
                        }
                    }
                    CrosstermEvent::Resize(width, height) => {
                        self.state.resize(width, height);
                        dirty = true;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn handle_action(&mut self, action: Action) -> bool {
        match action {
            Action::None => {}
            Action::Quit => {
                if let Some(turn) = self.state.interrupt_for_exit() {
                    let _ = self.handle.try_persist(finish_op(&turn, false));
                }
                return true;
            }
            Action::Cancel => {
                if let Some(turn) = &self.state.running {
                    if self.handle.try_command(WorkerCommand::Cancel {
                        id: turn.request_id,
                    }) {
                        self.state.set_notice(NoticeKind::Info, "stopping...");
                    } else {
                        self.state
                            .set_notice(NoticeKind::Warning, "network worker is busy");
                    }
                } else {
                    self.state
                        .set_notice(NoticeKind::Info, "no active generation");
                }
            }
            Action::NewChat => {
                if self.state.running.is_some() {
                    self.state.set_notice(
                        NoticeKind::Warning,
                        "stop generation before starting a new chat",
                    );
                } else {
                    self.state.start_new_chat();
                }
            }
            Action::OpenChat(id) => {
                if self.state.running.is_some() {
                    self.state.set_notice(
                        NoticeKind::Warning,
                        "stop generation before switching chats",
                    );
                } else {
                    match self.store.load(&id) {
                        Ok(chat) => self.state.load_chat(chat),
                        Err(error) => {
                            self.state.set_notice(
                                NoticeKind::Danger,
                                format!("could not open chat: {error}"),
                            );
                        }
                    }
                }
            }
            Action::Submit(text) => self.submit(text),
            Action::LoadModel(model) => {
                if self.state.running.is_some() {
                    self.state.set_notice(
                        NoticeKind::Warning,
                        "stop generation before switching models",
                    );
                } else {
                    self.state.set_model_loading(&model);
                    if !self.handle.try_command(WorkerCommand::LoadModel {
                        model: model.clone(),
                    }) {
                        self.state
                            .apply_model_failed(&model, "network worker is busy");
                    }
                }
            }
            Action::SaveSettings => self.persist_settings(),
        }
        false
    }

    fn submit(&mut self, text: String) {
        let model = self.state.active_model_id();
        let effort = self.state.reasoning_effort_for_request();
        let saved: Result<(String, String, Message, Message), oxide_chats::ChatError> =
            if let Some(chat_id) = self.state.active_chat_id.clone() {
                let title = self.state.active_title.clone();
                self.store
                    .append_user_message(&chat_id, &text)
                    .and_then(|user| {
                        let assistant = self.store.begin_assistant(
                            &chat_id,
                            model.as_deref(),
                            Some(&effort),
                        )?;
                        Ok((chat_id, title, user, assistant))
                    })
            } else {
                self.store
                    .create_with_user(model.as_deref(), &text)
                    .and_then(|mut chat| {
                        let user = chat
                            .messages
                            .pop()
                            .unwrap_or_else(|| Message::user(text.clone()));
                        let assistant = self.store.begin_assistant(
                            &chat.id,
                            model.as_deref(),
                            Some(&effort),
                        )?;
                        Ok((chat.id, chat.title, user, assistant))
                    })
            };
        match saved {
            Ok((chat_id, title, user, assistant)) => {
                let request_id = self.next_request_id;
                self.next_request_id = self.next_request_id.saturating_add(1);
                self.state
                    .begin_turn(chat_id, title, model.clone(), user, assistant, request_id);
                let request = self.state.build_completion_request(model);
                self.last_checkpoint_at = Instant::now();
                self.last_checkpoint_size = (0, 0);
                if !self.handle.try_command(WorkerCommand::Complete {
                    id: request_id,
                    request,
                }) {
                    if let Some(turn) = self
                        .state
                        .finish_stream_error(request_id, "network worker is busy".into())
                    {
                        let _ = self.handle.try_persist(finish_op(&turn, true));
                    }
                    self.state
                        .set_notice(NoticeKind::Danger, "could not send request: worker busy");
                }
            }
            Err(error) => {
                self.state.restore_draft(text);
                self.state
                    .set_notice(NoticeKind::Danger, format!("could not save chat: {error}"));
            }
        }
    }

    fn handle_event(&mut self, event: WorkerEvent) {
        match event {
            WorkerEvent::Link {
                state: link,
                url,
                owned,
            } => {
                self.state.server_url = url;
                self.state.server_owned = owned;
                self.state.set_link(link);
            }
            WorkerEvent::Meta(meta) => {
                self.state.apply_meta(meta);
                if let Some(active) = self.state.active_model_id() {
                    if self.settings.last_model.as_deref() != Some(active.as_str()) {
                        self.settings.last_model = Some(active);
                        self.persist_settings();
                    }
                }
            }
            WorkerEvent::Models(models) => self.state.set_models(models),
            WorkerEvent::ModelsError(message) => self.state.set_models_error(message),
            WorkerEvent::Usage(usage) => self.state.apply_usage(&usage),
            WorkerEvent::ModelLoading { model } => {
                self.state.set_model_loading(&model);
            }
            WorkerEvent::ModelLoaded { model, meta } => {
                self.state.apply_model_loaded(&model, meta);
                self.settings.last_model = Some(model);
                self.persist_settings();
            }
            WorkerEvent::ModelLoadFailed { model, message } => {
                self.state.apply_model_failed(&model, &message);
            }
            WorkerEvent::Delta { id, kind, text } => {
                let _ = self.state.append_stream_delta(id, kind, &text);
            }
            WorkerEvent::CompletionDone { id, result } => {
                if let Some(turn) = self.state.finish_stream_success(id, &result) {
                    let _ = self.handle.try_persist(finish_op(&turn, true));
                }
            }
            WorkerEvent::CompletionFailed {
                id,
                message,
                disconnected,
                cancelled,
            } => {
                if cancelled {
                    if let Some(turn) = self.state.finish_stream_interrupted(id, None) {
                        let _ = self.handle.try_persist(finish_op(&turn, true));
                    }
                    self.state
                        .set_notice(NoticeKind::Info, "generation stopped");
                } else if disconnected {
                    if let Some(turn) = self
                        .state
                        .finish_stream_interrupted(id, Some(message.clone()))
                    {
                        let _ = self.handle.try_persist(finish_op(&turn, true));
                    }
                    self.state
                        .set_link(LinkState::Reconnecting { detail: message });
                } else {
                    if let Some(turn) = self.state.finish_stream_error(id, message.clone()) {
                        let _ = self.handle.try_persist(finish_op(&turn, true));
                    }
                    self.state
                        .set_notice(NoticeKind::Danger, format!("request failed: {message}"));
                }
            }
            WorkerEvent::Recent(recent) => {
                let oxide_chats::Recent { chats, warnings } = recent;
                for warning in warnings {
                    let text = format!("{}: {}", warning.file, warning.message);
                    if !self.state.scan_warnings.contains(&text) {
                        self.state.scan_warnings.push(text);
                    }
                }
                self.state.set_sessions(chats);
            }
            WorkerEvent::PersistError(message) => {
                self.state
                    .set_notice(NoticeKind::Danger, format!("storage error: {message}"));
            }
        }
    }

    fn persist_settings(&mut self) {
        self.state
            .reasoning_level
            .wire()
            .clone_into(&mut self.settings.reasoning);
        if !self
            .handle
            .try_persist(PersistOp::SaveSettings(self.settings.clone()))
        {
            self.state
                .set_notice(NoticeKind::Warning, "settings save queue is full");
        }
    }

    fn checkpoint_if_due(&mut self) {
        if self.state.running.is_none() {
            return;
        }
        if self.last_checkpoint_at.elapsed() < Duration::from_millis(400) {
            return;
        }
        let Some((chat_id, message_id, content, reasoning)) = self.state.checkpoint_snapshot()
        else {
            return;
        };
        let size = (content.len(), reasoning.len());
        if size == self.last_checkpoint_size {
            self.last_checkpoint_at = Instant::now();
            return;
        }
        if self.handle.try_persist(PersistOp::Checkpoint {
            chat_id,
            message_id,
            content,
            reasoning,
        }) {
            self.last_checkpoint_size = size;
            self.last_checkpoint_at = Instant::now();
        }
    }
}

fn restore_terminal() {
    if TERMINAL_ACTIVE.swap(false, Ordering::SeqCst) {
        let _ = disable_raw_mode();
        let mut stdout = io::stdout();
        let _ = execute!(stdout, LeaveAlternateScreen, Show);
        let _ = io::Write::flush(&mut stdout);
    }
}

struct TerminalSession {
    terminal: Terminal<CrosstermBackend<Stdout>>,
    previous_hook: Arc<Mutex<Option<PanicHook>>>,
}

impl TerminalSession {
    fn enter() -> Result<Self, String> {
        enable_raw_mode().map_err(|error| error.to_string())?;
        let mut stdout = io::stdout();
        if let Err(error) = execute!(stdout, EnterAlternateScreen) {
            let _ = disable_raw_mode();
            return Err(error.to_string());
        }
        TERMINAL_ACTIVE.store(true, Ordering::SeqCst);
        let backend = CrosstermBackend::new(stdout);
        let terminal = match Terminal::new(backend) {
            Ok(terminal) => terminal,
            Err(error) => {
                restore_terminal();
                return Err(error.to_string());
            }
        };
        let previous = panic::take_hook();
        let previous_hook = Arc::new(Mutex::new(Some(previous)));
        let hook_previous = Arc::clone(&previous_hook);
        panic::set_hook(Box::new(move |info| {
            restore_terminal();
            let previous = hook_previous.lock().ok().and_then(|mut guard| guard.take());
            if let Some(previous) = previous {
                previous(info);
            }
        }));
        Ok(Self {
            terminal,
            previous_hook,
        })
    }

    fn terminal_mut(&mut self) -> &mut Terminal<CrosstermBackend<Stdout>> {
        &mut self.terminal
    }
}

impl Drop for TerminalSession {
    fn drop(&mut self) {
        restore_terminal();
        if let Some(previous) = self
            .previous_hook
            .lock()
            .ok()
            .and_then(|mut guard| guard.take())
        {
            panic::set_hook(previous);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::{Read, Write};
    use std::net::{Shutdown, TcpListener};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
    use std::thread::JoinHandle;

    fn temp_paths(prefix: &str) -> (OxidePaths, PathBuf) {
        let root = std::env::temp_dir().join(format!("{prefix}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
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
        paths.ensure().unwrap();
        (paths, root)
    }

    #[derive(Clone)]
    struct FakeReply {
        status: u16,
        body: String,
    }

    impl FakeReply {
        fn ok(body: impl Into<String>) -> Self {
            Self {
                status: 200,
                body: body.into(),
            }
        }
    }

    #[derive(Debug, Clone)]
    struct RecordedRequest {
        method: String,
        path: String,
        body: String,
    }

    struct FakeServer {
        url: String,
        stop: Arc<AtomicBool>,
        requests: Arc<Mutex<Vec<RecordedRequest>>>,
        handle: Option<JoinHandle<()>>,
    }

    impl FakeServer {
        fn start(meta_reply: FakeReply, load_reply: FakeReply) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake server");
            listener.set_nonblocking(true).expect("nonblocking");
            let address = listener.local_addr().expect("address");
            let stop = Arc::new(AtomicBool::new(false));
            let requests = Arc::new(Mutex::new(Vec::new()));
            let thread_stop = Arc::clone(&stop);
            let thread_requests = Arc::clone(&requests);
            let handle = std::thread::spawn(move || {
                let mut buffer = [0u8; 4096];
                while !thread_stop.load(AtomicOrdering::SeqCst) {
                    let Ok((mut stream, _)) = listener.accept() else {
                        std::thread::sleep(Duration::from_millis(5));
                        continue;
                    };
                    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                    let mut raw = Vec::new();
                    let mut header_end = None;
                    while header_end.is_none() {
                        match stream.read(&mut buffer) {
                            Ok(0) | Err(_) => break,
                            Ok(count) => {
                                raw.extend_from_slice(&buffer[..count]);
                                header_end = raw
                                    .windows(4)
                                    .position(|window| window == b"\r\n\r\n")
                                    .map(|index| index + 4);
                            }
                        }
                    }
                    let Some(header_end) = header_end else {
                        continue;
                    };
                    let header_text = String::from_utf8_lossy(&raw[..header_end]).into_owned();
                    let request_line = header_text.lines().next().unwrap_or("").to_owned();
                    let content_length = header_text
                        .lines()
                        .find_map(|line| {
                            let lower = line.to_ascii_lowercase();
                            lower
                                .strip_prefix("content-length:")
                                .and_then(|value| value.trim().parse::<usize>().ok())
                        })
                        .unwrap_or(0);
                    while raw.len() < header_end + content_length {
                        match stream.read(&mut buffer) {
                            Ok(0) | Err(_) => break,
                            Ok(count) => raw.extend_from_slice(&buffer[..count]),
                        }
                    }
                    let body = String::from_utf8_lossy(&raw[header_end..]).into_owned();
                    let mut parts = request_line.split_whitespace();
                    let method = parts.next().unwrap_or("").to_owned();
                    let path = parts.next().unwrap_or("").to_owned();
                    thread_requests
                        .lock()
                        .expect("requests")
                        .push(RecordedRequest {
                            method: method.clone(),
                            path: path.clone(),
                            body: body.clone(),
                        });
                    let reply = if path.ends_with("/models/load") {
                        &load_reply
                    } else {
                        &meta_reply
                    };
                    let response = format!(
                        "HTTP/1.1 {} Status\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        reply.status,
                        reply.body.len(),
                        reply.body
                    );
                    let _ = stream.write_all(response.as_bytes());
                    let _ = stream.flush();
                    let _ = stream.shutdown(Shutdown::Both);
                }
            });
            Self {
                url: format!("http://{address}"),
                stop,
                requests,
                handle: Some(handle),
            }
        }

        fn requests(&self) -> Vec<RecordedRequest> {
            self.requests.lock().expect("requests").clone()
        }
    }

    impl Drop for FakeServer {
        fn drop(&mut self) {
            self.stop.store(true, AtomicOrdering::SeqCst);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    #[test]
    fn spawn_model_prefers_explicit_then_last_then_first_discovered() {
        let (paths, root) = temp_paths("oxide-tui-spawn-model");
        let alpha = paths.models.join("Org/Alpha");
        let beta = paths.models.join("Other/Beta");
        fs::create_dir_all(&alpha).unwrap();
        fs::create_dir_all(&beta).unwrap();
        fs::write(alpha.join("config.json"), "{}").unwrap();
        fs::write(beta.join("config.json"), "{}").unwrap();

        let mut options = TuiOptions::default();
        assert_eq!(
            select_spawn_model(&options, &paths, None).as_deref(),
            Some("Org/Alpha")
        );
        assert_eq!(
            select_spawn_model(&options, &paths, Some("Other/Beta")).as_deref(),
            Some("Other/Beta")
        );
        assert_eq!(
            select_spawn_model(&options, &paths, Some("Missing/Model")).as_deref(),
            Some("Org/Alpha")
        );
        options.model = Some("Explicit/Override".into());
        assert_eq!(
            select_spawn_model(&options, &paths, Some("Other/Beta")).as_deref(),
            Some("Explicit/Override")
        );
        let _ = fs::remove_dir_all(&root);

        let (empty_paths, empty_root) = temp_paths("oxide-tui-spawn-empty");
        let empty = TuiOptions::default();
        assert!(select_spawn_model(&empty, &empty_paths, None).is_none());
        assert!(select_spawn_model(&empty, &empty_paths, Some("Missing/Model")).is_none());
        let _ = fs::remove_dir_all(&empty_root);
    }

    #[test]
    fn connect_rejects_invalid_server_url_and_missing_no_spawn_server() {
        let (paths, root) = temp_paths("oxide-tui-connect");
        let mut options = TuiOptions {
            server: Some("not-a-url".into()),
            ..TuiOptions::default()
        };
        let Err(error) = connect_client(&options, &paths, None) else {
            panic!("invalid URL must fail");
        };
        assert!(error.to_string().contains("invalid --server URL"));
        options.server = None;
        options.no_spawn = true;
        let Err(error) = connect_client(&options, &paths, None) else {
            panic!("missing server must fail");
        };
        assert!(error.to_string().contains("no live Oxide server found"));
        let _ = fs::remove_dir_all(&root);
    }

    fn model_paths(prefix: &str) -> (OxidePaths, PathBuf, String) {
        let (paths, root) = temp_paths(prefix);
        let model = paths.models.join("Org/Alpha");
        fs::create_dir_all(&model).unwrap();
        fs::write(model.join("config.json"), "{}").unwrap();
        let resolved = paths.resolve_model("Org/Alpha").unwrap();
        let path = resolved.path.display().to_string();
        (paths, root, path)
    }

    fn meta_reply(active_path: &str, active_status: &str) -> FakeReply {
        FakeReply::ok(format!(
            r#"{{"protocol":1,"status":"ready","phase":"ready","model":{{"id":"Org/Alpha","path":"{active_path}","status":"{active_status}","reasoning":false}}}}"#
        ))
    }

    #[test]
    fn connect_with_model_skips_load_when_active_path_matches() {
        let (paths, root, path) = model_paths("oxide-tui-connect-match");
        let server = FakeServer::start(
            meta_reply(&path, "ready"),
            FakeReply::ok(r#"{"protocol":1,"status":"ready","phase":"ready"}"#),
        );
        let options = TuiOptions {
            server: Some(server.url.clone()),
            model: Some("Org/Alpha".into()),
            ..TuiOptions::default()
        };
        connect_client(&options, &paths, None).expect("connect");
        let requests = server.requests();
        assert_eq!(requests.len(), 1, "{requests:?}");
        assert_eq!(requests[0].method, "GET");
        assert_eq!(requests[0].path, "/oxide/v1/meta");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn connect_with_model_loads_when_active_path_or_status_mismatches() {
        for (prefix, active_path, status) in [
            ("oxide-tui-connect-mismatch-path", "/other/model", "ready"),
            ("oxide-tui-connect-mismatch-status", "", "error"),
        ] {
            let (paths, root, path) = model_paths(prefix);
            let active = if active_path.is_empty() {
                &path
            } else {
                active_path
            };
            let server = FakeServer::start(
                meta_reply(active, status),
                FakeReply::ok(
                    r#"{"protocol":1,"status":"ready","phase":"ready","loaded":{"id":"Org/Alpha","path":"/tmp/model"}}"#,
                ),
            );
            let options = TuiOptions {
                server: Some(server.url.clone()),
                model: Some("Org/Alpha".into()),
                ..TuiOptions::default()
            };
            connect_client(&options, &paths, None).expect("connect and load");
            let requests = server.requests();
            assert_eq!(requests.len(), 2, "{requests:?}");
            assert_eq!(requests[0].path, "/oxide/v1/meta");
            assert_eq!(requests[1].method, "POST");
            assert_eq!(requests[1].path, "/oxide/v1/models/load");
            assert!(
                requests[1].body.contains("Org/Alpha"),
                "{:?}",
                requests[1].body
            );
            let _ = fs::remove_dir_all(&root);
        }
    }

    #[test]
    fn connect_with_model_surfaces_load_errors() {
        let (paths, root, path) = model_paths("oxide-tui-connect-load-error");
        let server = FakeServer::start(
            meta_reply(&path, "error"),
            FakeReply {
                status: 409,
                body: r#"{"error":{"message":"model busy"}}"#.into(),
            },
        );
        let options = TuiOptions {
            server: Some(server.url.clone()),
            model: Some("Org/Alpha".into()),
            ..TuiOptions::default()
        };
        let Err(error) = connect_client(&options, &paths, None) else {
            panic!("load error must surface");
        };
        let text = error.to_string();
        assert!(text.contains("409"), "{text}");
        assert!(text.contains("model busy"), "{text}");
        let _ = fs::remove_dir_all(&root);
    }
}
