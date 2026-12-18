//! Background network, streaming and persistence worker.
//!
//! The render thread only sees bounded channels: it sends commands with
//! `try_send` and drains events once per frame. Network polls, SSE streams and
//! storage writes all run on this thread and its blocking pool.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use oxide_chats::{ChatError, ChatStore, MessageState, Recent, Settings, Usage as ChatUsage};
use oxide_client::{
    Client, ClientError, CompletionChannel, CompletionEvent, CompletionRequest, CompletionResult,
    LoadResult, Meta, ModelsResponse, Usage as ServerUsage, list_servers,
};
use tokio::sync::{mpsc, oneshot};

use crate::tui::state::{DeltaKind, LinkState};

/// Capacity of the render-to-worker command channel.
pub const COMMAND_CAPACITY: usize = 64;
/// Capacity of the worker-to-render event channel.
pub const EVENT_CAPACITY: usize = 512;
/// Capacity of the storage operation channel.
pub const PERSIST_CAPACITY: usize = 128;

const POLL_INTERVAL: Duration = Duration::from_secs(1);

/// Side effects the UI asks the worker to perform.
#[derive(Debug)]
pub enum Command {
    /// Refresh metadata and usage immediately.
    Refresh,
    /// Load a model by id or query.
    LoadModel {
        /// Model id or query.
        model: String,
    },
    /// Start a streaming completion.
    Complete {
        /// UI request id.
        id: u64,
        /// Typed completion request.
        request: CompletionRequest,
    },
    /// Cancel a streaming completion.
    Cancel {
        /// UI request id.
        id: u64,
    },
}

/// Events delivered from the worker to the render thread.
#[derive(Debug)]
pub enum Event {
    /// Connection state changed.
    Link {
        /// Current link state.
        state: LinkState,
        /// Server URL.
        url: String,
        /// Whether the worker owns the server process.
        owned: bool,
    },
    /// Fresh metadata.
    Meta(Meta),
    /// Fresh model catalog.
    Models(ModelsResponse),
    /// Model catalog fetch failed.
    ModelsError(String),
    /// Fresh live usage.
    Usage(ServerUsage),
    /// Model load started.
    ModelLoading {
        /// Requested model.
        model: String,
    },
    /// Model load succeeded.
    ModelLoaded {
        /// Loaded model.
        model: String,
        /// Updated metadata.
        meta: Meta,
    },
    /// Model load failed.
    ModelLoadFailed {
        /// Requested model.
        model: String,
        /// Error message.
        message: String,
    },
    /// Streaming text delta.
    Delta {
        /// UI request id.
        id: u64,
        /// Delta stream.
        kind: DeltaKind,
        /// Text chunk.
        text: String,
    },
    /// Completion finished successfully.
    CompletionDone {
        /// UI request id.
        id: u64,
        /// Collected completion result.
        result: CompletionResult,
    },
    /// Completion ended with failure, cancel or disconnect.
    CompletionFailed {
        /// UI request id.
        id: u64,
        /// Error message.
        message: String,
        /// Whether the failure looks like a server disconnect.
        disconnected: bool,
        /// Whether the user cancelled the request.
        cancelled: bool,
    },
    /// Repository-wide recent listing after a storage change.
    Recent(Recent),
    /// Storage operation failed.
    PersistError(String),
}

/// Storage operations executed off the render thread.
#[derive(Debug)]
pub enum PersistOp {
    /// Replace the streaming assistant checkpoint contents.
    Checkpoint {
        /// Stored chat id.
        chat_id: String,
        /// Assistant message id.
        message_id: String,
        /// Full content snapshot.
        content: String,
        /// Full reasoning snapshot.
        reasoning: String,
    },
    /// Finish an assistant message and optionally refresh the sessions list.
    Finish {
        /// Stored chat id.
        chat_id: String,
        /// Assistant message id.
        message_id: String,
        /// Final usage.
        usage: Option<ChatUsage>,
        /// Final message state.
        state: MessageState,
        /// Final error label.
        error: Option<String>,
        /// Whether to emit a fresh recent listing.
        refresh_sessions: bool,
    },
    /// Save frontend preferences.
    SaveSettings(Settings),
    /// Read the recent listing.
    RefreshSessions,
}

/// Handle held by the render thread.
pub struct BackendHandle {
    commands: Option<mpsc::Sender<Command>>,
    events: mpsc::Receiver<Event>,
    persist: Option<mpsc::Sender<PersistOp>>,
    join: Option<JoinHandle<()>>,
}

impl BackendHandle {
    /// Starts the worker thread and its Tokio runtime.
    pub fn spawn(
        client: Client,
        paths: oxide_io::OxidePaths,
        store: ChatStore,
        port: u16,
        discover_on_reconnect: bool,
    ) -> std::io::Result<Self> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(std::io::Error::other)?;
        let (command_tx, command_rx) = mpsc::channel(COMMAND_CAPACITY);
        let (event_tx, event_rx) = mpsc::channel(EVENT_CAPACITY);
        let (persist_tx, persist_rx) = mpsc::channel(PERSIST_CAPACITY);
        let settings_path = paths.settings.clone();
        let join = thread::Builder::new()
            .name("oxide-tui-net".into())
            .spawn(move || {
                let final_client = runtime.block_on(async move {
                    let persist_task = tokio::spawn(persist_loop(
                        store,
                        settings_path,
                        persist_rx,
                        event_tx.clone(),
                    ));
                    let final_client = network_loop(
                        client,
                        ReconnectConfig {
                            paths,
                            port,
                            discover: discover_on_reconnect,
                        },
                        command_rx,
                        event_tx,
                    )
                    .await;
                    let _ = persist_task.await;
                    final_client
                });
                drop(runtime);
                // Attached clients are no-ops here; only owned children stop.
                if final_client.is_owner() {
                    let _ = final_client.shutdown();
                }
            })?;
        Ok(Self {
            commands: Some(command_tx),
            events: event_rx,
            persist: Some(persist_tx),
            join: Some(join),
        })
    }

    /// Sends a command without blocking the render thread.
    pub fn try_command(&self, command: Command) -> bool {
        self.commands
            .as_ref()
            .is_some_and(|sender| sender.try_send(command).is_ok())
    }

    /// Queues a storage operation without blocking the render thread.
    pub fn try_persist(&self, operation: PersistOp) -> bool {
        self.persist
            .as_ref()
            .is_some_and(|sender| sender.try_send(operation).is_ok())
    }

    /// Drains one worker event if present.
    pub fn try_recv(&mut self) -> Option<Event> {
        self.events.try_recv().ok()
    }

    /// Stops the worker, draining queued persistence operations and shutting
    /// down an owned server.
    pub fn close(mut self) {
        self.drop_channels();
        self.join_worker();
    }

    fn drop_channels(&mut self) {
        self.commands.take();
        self.persist.take();
    }

    fn join_worker(&mut self) {
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for BackendHandle {
    fn drop(&mut self) {
        self.drop_channels();
        self.join_worker();
    }
}

struct ReconnectConfig {
    paths: oxide_io::OxidePaths,
    port: u16,
    discover: bool,
}

enum RefreshKind {
    Full,
    Poll,
}

struct RefreshOutcome {
    url: String,
    meta: Result<Meta, ClientError>,
    models: Option<Result<ModelsResponse, ClientError>>,
    usage: Option<Result<ServerUsage, ClientError>>,
}

#[allow(clippy::large_enum_variant)]
enum Internal {
    Refresh(RefreshOutcome),
    LoadDone {
        model: String,
        result: Result<LoadResult, ClientError>,
        snapshot: Option<RefreshOutcome>,
    },
    Completion {
        id: u64,
        result: Result<CompletionResult, ClientError>,
    },
    Reconnect(Option<Client>),
}

fn is_disconnect_error(error: &ClientError) -> bool {
    matches!(error, ClientError::Http(_) | ClientError::Io(_))
}

async fn fetch_refresh(client: &Client, kind: RefreshKind) -> RefreshOutcome {
    let url = client.server_url().to_owned();
    match client.meta().await {
        Ok(meta) => {
            let (models, usage) = match kind {
                RefreshKind::Full => {
                    let models = client.models().await;
                    let usage = client.usage().await;
                    (Some(models), Some(usage))
                }
                RefreshKind::Poll => (None, Some(client.usage().await)),
            };
            RefreshOutcome {
                url,
                meta: Ok(meta),
                models,
                usage,
            }
        }
        Err(error) => RefreshOutcome {
            url,
            meta: Err(error),
            models: None,
            usage: None,
        },
    }
}

fn spawn_refresh(
    client: &Client,
    kind: RefreshKind,
    internal_tx: &mpsc::Sender<Internal>,
    in_flight: &mut bool,
) {
    *in_flight = true;
    let client = client.clone();
    let internal_tx = internal_tx.clone();
    tokio::spawn(async move {
        let outcome = fetch_refresh(&client, kind).await;
        let _ = internal_tx.send(Internal::Refresh(outcome)).await;
    });
}

async fn find_other_server(
    client: &Client,
    paths: &oxide_io::OxidePaths,
    port: u16,
) -> Option<Client> {
    let mut servers = list_servers(paths).await.ok()?;
    servers.sort_by_key(|server| (server.runtime.port != port, server.runtime.port));
    for server in servers {
        if server.base_url == client.server_url() {
            continue;
        }
        let Ok(candidate) = Client::attach(&server.base_url) else {
            continue;
        };
        if candidate.meta().await.is_ok() {
            return Some(candidate);
        }
    }
    None
}

async fn emit_sidecars(
    models: Option<&Result<ModelsResponse, ClientError>>,
    usage: Option<&Result<ServerUsage, ClientError>>,
    event_tx: &mpsc::Sender<Event>,
) {
    if let Some(models) = models {
        match models {
            Ok(models) => {
                let _ = event_tx.send(Event::Models(models.clone())).await;
            }
            Err(error) => {
                let _ = event_tx.send(Event::ModelsError(error.to_string())).await;
            }
        }
    }
    if let Some(Ok(usage)) = usage {
        let _ = event_tx.send(Event::Usage(usage.clone())).await;
    }
}

async fn network_loop(
    mut client: Client,
    config: ReconnectConfig,
    mut command_rx: mpsc::Receiver<Command>,
    event_tx: mpsc::Sender<Event>,
) -> Client {
    let mut online = true;
    let mut refresh_in_flight = false;
    let mut reconnect_in_flight = false;
    let mut loading_in_flight = false;
    let mut active: HashMap<u64, oneshot::Sender<()>> = HashMap::new();
    let (internal_tx, mut internal_rx) = mpsc::channel::<Internal>(COMMAND_CAPACITY);
    let mut ticker = tokio::time::interval(POLL_INTERVAL);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    spawn_refresh(
        &client,
        RefreshKind::Full,
        &internal_tx,
        &mut refresh_in_flight,
    );
    loop {
        tokio::select! {
            command = command_rx.recv() => {
                let Some(command) = command else {
                    break;
                };
                match command {
                    Command::Refresh => {
                        if !refresh_in_flight {
                            let kind = if online { RefreshKind::Poll } else { RefreshKind::Full };
                            spawn_refresh(&client, kind, &internal_tx, &mut refresh_in_flight);
                        }
                    }
                    Command::LoadModel { model } => {
                        if loading_in_flight {
                            let _ = event_tx
                                .send(Event::ModelLoadFailed {
                                    model,
                                    message: "a model load is already in progress".into(),
                                })
                                .await;
                        } else {
                            loading_in_flight = true;
                            let _ = event_tx
                                .send(Event::ModelLoading { model: model.clone() })
                                .await;
                            let client_clone = client.clone();
                            let internal_tx = internal_tx.clone();
                            tokio::spawn(async move {
                                let result = client_clone.load_model(&model, None, None).await;
                                let snapshot = if result.is_ok() {
                                    Some(fetch_refresh(&client_clone, RefreshKind::Full).await)
                                } else {
                                    None
                                };
                                let _ = internal_tx
                                    .send(Internal::LoadDone { model, result, snapshot })
                                    .await;
                            });
                        }
                    }
                    Command::Complete { id, request } => {
                        let client_clone = client.clone();
                        let internal_tx = internal_tx.clone();
                        let delta_tx = event_tx.clone();
                        let (cancel_tx, mut cancel_rx) = oneshot::channel::<()>();
                        active.insert(id, cancel_tx);
                        tokio::spawn(async move {
                            let CompletionChannel { mut events, handle } =
                                client_clone.complete_channel(request);
                            let mut cancelled = false;
                            loop {
                                tokio::select! {
                                    _ = &mut cancel_rx => {
                                        cancelled = true;
                                        break;
                                    }
                                    event = events.recv() => {
                                        match event {
                                            Some(CompletionEvent::Reasoning(text)) => {
                                                if delta_tx
                                                    .send(Event::Delta { id, kind: DeltaKind::Reasoning, text })
                                                    .await
                                                    .is_err()
                                                {
                                                    cancelled = true;
                                                    break;
                                                }
                                            }
                                            Some(CompletionEvent::Content(text)) => {
                                                if delta_tx
                                                    .send(Event::Delta { id, kind: DeltaKind::Content, text })
                                                    .await
                                                    .is_err()
                                                {
                                                    cancelled = true;
                                                    break;
                                                }
                                            }
                                            Some(CompletionEvent::Usage(_) | CompletionEvent::Done(_)) => {}
                                            None => break,
                                        }
                                    }
                                }
                            }
                            if cancelled {
                                drop(events);
                                handle.abort();
                                let _ = internal_tx
                                    .send(Internal::Completion {
                                        id,
                                        result: Err(ClientError::Cancelled),
                                    })
                                    .await;
                            } else {
                                drop(events);
                                let result = match handle.await {
                                    Ok(result) => result,
                                    Err(error) => {
                                        Err(ClientError::Unavailable(format!(
                                            "completion task failed: {error}"
                                        )))
                                    }
                                };
                                let _ = internal_tx
                                    .send(Internal::Completion { id, result })
                                    .await;
                            }
                        });
                    }
                    Command::Cancel { id } => {
                        if let Some(cancel_tx) = active.remove(&id) {
                            let _ = cancel_tx.send(());
                        }
                    }
                }
            }
            internal = internal_rx.recv() => {
                let Some(internal) = internal else {
                    continue;
                };
                match internal {
                    Internal::Refresh(outcome) => {
                        refresh_in_flight = false;
                        let RefreshOutcome {
                            url,
                            meta,
                            models,
                            usage,
                        } = outcome;
                        if url != client.server_url() {
                            continue;
                        }
                        match meta {
                            Ok(meta) => {
                                if !online {
                                    online = true;
                                    let _ = event_tx
                                        .send(Event::Link {
                                            state: LinkState::Online,
                                            url: client.server_url().to_owned(),
                                            owned: client.is_owner(),
                                        })
                                        .await;
                                }
                                let _ = event_tx.send(Event::Meta(meta)).await;
                                emit_sidecars(models.as_ref(), usage.as_ref(), &event_tx).await;
                            }
                            Err(error) => {
                                if online {
                                    online = false;
                                    let _ = event_tx
                                        .send(Event::Link {
                                            state: LinkState::Reconnecting {
                                                detail: error.to_string(),
                                            },
                                            url: client.server_url().to_owned(),
                                            owned: client.is_owner(),
                                        })
                                        .await;
                                }
                            }
                        }
                    }
                    Internal::LoadDone { model, result, snapshot } => {
                        loading_in_flight = false;
                        match result {
                            Ok(loaded) => {
                                if !online {
                                    online = true;
                                    let _ = event_tx
                                        .send(Event::Link {
                                            state: LinkState::Online,
                                            url: client.server_url().to_owned(),
                                            owned: client.is_owner(),
                                        })
                                        .await;
                                }
                                let meta = loaded.meta.clone();
                                let _ = event_tx
                                    .send(Event::ModelLoaded { model, meta })
                                    .await;
                                if let Some(snapshot) = snapshot {
                                    emit_sidecars(
                                        snapshot.models.as_ref(),
                                        snapshot.usage.as_ref(),
                                        &event_tx,
                                    )
                                    .await;
                                }
                            }
                            Err(error) => {
                                let disconnected = is_disconnect_error(&error);
                                let message = error.to_string();
                                if disconnected && online {
                                    online = false;
                                    let _ = event_tx
                                        .send(Event::Link {
                                            state: LinkState::Reconnecting {
                                                detail: message.clone(),
                                            },
                                            url: client.server_url().to_owned(),
                                            owned: client.is_owner(),
                                        })
                                        .await;
                                }
                                let _ = event_tx
                                    .send(Event::ModelLoadFailed { model, message })
                                    .await;
                            }
                        }
                    }
                    Internal::Completion { id, result } => {
                        active.remove(&id);
                        match result {
                            Ok(result) => {
                                let _ = event_tx
                                    .send(Event::CompletionDone { id, result })
                                    .await;
                            }
                            Err(ClientError::Cancelled) => {
                                let _ = event_tx
                                    .send(Event::CompletionFailed {
                                        id,
                                        message: "cancelled".into(),
                                        disconnected: false,
                                        cancelled: true,
                                    })
                                    .await;
                            }
                            Err(error) => {
                                let disconnected = is_disconnect_error(&error);
                                let message = error.to_string();
                                if disconnected && online {
                                    online = false;
                                    let _ = event_tx
                                        .send(Event::Link {
                                            state: LinkState::Reconnecting {
                                                detail: message.clone(),
                                            },
                                            url: client.server_url().to_owned(),
                                            owned: client.is_owner(),
                                        })
                                        .await;
                                }
                                let _ = event_tx
                                    .send(Event::CompletionFailed {
                                        id,
                                        message,
                                        disconnected,
                                        cancelled: false,
                                    })
                                    .await;
                            }
                        }
                    }
                    Internal::Reconnect(outcome) => {
                        reconnect_in_flight = false;
                        if let Some(new_client) = outcome {
                            let old = std::mem::replace(&mut client, new_client);
                            drop(old);
                            online = false;
                            let _ = event_tx
                                .send(Event::Link {
                                    state: LinkState::Reconnecting {
                                        detail: "discovered another live server".into(),
                                    },
                                    url: client.server_url().to_owned(),
                                    owned: client.is_owner(),
                                })
                                .await;
                            if !refresh_in_flight {
                                spawn_refresh(
                                    &client,
                                    RefreshKind::Full,
                                    &internal_tx,
                                    &mut refresh_in_flight,
                                );
                            }
                        }
                    }
                }
            }
            _ = ticker.tick() => {
                if !refresh_in_flight {
                    let kind = if online { RefreshKind::Poll } else { RefreshKind::Full };
                    spawn_refresh(&client, kind, &internal_tx, &mut refresh_in_flight);
                }
                if !online && config.discover && !reconnect_in_flight {
                    reconnect_in_flight = true;
                    let client_clone = client.clone();
                    let paths = config.paths.clone();
                    let port = config.port;
                    let internal_tx = internal_tx.clone();
                    tokio::spawn(async move {
                        let found = find_other_server(&client_clone, &paths, port).await;
                        let _ = internal_tx.send(Internal::Reconnect(found)).await;
                    });
                }
            }
        }
    }
    for (_, cancel_tx) in active {
        let _ = cancel_tx.send(());
    }
    client
}

async fn persist_loop(
    store: ChatStore,
    settings_path: PathBuf,
    mut persist_rx: mpsc::Receiver<PersistOp>,
    event_tx: mpsc::Sender<Event>,
) {
    while let Some(operation) = persist_rx.recv().await {
        let store = store.clone();
        let settings_path = settings_path.clone();
        let result =
            tokio::task::spawn_blocking(move || apply_persist(&store, &settings_path, operation))
                .await;
        match result {
            Ok(Ok(Some(recent))) => {
                let _ = event_tx.send(Event::Recent(recent)).await;
            }
            Ok(Ok(None)) => {}
            Ok(Err(error)) => {
                let _ = event_tx.send(Event::PersistError(error.to_string())).await;
            }
            Err(error) => {
                let _ = event_tx
                    .send(Event::PersistError(format!("storage task failed: {error}")))
                    .await;
            }
        }
    }
}

fn apply_persist(
    store: &ChatStore,
    settings_path: &Path,
    operation: PersistOp,
) -> Result<Option<Recent>, ChatError> {
    match operation {
        PersistOp::Checkpoint {
            chat_id,
            message_id,
            content,
            reasoning,
        } => {
            store.set_assistant_checkpoint(&chat_id, &message_id, &content, &reasoning)?;
            Ok(None)
        }
        PersistOp::Finish {
            chat_id,
            message_id,
            usage,
            state,
            error,
            refresh_sessions,
        } => {
            store.finish_assistant(&chat_id, &message_id, usage, state, error)?;
            if refresh_sessions {
                Ok(Some(store.recent()?))
            } else {
                Ok(None)
            }
        }
        PersistOp::SaveSettings(settings) => {
            settings.save(settings_path)?;
            Ok(None)
        }
        PersistOp::RefreshSessions => Ok(Some(store.recent()?)),
    }
}
