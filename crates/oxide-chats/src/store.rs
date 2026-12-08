use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};

use crate::error::ChatError;
use crate::model::{
    AssistantDelta, CHAT_VERSION, Chat, ChatSummary, ChatWarning, Message, MessageState, Recent,
    Recovery, Role, Usage, derive_title,
};
use crate::util::{atomic_write, io_error, now_ms};

const INDEX_FILE: &str = "index.json";
const INDEX_VERSION: u32 = 1;
const STALE_LOCK_AGE: Duration = Duration::from_secs(60);
const LOCK_RETRIES: u32 = 400;
const LOCK_RETRY_DELAY: Duration = Duration::from_millis(5);
const MAX_ID_LEN: usize = 128;

/// Persistent store for chat documents and their recent index.
#[derive(Debug, Clone)]
pub struct ChatStore {
    dir: PathBuf,
}

/// Removes the held lock file when a scoped operation ends.
struct LockGuard {
    path: PathBuf,
}

impl Drop for LockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct IndexFile {
    version: u32,
    chats: Vec<ChatSummary>,
}

impl ChatStore {
    /// Opens or creates a store rooted at `dir`.
    pub fn new(dir: impl AsRef<Path>) -> Result<Self, ChatError> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir).map_err(|e| io_error(&dir, e))?;
        Ok(Self { dir })
    }

    /// Opens the default store under `~/.oxide/chats`.
    pub fn default_store() -> Result<Self, ChatError> {
        let paths = oxide_io::OxidePaths::discover()?;
        Self::new(paths.chats)
    }

    /// Returns the root directory of this store.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Creates an empty chat and persists it at revision one.
    pub fn create_chat(&self, model: Option<&str>) -> Result<Chat, ChatError> {
        let mut chat = Chat::new(model);
        self.save(&mut chat)?;
        Ok(chat)
    }

    /// Creates a chat whose first turn is a user message and derived title.
    pub fn create_with_user(
        &self,
        model: Option<&str>,
        user_text: &str,
    ) -> Result<Chat, ChatError> {
        let mut chat = Chat::new(model);
        chat.title = derive_title(user_text);
        chat.messages.push(Message::user(user_text));
        self.save(&mut chat)?;
        Ok(chat)
    }

    /// Loads a chat by id without mutating streaming state.
    pub fn load(&self, id: &str) -> Result<Chat, ChatError> {
        validate_id(id)?;
        self.read_chat_required(id)
    }

    /// Saves a chat with an optimistic revision check, bumping its revision.
    ///
    /// A missing file accepts only revision zero. A mismatched revision returns
    /// [`ChatError::Conflict`] carrying the current disk chat.
    pub fn save(&self, chat: &mut Chat) -> Result<(), ChatError> {
        validate_id(&chat.id)?;
        if chat.version != CHAT_VERSION {
            return Err(ChatError::UnsupportedVersion {
                found: chat.version,
                supported: CHAT_VERSION,
            });
        }
        let _guard = self.acquire_lock(&chat.id)?;
        self.save_locked(chat)?;
        self.invalidate_index();
        Ok(())
    }

    /// Runs a fallible mutation under the chat lock and persists it.
    pub fn update<F>(&self, id: &str, f: F) -> Result<Chat, ChatError>
    where
        F: FnOnce(&mut Chat) -> Result<(), ChatError>,
    {
        self.with_chat(id, f).map(|(chat, ())| chat)
    }

    /// Like [`Self::update`] but returns the callback value as well.
    ///
    /// Locks the chat, reloads it from disk, applies `f`, increments the
    /// revision and timestamp, then writes atomically. Callback errors or
    /// conflicts leave the stored file untouched.
    pub fn with_chat<F, R>(&self, id: &str, f: F) -> Result<(Chat, R), ChatError>
    where
        F: FnOnce(&mut Chat) -> Result<R, ChatError>,
    {
        validate_id(id)?;
        let _guard = self.acquire_lock(id)?;
        let mut chat = self.read_chat_required(id)?;
        let value = f(&mut chat)?;
        chat.id = id.to_string();
        chat.version = CHAT_VERSION;
        chat.revision += 1;
        chat.updated_at = now_ms();
        self.write_chat(&chat)?;
        self.invalidate_index();
        Ok((chat, value))
    }

    /// Deletes a chat file and invalidates the recent index.
    pub fn delete(&self, id: &str) -> Result<(), ChatError> {
        validate_id(id)?;
        let _guard = self.acquire_lock(id)?;
        let path = self.chat_path(id);
        match fs::remove_file(&path) {
            Ok(()) => {
                self.invalidate_index();
                Ok(())
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                Err(ChatError::NotFound(id.to_string()))
            }
            Err(e) => Err(io_error(&path, e)),
        }
    }

    /// Returns recent chats with warnings for skipped corrupt or future files.
    ///
    /// Always scans chat files so the visible listing is correct, then rebuilds
    /// `index.json` when it is missing, corrupt, or differs from the scan.
    pub fn recent(&self) -> Result<Recent, ChatError> {
        let recent = self.scan()?;
        self.refresh_index(&recent.chats)?;
        Ok(recent)
    }

    /// Returns only the recent chat summaries.
    ///
    /// Use [`Self::recent`] when skipped-file warnings are needed.
    pub fn list_recent(&self) -> Result<Vec<ChatSummary>, ChatError> {
        Ok(self.recent()?.chats)
    }

    /// Appends a completed user message and persists it before submission.
    pub fn append_user_message(&self, chat_id: &str, content: &str) -> Result<Message, ChatError> {
        let (_, message) = self.with_chat(chat_id, |chat| {
            let first_user = !chat.messages.iter().any(|m| m.role == Role::User);
            let message = Message::user(content);
            if first_user {
                chat.title = derive_title(content);
            }
            chat.messages.push(message.clone());
            Ok(message)
        })?;
        Ok(message)
    }

    /// Starts a streaming assistant message and saves the checkpoint.
    pub fn begin_assistant(
        &self,
        chat_id: &str,
        model: Option<&str>,
        reasoning_effort: Option<&str>,
    ) -> Result<Message, ChatError> {
        let (_, message) = self.with_chat(chat_id, |chat| {
            let resolved_model = model.map(str::to_owned).or_else(|| chat.model.clone());
            let resolved_effort = reasoning_effort
                .map(str::to_owned)
                .or_else(|| Some(chat.reasoning.clone()));
            let message = Message::assistant(resolved_model, resolved_effort);
            chat.messages.push(message.clone());
            Ok(message)
        })?;
        Ok(message)
    }

    /// Replaces a streaming assistant message with a full checkpoint snapshot.
    pub fn set_assistant_checkpoint(
        &self,
        chat_id: &str,
        message_id: &str,
        content: &str,
        reasoning: &str,
    ) -> Result<Message, ChatError> {
        let (_, message) = self.with_chat(chat_id, |chat| {
            let index = find_message(chat, message_id)?;
            let chat_id = chat.id.clone();
            let message = &mut chat.messages[index];
            ensure_assistant(chat_id, message_id, message)?;
            message.content = content.to_string();
            message.reasoning = reasoning.to_string();
            message.updated_at = now_ms();
            Ok(message.clone())
        })?;
        Ok(message)
    }

    /// Appends reasoning and content deltas to a streaming message and saves.
    pub fn append_assistant_delta(
        &self,
        chat_id: &str,
        message_id: &str,
        delta: AssistantDelta<'_>,
    ) -> Result<Message, ChatError> {
        let (_, message) = self.with_chat(chat_id, |chat| {
            let index = find_message(chat, message_id)?;
            let chat_id = chat.id.clone();
            let message = &mut chat.messages[index];
            ensure_assistant(chat_id, message_id, message)?;
            message.reasoning.push_str(delta.reasoning);
            message.content.push_str(delta.content);
            message.updated_at = now_ms();
            Ok(message.clone())
        })?;
        Ok(message)
    }

    /// Finishes an assistant message with final state, usage, and error.
    pub fn finish_assistant(
        &self,
        chat_id: &str,
        message_id: &str,
        usage: Option<Usage>,
        state: MessageState,
        error: Option<String>,
    ) -> Result<Message, ChatError> {
        let (_, message) = self.with_chat(chat_id, |chat| {
            let index = find_message(chat, message_id)?;
            let chat_id = chat.id.clone();
            let message = &mut chat.messages[index];
            ensure_assistant(chat_id, message_id, message)?;
            message.usage = usage;
            message.state = state;
            message.error = error;
            message.updated_at = now_ms();
            Ok(message.clone())
        })?;
        Ok(message)
    }

    /// Marks an assistant message complete with optional usage.
    pub fn complete_message(
        &self,
        chat_id: &str,
        message_id: &str,
        usage: Option<Usage>,
    ) -> Result<Message, ChatError> {
        self.finish_assistant(chat_id, message_id, usage, MessageState::Complete, None)
    }

    /// Marks one streaming assistant message as interrupted.
    pub fn mark_interrupted(&self, chat_id: &str, message_id: &str) -> Result<Message, ChatError> {
        validate_id(chat_id)?;
        let _guard = self.acquire_lock(chat_id)?;
        let mut chat = self.read_chat_required(chat_id)?;
        let index = find_message(&chat, message_id)?;
        ensure_assistant(chat_id.to_string(), message_id, &chat.messages[index])?;
        if chat.messages[index].state == MessageState::Streaming {
            let now = now_ms();
            chat.messages[index].state = MessageState::Interrupted;
            chat.messages[index].updated_at = now;
            chat.revision += 1;
            chat.updated_at = now;
            self.write_chat(&chat)?;
            self.invalidate_index();
        }
        Ok(chat.messages[index].clone())
    }

    /// Converts every streaming message in one chat to interrupted.
    pub fn recover_interrupted(&self, id: &str) -> Result<Chat, ChatError> {
        validate_id(id)?;
        let _guard = self.acquire_lock(id)?;
        let mut chat = self.read_chat_required(id)?;
        let now = now_ms();
        let mut changed = false;
        for message in &mut chat.messages {
            if message.state == MessageState::Streaming {
                message.state = MessageState::Interrupted;
                message.updated_at = now;
                changed = true;
            }
        }
        if changed {
            chat.revision += 1;
            chat.updated_at = now;
            self.write_chat(&chat)?;
            self.invalidate_index();
        }
        Ok(chat)
    }

    /// Recovers all chats, skipping corrupt or unsupported files with warnings.
    pub fn recover_all(&self) -> Result<Recovery, ChatError> {
        let recent = self.scan()?;
        let mut chats = Vec::new();
        let mut messages_interrupted = 0usize;
        for summary in &recent.chats {
            let chat = match self.load(&summary.id) {
                Ok(chat) => chat,
                Err(
                    ChatError::NotFound(_)
                    | ChatError::Corrupt { .. }
                    | ChatError::UnsupportedVersion { .. },
                ) => continue,
                Err(e) => return Err(e),
            };
            if !chat.is_streaming() {
                continue;
            }
            let streaming = chat
                .messages
                .iter()
                .filter(|message| message.state == MessageState::Streaming)
                .count();
            match self.recover_interrupted(&summary.id) {
                Ok(updated) => {
                    let remaining = updated
                        .messages
                        .iter()
                        .filter(|message| message.state == MessageState::Streaming)
                        .count();
                    let recovered = streaming.saturating_sub(remaining);
                    if recovered > 0 {
                        chats.push(summary.id.clone());
                        messages_interrupted += recovered;
                    }
                }
                Err(ChatError::NotFound(_)) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(Recovery {
            chats,
            messages_interrupted,
            warnings: recent.warnings,
        })
    }

    fn save_locked(&self, chat: &mut Chat) -> Result<(), ChatError> {
        if let Some(current) = self.read_chat_file(&chat.id)? {
            if current.revision != chat.revision {
                return Err(ChatError::Conflict {
                    expected: chat.revision,
                    current_revision: current.revision,
                    current: Box::new(current),
                });
            }
            chat.revision = current.revision + 1;
        } else if chat.revision != 0 {
            return Err(ChatError::NotFound(chat.id.clone()));
        } else {
            chat.revision = 1;
        }
        chat.version = CHAT_VERSION;
        chat.updated_at = now_ms();
        self.write_chat(chat)
    }

    fn chat_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    fn lock_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.lock"))
    }

    fn acquire_lock(&self, id: &str) -> Result<LockGuard, ChatError> {
        let path = self.lock_path(id);
        for attempt in 0..LOCK_RETRIES {
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut file) => {
                    let _ = writeln!(file, "{}", std::process::id());
                    return Ok(LockGuard { path });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    // Drop locks left behind by crashed writers once they age out.
                    if let Ok(metadata) = fs::metadata(&path) {
                        if let Ok(modified) = metadata.modified() {
                            let stale = SystemTime::now()
                                .duration_since(modified)
                                .is_ok_and(|age| age >= STALE_LOCK_AGE);
                            if stale {
                                let _ = fs::remove_file(&path);
                                continue;
                            }
                        }
                    }
                    if attempt + 1 == LOCK_RETRIES {
                        return Err(ChatError::Locked(id.to_string()));
                    }
                    thread::sleep(LOCK_RETRY_DELAY);
                }
                Err(e) => return Err(io_error(&path, e)),
            }
        }
        Err(ChatError::Locked(id.to_string()))
    }

    fn read_chat_required(&self, id: &str) -> Result<Chat, ChatError> {
        self.read_chat_file(id)?
            .ok_or_else(|| ChatError::NotFound(id.to_string()))
    }

    fn read_chat_file(&self, id: &str) -> Result<Option<Chat>, ChatError> {
        let path = self.chat_path(id);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(io_error(&path, e)),
        };
        parse_chat(id, &bytes).map(Some)
    }

    fn write_chat(&self, chat: &Chat) -> Result<(), ChatError> {
        let mut bytes = serde_json::to_vec_pretty(chat)?;
        bytes.push(b'\n');
        atomic_write(&self.chat_path(&chat.id), &bytes)
    }

    fn scan(&self) -> Result<Recent, ChatError> {
        let entries = match fs::read_dir(&self.dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Recent::default()),
            Err(e) => return Err(io_error(&self.dir, e)),
        };
        let mut files = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|e| io_error(&self.dir, e))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if skip_scan_file(&name) {
                continue;
            }
            let has_json_ext = Path::new(&name)
                .extension()
                .is_some_and(|ext| ext == "json");
            if !has_json_ext {
                continue;
            }
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(stem) = name.strip_suffix(".json") else {
                continue;
            };
            if stem.is_empty() {
                continue;
            }
            let stem = stem.to_string();
            files.push((name, stem, path));
        }
        files.sort_by(|a, b| a.0.cmp(&b.0));

        let mut chats = Vec::new();
        let mut warnings = Vec::new();
        for (file, stem, path) in files {
            let bytes = match fs::read(&path) {
                Ok(bytes) => bytes,
                Err(e) => {
                    warnings.push(ChatWarning {
                        file,
                        message: e.to_string(),
                    });
                    continue;
                }
            };
            match parse_chat(&stem, &bytes) {
                Ok(chat) => {
                    // A renamed file cannot be loaded by its summary id, so skip it.
                    if chat.id != stem {
                        warnings.push(ChatWarning {
                            file,
                            message: format!("chat id `{}` does not match file name", chat.id),
                        });
                        continue;
                    }
                    chats.push(ChatSummary::from_chat(&chat));
                }
                Err(e) => warnings.push(ChatWarning {
                    file,
                    message: e.to_string(),
                }),
            }
        }
        chats.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| b.id.cmp(&a.id))
        });
        Ok(Recent { chats, warnings })
    }

    fn refresh_index(&self, chats: &[ChatSummary]) -> Result<(), ChatError> {
        let path = self.dir.join(INDEX_FILE);
        if let Ok(bytes) = fs::read(&path) {
            if let Ok(existing) = serde_json::from_slice::<IndexFile>(&bytes) {
                if existing.version == INDEX_VERSION && existing.chats == chats {
                    return Ok(());
                }
            }
        }
        let index = IndexFile {
            version: INDEX_VERSION,
            chats: chats.to_vec(),
        };
        let mut bytes = serde_json::to_vec_pretty(&index)?;
        bytes.push(b'\n');
        atomic_write(&path, &bytes)
    }

    fn invalidate_index(&self) {
        let _ = fs::remove_file(self.dir.join(INDEX_FILE));
    }
}

fn parse_chat(id: &str, bytes: &[u8]) -> Result<Chat, ChatError> {
    let chat: Chat = serde_json::from_slice(bytes).map_err(|e| ChatError::Corrupt {
        id: id.to_string(),
        message: e.to_string(),
    })?;
    if chat.version != CHAT_VERSION {
        return Err(ChatError::UnsupportedVersion {
            found: chat.version,
            supported: CHAT_VERSION,
        });
    }
    Ok(chat)
}

fn validate_id(id: &str) -> Result<(), ChatError> {
    let valid = !id.is_empty()
        && id.len() <= MAX_ID_LEN
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    if valid {
        Ok(())
    } else {
        Err(ChatError::InvalidId(id.to_string()))
    }
}

fn skip_scan_file(name: &str) -> bool {
    let is_lock = Path::new(name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("lock"));
    name.starts_with('.') || name == INDEX_FILE || is_lock || name.contains(".tmp-")
}

fn find_message(chat: &Chat, message_id: &str) -> Result<usize, ChatError> {
    chat.messages
        .iter()
        .position(|message| message.id == message_id)
        .ok_or_else(|| ChatError::MessageNotFound {
            chat_id: chat.id.clone(),
            message_id: message_id.to_string(),
        })
}

fn ensure_assistant(chat_id: String, message_id: &str, message: &Message) -> Result<(), ChatError> {
    if message.role == Role::Assistant {
        Ok(())
    } else {
        Err(ChatError::NotAssistant {
            chat_id,
            message_id: message_id.to_string(),
        })
    }
}
