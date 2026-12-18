use std::path::PathBuf;

use thiserror::Error;

use crate::model::Chat;

/// Errors returned by chat storage and settings persistence.
#[derive(Debug, Error)]
pub enum ChatError {
    #[error("i/o error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("oxide paths error: {0}")]
    Paths(#[from] oxide_io::IoError),
    #[error("chat not found: {0}")]
    NotFound(String),
    #[error("message {message_id} not found in chat {chat_id}")]
    MessageNotFound { chat_id: String, message_id: String },
    #[error("message {message_id} in chat {chat_id} is not an assistant message")]
    NotAssistant { chat_id: String, message_id: String },
    #[error("invalid chat id: {0}")]
    InvalidId(String),
    #[error("unsupported chat version {found}; supported version is {supported}")]
    UnsupportedVersion { found: u32, supported: u32 },
    #[error("corrupt chat {id}: {message}")]
    Corrupt { id: String, message: String },
    #[error("chat revision conflict: expected {expected}, current {current_revision}")]
    Conflict {
        expected: u64,
        current_revision: u64,
        current: Box<Chat>,
    },
    #[error("chat {0} is locked")]
    Locked(String),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}
