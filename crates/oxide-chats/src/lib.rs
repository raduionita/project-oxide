//! Frontend-owned chat persistence and settings for Oxide.
//!
//! Chats live as one versioned JSON file per chat under `~/.oxide/chats`, with
//! a derived `index.json` for recent-first listings. Settings live in
//! `~/.oxide/settings.json`. All writes are atomic, per-chat mutations are
//! serialized through lock files, and saves carry optimistic revisions so a
//! stale frontend reload reports a conflict instead of overwriting newer data.

#![deny(unsafe_code)]

mod error;
mod model;
mod settings;
mod store;
mod util;

pub use error::ChatError;
pub use model::{
    AssistantDelta, CHAT_VERSION, Chat, ChatSummary, ChatWarning, DEFAULT_REASONING, Message,
    MessageState, NEW_CHAT_TITLE, Recent, Recovery, Role, Usage, derive_title,
};
pub use settings::{SETTINGS_VERSION, Settings};
pub use store::ChatStore;
