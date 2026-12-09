//! The window's interface.
//!
//! [`ipc`] is the whole contract: typed commands in, typed events out, both
//! serialisable and both tested without a webview. [`tauri_shell`] is the thin
//! adapter that exposes those handlers as Tauri commands; it is compiled only
//! with the `tauri-shell` feature so the default build stays fast and headless.

#![deny(unsafe_code)]

pub mod ipc;

#[cfg(feature = "tauri-shell")]
pub mod tauri_shell;

pub use ipc::{
    AcceptanceView, Backend, ChatMessage, Command, Event, ExpertView, IpcError, KvView, MemoryView,
    ModelInfo, Snapshot, TreeNodeView, TreeView, download_warning, size_label, snap_context,
};
