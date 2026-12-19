//! Typed client, runtime discovery, and process lifecycle for Oxide servers.
//!
//! The crate talks to the loopback HTTP API exposed by `oxide serve`, discovers
//! live servers through `~/.oxide/run/server-<port>.json`, and spawns or attaches
//! to a server while keeping ownership explicit.

#![deny(unsafe_code)]

mod client;
mod control;
mod discovery;
mod error;
mod http;
mod lifecycle;
mod serve;
mod sse;
mod types;

pub use client::{Client, CompletionChannel};
pub use control::{ServerController, ServerStatus};
pub use discovery::{
    DiscoveredServer, find_server, find_server_with_options, list_servers,
    list_servers_with_options, list_servers_with_timeout, probe_base_url_with_key,
    runtime_file_path,
};
pub use error::ClientError;
pub use lifecycle::ClientConfig;
pub use serve::ServeConfig;
pub use sse::{SseFrame, SseParser};
pub use types::{
    ActiveModel, Capabilities, CompletionDone, CompletionEvent, CompletionRequest,
    CompletionResult, CompletionUsage, EngineInfo, LiveUsage, LoadRequest, LoadResult,
    LoadedModelInfo, MemoryUsage, Message, Meta, ModelInfo, ModelsResponse, RuntimeInfo, Usage,
    UsageCounters, UsageSnapshot, UsageTotals,
};
