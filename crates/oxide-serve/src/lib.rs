//! The serving layer: HTTP dialects over one engine actor.
//!
//! Three wire dialects share one engine. They differ in framing, not in
//! capability: every route ends up as a [`Generate`] submitted to the actor, and
//! every stream is a sequence of [`Event`]s rendered into that dialect's SSE
//! shape.

pub mod engine;
pub mod http;
pub mod loader;
pub mod log;
mod reasoning;
pub mod server;
pub mod wire;

pub use engine::{
    Counters, Decoder, Draft, Encoder, Engine, EngineConfig, EngineHandle, Event, FinishReason,
    Generate, SharedModel, Status,
};
pub use http::{
    AppState, ChatTemplate, ServeConfig, router, serve, serve_blocking, serve_server,
    serve_server_blocking,
};
pub use loader::{LoadError, LoadRequest, LoadedModel, load_model};
pub use reasoning::{ReasoningLevel, ThinkingMode};
pub use server::{LoadDefaults, Phase, RequestLease, Server, ServerError};
pub use wire::{Dialect, WireError};
