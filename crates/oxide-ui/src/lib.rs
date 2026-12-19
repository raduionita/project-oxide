//! Shared UI host, embedded web assets and Oxide design tokens.
//!
//! The host binds only `127.0.0.1` on an ephemeral port, requires a random
//! per-launch token for every request, serves explicit embedded assets with a
//! strict CSP, persists chats and settings through `oxide-chats`, and proxies a
//! fixed set of inference endpoints including streaming stateless completion.

#![deny(unsafe_code)]

mod assets;
mod auth;
mod complete;
mod control;
mod error;
mod host;
mod palette;
mod proxy;
mod routes;
mod state;

pub use auth::{CONTENT_SECURITY_POLICY, COOKIE_NAME, MAX_BODY_BYTES};
pub use error::UiError;
pub use host::{UiHost, UiHostConfig, UiHostInfo};
pub use palette::{
    AA_NORMAL, ACCENT, BACKGROUND, BORDER, CSS_TOKENS, DANGER, MUTED, PALETTE, Palette, RAISED,
    REASONING, Rgb, SELECTION, SUCCESS, SURFACE, TEXT, WARNING,
};
pub use routes::REASONING_LEVELS;
pub use state::{
    DEFAULT_SERVER_URL, discover_runtime_url, normalize_server_url, resolve_server_url,
};
