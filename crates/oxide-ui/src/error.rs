//! Errors surfaced by the UI host.

use thiserror::Error;

/// Failure while starting or driving the UI host.
#[derive(Debug, Error)]
pub enum UiError {
    /// Filesystem error.
    #[error("i/o error at {path}: {source}")]
    Io {
        /// Path that failed.
        path: std::path::PathBuf,
        /// Underlying error.
        #[source]
        source: std::io::Error,
    },
    /// Oxide path discovery or setup failed.
    #[error("oxide paths error: {0}")]
    Paths(#[from] oxide_io::IoError),
    /// Chat storage failed.
    #[error("chat storage error: {0}")]
    Chat(#[from] oxide_chats::ChatError),
    /// Configuration is invalid.
    #[error("invalid configuration: {0}")]
    Config(String),
    /// Random token generation failed.
    #[error("failed to generate auth token: {0}")]
    Random(String),
    /// Upstream HTTP client could not be created.
    #[error("failed to build upstream client: {0}")]
    Client(String),
    /// The listener could not bind.
    #[error("cannot bind {address}: {source}")]
    Bind {
        /// Requested bind address.
        address: std::net::SocketAddr,
        /// Underlying error.
        #[source]
        source: std::io::Error,
    },
    /// Opening the browser failed.
    #[error("failed to open browser: {0}")]
    Browser(String),
}

impl UiError {
    pub(crate) fn io(path: impl Into<std::path::PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }
}
