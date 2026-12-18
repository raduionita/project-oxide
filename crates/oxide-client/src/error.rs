use thiserror::Error;

/// Errors returned by the Oxide client, discovery, and lifecycle helpers.
#[derive(Debug, Error)]
pub enum ClientError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("server returned HTTP {status}: {message}")]
    HttpStatus { status: u16, message: String },
    #[error("sse stream error: {0}")]
    Sse(String),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("oxide paths error: {0}")]
    Paths(#[from] oxide_io::IoError),
    #[error("model resolution failed: {0}")]
    Model(#[from] oxide_io::ModelLookupError),
    #[error("server unavailable: {0}")]
    Unavailable(String),
    #[error("startup lock failed: {0}")]
    Lock(String),
    #[error("failed to spawn oxide: {0}")]
    Spawn(String),
    #[error("server startup failed: {0}")]
    Startup(String),
    #[error("configuration error: {0}")]
    Config(String),
    #[error("completion stream cancelled")]
    Cancelled,
}
