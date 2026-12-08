use std::path::PathBuf;

use thiserror::Error;

/// Errors produced while reading checkpoints and estimating memory.
#[derive(Debug, Error)]
pub enum IoError {
    #[error("i/o error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("invalid safetensors header in {path}: {reason}")]
    Header { path: PathBuf, reason: String },

    #[error("invalid json in {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error("invalid config: {0}")]
    Config(String),

    #[error("unsupported dtype {0}")]
    Dtype(String),

    #[error("model not found: {0}")]
    NotFound(PathBuf),
}

impl IoError {
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }
}

/// Convenience result alias.
pub type Result<T> = std::result::Result<T, IoError>;
