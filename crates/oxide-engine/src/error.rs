//! Engine error type.

use oxide_io::IoError;
use oxide_metal::MetalError;

/// Anything that can fail above the kernel layer.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    /// Metal device or buffer failure.
    #[error(transparent)]
    Metal(#[from] MetalError),

    /// Model or config I/O failure.
    #[error(transparent)]
    Io(#[from] IoError),

    /// The requested model does not fit the configured budget.
    #[error("model needs {need} but only {have} is budgeted")]
    OverBudget {
        need: oxide_io::Bytes,
        have: oxide_io::Bytes,
    },

    /// A configuration value is inconsistent.
    #[error("invalid configuration: {0}")]
    Config(String),

    /// A logit dump is malformed or two dumps are incompatible.
    #[error("logit dump: {0}")]
    Logits(String),

    /// A quantisation format rejected a tensor.
    #[error(transparent)]
    Quant(#[from] oxide_quant::QuantError),

    /// JSON header or floor file could not be decoded.
    #[error(transparent)]
    Json(#[from] serde_json::Error),

    /// Host file access failed.
    #[error(transparent)]
    File(#[from] std::io::Error),
    /// A sealed reasoning trace could not be produced or opened.
    #[error(transparent)]
    Crypto(#[from] crate::crypto::CryptoError),

    /// A caller asked the loop to stop.
    #[error("cancelled")]
    Cancelled,
}

/// Result alias for the engine.
pub type Result<T> = std::result::Result<T, EngineError>;
