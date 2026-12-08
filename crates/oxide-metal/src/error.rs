//! Error type for Metal and host-memory operations.

use std::path::PathBuf;

/// Everything that can go wrong below the engine.
#[derive(Debug, thiserror::Error)]
pub enum MetalError {
    /// No Metal device is available (headless VM, unsupported host).
    #[error("no Metal device available")]
    NoDevice,

    /// A buffer allocation was refused by the driver.
    #[error("could not allocate {bytes} byte MTLBuffer")]
    Allocation { bytes: usize },

    /// The device would not create a command queue.
    #[error("could not create a Metal command queue")]
    CommandQueue,

    /// The device would not create a shared event.
    #[error("could not create a Metal shared event")]
    SharedEvent,

    /// A command buffer could not be created or encoded.
    #[error("Metal command buffer failed: {0}")]
    CommandBuffer(&'static str),

    /// The GPU reported an error after completion.
    #[error("GPU execution failed: {0}")]
    Gpu(String),

    /// A no-copy buffer was requested with a pointer or length the driver rejects.
    #[error("no-copy buffer needs page alignment: ptr={ptr:#x} len={len} page={page}")]
    NoCopyMisaligned { ptr: usize, len: usize, page: usize },

    /// A `metallib` could not be loaded.
    #[error("could not load metallib: {0}")]
    Library(String),

    /// A shader entry point was not present in the library.
    #[error("shader function not found: {0}")]
    FunctionNotFound(String),

    /// Pipeline creation failed.
    #[error("compute pipeline creation failed: {0}")]
    Pipeline(String),

    /// A binary archive could not be created, populated or written.
    #[error("binary archive failed: {0}")]
    Archive(String),

    /// A heap could not be created or sub-allocated.
    #[error("could not allocate {bytes} bytes from a Metal heap")]
    Heap { bytes: usize },

    /// A residency set operation failed.
    #[error("residency set failed: {0}")]
    Residency(String),

    /// A sysctl read failed.
    #[error("sysctl {name}: {reason}")]
    Sysctl { name: &'static str, reason: String },

    /// A file could not be located.
    #[error("not found: {}", .0.display())]
    NotFound(PathBuf),
}

/// Result alias used across the crate.
pub type Result<T> = std::result::Result<T, MetalError>;
