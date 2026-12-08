//! Oxide inference engine.
//!
//! Phase 0 exposes the memory ledger and the shared snapshot every frontend
//! (CLI, TUI, GUI) renders. The graph engine, KV cache and scheduler land in
//! later phases.

#![deny(unsafe_code)]

pub mod error;
pub mod logits;
pub mod metrics;

pub use error::{EngineError, Result};
pub use logits::{Comparison, Gate, LogitDump, LogitHeader, LogitRecord, compare};
pub use metrics::{MemoryLedger, MemorySnapshot};
