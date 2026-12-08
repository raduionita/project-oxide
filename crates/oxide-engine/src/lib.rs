//! Oxide inference engine.
//!
//! Phase 0 exposes the memory ledger and the shared snapshot every frontend
//! (CLI, TUI, GUI) renders. The graph engine, KV cache and scheduler land in
//! later phases.

#![deny(unsafe_code)]

pub mod codepath;
pub mod error;
pub mod executor;
pub mod graph;
pub mod graph_session;
pub mod graphs;
pub mod kv;
pub mod logits;
pub mod metrics;
pub mod rand;
pub mod sampler;
pub mod session;

pub use codepath::{
    CodePath, Mismatch, Registry, RegistryKey, SelectionKind, SelectionReport, quant_plan,
    structural_variant,
};
pub use error::{EngineError, Result};
pub use executor::{DenseCache, ExecError, Executor, ModelWeights, WeightSource};
pub use graph::{BufferId, BufferRole, BufferSpec, Graph, GraphError, Node, Op, Schedule};
pub use graph_session::{GraphSession, GraphSessionError};
pub use graphs::dense_attention;
pub use kv::{KVCapacity, KVError, KVStore, PAGE_TOKENS};
pub use logits::{Comparison, Gate, LogitDump, LogitHeader, LogitRecord, compare};
pub use metrics::{MemoryLedger, MemorySnapshot};
pub use rand::Rng64;
pub use sampler::{SampleError, Sampler, SamplerConfig};
pub use session::{ReferenceSession, SessionError, StopSequences};
