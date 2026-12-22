//! Oxide inference engine.
//!
//! Phase 0 exposes the memory ledger and the shared snapshot every frontend
//! (CLI, TUI, GUI) renders. The graph engine, KV cache and scheduler land in
//! later phases.

#![deny(unsafe_code)]

pub mod cancel;
pub mod codepath;
pub mod crypto;
pub mod dflash2;
pub mod error;
pub mod executor;
pub mod expert;
pub mod governor;
pub mod graph;
pub mod graph_session;
pub mod graphs;
pub mod kv;
pub mod kv_gpu;
pub mod logits;
pub mod metrics;
pub mod mtp;
pub mod pipeline;
pub mod qwen4;
pub mod qwen4_gpu;
pub mod qwen4_qsa;
pub mod rand;
pub mod reasoning;
pub mod sampler;
pub mod session;
pub mod slots;
pub mod soak;
pub mod spec;
pub mod spill;
pub mod stats;

pub use cancel::CancelToken;
pub use codepath::{
    CodePath, Mismatch, Registry, RegistryKey, SelectionKind, SelectionReport, quant_plan,
    structural_variant,
};
pub use crypto::{CryptoError, ReasoningCipher, Sealed};
pub use error::{EngineError, Result};
pub use executor::{DenseCache, ExecError, Executor, ModelWeights, WeightSource};
pub use expert::{ExpertArena, ExpertCache, ExpertError, ExpertStore, Placement, SLOT_BYTES};
pub use governor::{
    AccountError, Governor, JetsamPlan, MemoryAccount, Pressure, ThermalPolicy, ThermalState,
};
pub use graph::{BufferId, BufferRole, BufferSpec, Graph, GraphError, Node, Op, Schedule};
pub use graph_session::{GraphSession, GraphSessionError};
pub use graphs::dense_attention;
pub use kv::{KVCapacity, KVError, KVStore, PAGE_TOKENS};
pub use logits::{Comparison, Gate, LogitDump, LogitHeader, LogitRecord, compare};
pub use metrics::{MemoryLedger, MemorySnapshot};
pub use pipeline::{
    HaltPolicy, LoopExecutor, LoopOutcome, LoopSpec, Mixer, PassSchedule, confidence,
    normalized_entropy,
};
pub use rand::Rng64;
pub use reasoning::{PostThinking, ReasoningConfig, ReasoningSplitter, Section, StreamChunk};
pub use sampler::{SampleError, Sampler, SamplerConfig};
pub use session::{ReferenceSession, SessionError, StopSequences};
pub use slots::{
    Admitted, Scheduler, Slot, SlotId, SlotProgress, SlotState, StepReport, TURN_QUANTUM,
};
pub use soak::{SoakConfig, SoakError, SoakReport, directory as soak_directory, run as soak};
pub use spec::{
    AcceptBackend, AcceptReport, BlockProposer, BlockVariant, Draft, DraftModelProposer,
    DraftSource, LanguageModel, MtpHead, MtpLayout, MtpProposer, NgramProposer, ProposalState,
    Proposer, RowCost, SpecAccept, SpecConfig, SpecDecoder, SpecStats, SyncAudit, SyncOp, Tree,
    TreeBudget, TreeNode, TreeProposal, TreeProposer, TreeVerifyCosts, Verifier,
};
pub use spill::{Lease, LeaseError, LeaseId, LeaseTable, SpillError, SpillStore, charged, kv_key};
pub use stats::{
    GenerationStats, LOG_FORMAT_VERSION, PhaseTimings, RunLog, RunRecord, hash_tokens,
    new_request_id, new_session_id, timestamp_ms,
};
