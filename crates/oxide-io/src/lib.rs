//! File formats, model discovery, and memory estimation.
//!
//! `oxide-io` never touches the GPU. It exposes memory-mapped shards that
//! `oxide-metal` can wrap in a no-copy `MTLBuffer`, plus header-only estimation
//! so a model can be sized before a single weight is read.

#![allow(unsafe_code)] // mmap wrappers; every block has a SAFETY note

mod cache;
mod config;
mod error;
mod estimate;
mod fingerprint;
pub mod fuzz;
pub mod gguf;
mod index;
pub mod pack;
mod paths;
mod residency;
mod safetensors;
mod size;
pub mod slab;
mod tokenizer;

pub use cache::{Cache, CacheEntry, CacheIndex, Discard, DiscardReason, Recovery};
pub use config::{LayerKind, ModelConfig, QuantizationConfig, is_vision_tensor};
pub use error::{IoError, Result};
pub use estimate::{
    Confidence, EstimateInput, FitClass, LoadEstimate, MemoryLimits, ResidencyClass,
    WeightBreakdown,
};
pub use fingerprint::{
    GraphFlags, ModelFingerprint, QuantFingerprint, StructureFingerprint, TensorCensus,
};
pub use gguf::{GgufFile, GgufTensor, GgufValue, is_gguf_path};
pub use index::{ModelIndex, TensorEntry};
pub use paths::{ModelEntry, ModelLookupError, OxidePaths, ResolvedModel, StoreKind};
pub use residency::{Family, ResidencyStrategy, Store, StorePlan, Tier};
pub use safetensors::{MappedFile, SafetensorsHeader, Shard, TensorInfo, TensorRef};
pub use size::parse_size;
pub use slab::{
    ExpertRecord, ExpertSlice, MAX_MANIFEST as MAX_SLAB_MANIFEST, Quant, SlabIndex, SlabReader,
    SlabTensor, checksum,
};
pub use tokenizer::{Tokenizer, TokenizerError};

/// Byte counts are shared vocabulary between I/O, the ledger and the UI.
pub use oxide_tensor::Bytes;
