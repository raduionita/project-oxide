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
mod index;
mod paths;
mod safetensors;
mod size;
mod slab;
mod tokenizer;

pub use cache::{Cache, CacheEntry, CacheIndex, Discard, DiscardReason, Recovery};
pub use config::{LayerKind, ModelConfig, QuantizationConfig};
pub use error::{IoError, Result};
pub use estimate::{
    Confidence, EstimateInput, FitClass, LoadEstimate, ResidencyClass, WeightBreakdown,
};
pub use fingerprint::{ModelFingerprint, QuantFingerprint, StructureFingerprint, TensorCensus};
pub use index::{ModelIndex, TensorEntry};
pub use paths::{ModelEntry, OxidePaths, StoreKind};
pub use safetensors::{MappedFile, SafetensorsHeader, Shard, TensorInfo, TensorRef};
pub use size::parse_size;
pub use slab::{MAX_MANIFEST as MAX_SLAB_MANIFEST, SlabIndex, SlabTensor, checksum};
pub use tokenizer::{Tokenizer, TokenizerError};

/// Byte counts are shared vocabulary between I/O, the ledger and the UI.
pub use oxide_tensor::Bytes;
