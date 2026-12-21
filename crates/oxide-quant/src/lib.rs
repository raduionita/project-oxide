//! Quantization schemes and their CPU references.
//!
//! Every GPU quantized kernel is validated against something in this crate
//! first. The modules are deliberately small and deterministic: a format is a
//! packing rule plus the arithmetic that reads it, and nothing here knows about
//! Metal.
//!
//! - [`affine`]: block affine quantization at 2/4/6/8 bits and the reference
//!   GEMV for each.
//! - [`ladder`]: what each tier costs in bytes and in logits.

#![deny(unsafe_code)]

pub mod affine;
pub mod ggml;
pub mod kvcodec;
pub mod ladder;
pub mod plan;

pub use affine::{Affine, QuantError, Quantized, values_per_word};
pub use ggml::{GgmlError, GgmlType};
pub use kvcodec::{AffineKv, Int8Kv, KvCodec, KvCodecError, KvStream, TurboKv, TurboVariant};
pub use plan::{ModuleClass, QuantPlan, Scheme};
