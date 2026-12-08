//! Core tensor metadata for Oxide.
//!
//! This crate is deliberately free of Metal and I/O concerns: it defines the
//! vocabulary (`DType`, `Shape`, `Strides`, quantization metadata) used by the
//! loader, the kernels and the engine.

#![deny(unsafe_code)]

mod bytes;
mod dtype;
mod quant;
mod shape;

pub use bytes::Bytes;
pub use dtype::DType;
pub use quant::{QuantMode, Quantization};
pub use shape::{Layout, Shape, Strides};
