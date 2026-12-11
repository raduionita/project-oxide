//! Metal device access for Oxide.
//!
//! This crate is the only place in the workspace that talks to Objective-C.
//! Everything above it sees plain Rust types: a [`Device`], [`Buffer`]s over
//! unified memory, compiled [`ComputePipeline`]s, a capability report, and the
//! copy-bandwidth probe every later phase is measured against.
//!
//! Phase 0 scope: device probe, shared and no-copy buffers, heaps, residency
//! sets, command submission, shader loading, and pipeline creation.

#![allow(unsafe_code)] // objc2 FFI; every block has a SAFETY note

mod archive;
mod bench;
mod buffer;
mod device;
mod error;
mod event;
mod heap;
mod icb;
mod library;
mod memory;
mod pipeline;
mod queue;
mod residency;

pub use archive::PipelineArchive;
pub use bench::{CopyBench, copy_bandwidth};
pub use buffer::Buffer;
pub use device::{Device, DeviceInfo, GpuFamily};
pub use error::{MetalError, Result};
pub use event::SharedEvent;
pub use heap::Heap;
pub use icb::IndirectCommandBuffer;
pub use library::{Function, Library};
pub use memory::{MemoryInfo, available_memory, page_size, physical_memory, resident_memory};
pub use pipeline::ComputePipeline;
pub use queue::{BlitEncoder, CommandBuffer, CommandQueue, CommandStatus, ComputeEncoder};
pub use residency::ResidencySet;
