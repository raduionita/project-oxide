//! Heaps for scratch and KV storage.
//!
//! Allocating a fresh `MTLBuffer` per step is the classic Apple-GPU mistake:
//! the driver serialises and the pages churn. Oxide allocates one heap sized
//! to the budget and sub-allocates per-slot buffers from it.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLDevice, MTLHeap, MTLHeapDescriptor, MTLResourceOptions, MTLStorageMode};

use crate::buffer::Buffer;
use crate::device::Device;
use crate::error::{MetalError, Result};

/// A device heap backed by unified memory.
pub struct Heap {
    raw: Retained<ProtocolObject<dyn MTLHeap>>,
}

impl Device {
    /// Create a heap of `size` bytes.
    pub fn heap(&self, size: usize) -> Result<Heap> {
        let descriptor = MTLHeapDescriptor::new();
        descriptor.setSize(size);
        descriptor.setStorageMode(MTLStorageMode::Shared);
        let raw = self
            .raw()
            .newHeapWithDescriptor(&descriptor)
            .ok_or(MetalError::Heap { bytes: size })?;
        Ok(Heap { raw })
    }
}

impl Heap {
    /// Largest allocation still available at `alignment`.
    #[must_use]
    pub fn max_available(&self, alignment: usize) -> usize {
        self.raw.maxAvailableSizeWithAlignment(alignment)
    }

    /// Total size of the heap.
    #[must_use]
    pub fn size(&self) -> usize {
        self.raw.size()
    }

    /// Allocate a shared buffer from this heap.
    pub fn allocate(&self, len: usize) -> Result<Buffer> {
        let raw = self
            .raw
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or(MetalError::Heap { bytes: len })?;
        Ok(Buffer::from_raw(raw, len))
    }
}

impl std::fmt::Debug for Heap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Heap")
            .field("size", &self.size())
            .finish_non_exhaustive()
    }
}
