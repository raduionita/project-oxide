//! Residency sets.
//!
//! `MTLResidencySet` is the M3+ primitive that tells the driver which
//! allocations must stay resident. Oxide puts dense weights in a set and drops
//! residency under memory pressure instead of letting the VM fight the GPU.

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::{MTLDevice, MTLResidencySet, MTLResidencySetDescriptor};

use crate::buffer::Buffer;
use crate::device::Device;
use crate::error::{MetalError, Result};

/// A set of allocations the driver will keep resident.
pub struct ResidencySet {
    raw: Retained<ProtocolObject<dyn MTLResidencySet>>,
}

impl Device {
    /// Create a residency set sized for `capacity` allocations.
    pub fn residency_set(&self, capacity: usize) -> Result<ResidencySet> {
        let descriptor = MTLResidencySetDescriptor::new();
        // SAFETY: `initialCapacity` is only a hint; a non-zero value avoids
        // repeated reallocation while weights are registered.
        unsafe { descriptor.setInitialCapacity(capacity.max(1)) };
        let raw = self
            .raw()
            .newResidencySetWithDescriptor_error(&descriptor)
            .map_err(|error| MetalError::Residency(format!("{error:?}")))?;
        Ok(ResidencySet { raw })
    }
}

impl ResidencySet {
    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLResidencySet> {
        &self.raw
    }

    /// Add a buffer to the set. Call [`commit`](Self::commit) afterwards.
    pub fn add(&self, buffer: &Buffer) {
        let allocation: *const AnyObject = std::ptr::from_ref(buffer.raw()).cast();
        // SAFETY: `MTLBuffer` conforms to `MTLAllocation`; objc2 does not expose
        // the protocol upcast, so the pointer is passed through directly.
        unsafe {
            let _: () = objc2::msg_send![&*self.raw, addAllocation: allocation];
        }
    }

    /// Remove a buffer from the set.
    pub fn remove(&self, buffer: &Buffer) {
        let allocation: *const AnyObject = std::ptr::from_ref(buffer.raw()).cast();
        // SAFETY: see `add`.
        unsafe {
            let _: () = objc2::msg_send![&*self.raw, removeAllocation: allocation];
        }
    }

    /// Publish pending changes to the driver.
    pub fn commit(&self) {
        self.raw.commit();
    }

    /// Ask the driver to make the set resident.
    pub fn request(&self) {
        self.raw.requestResidency();
    }

    /// Release residency, allowing the driver to reclaim the pages.
    pub fn end(&self) {
        self.raw.endResidency();
    }

    /// Bytes covered by the set.
    #[must_use]
    pub fn allocated_size(&self) -> u64 {
        self.raw.allocatedSize()
    }

    /// Number of allocations in the set.
    #[must_use]
    pub fn len(&self) -> usize {
        self.raw.allocationCount()
    }

    /// Whether the set is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl std::fmt::Debug for ResidencySet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResidencySet")
            .field("allocations", &self.len())
            .field("bytes", &self.allocated_size())
            .finish_non_exhaustive()
    }
}
