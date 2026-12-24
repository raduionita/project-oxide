//! Unified-memory buffers.
//!
//! Every buffer here is `MTLResourceStorageModeShared`: on Apple Silicon the
//! CPU and GPU see the same bytes, so there is no upload step and no staging
//! copy. Tensors are (buffer, offset, shape) triples over these.

use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLPurgeableState, MTLResource, MTLResourceOptions};

use crate::device::Device;
use crate::error::{MetalError, Result};
use crate::memory::page_size;

/// A shared-storage Metal buffer.
pub struct Buffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
}

impl Buffer {
    /// Wrap a driver allocation. Used by heaps and the device.
    pub(crate) fn from_raw(raw: Retained<ProtocolObject<dyn MTLBuffer>>, len: usize) -> Self {
        Self { raw, len }
    }

    /// Length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Marks the backing pages empty so the driver can reclaim them.
    pub fn release_pages(&self) {
        self.raw.setPurgeableState(MTLPurgeableState::Empty);
    }

    /// Whether the buffer is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Byte view of the unified memory.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `contents` is valid for `len` bytes for the lifetime of the
        // buffer, and `StorageModeShared` makes it CPU-readable. The borrow is
        // tied to `&self`, so no `&mut` view can alias it.
        unsafe { std::slice::from_raw_parts(self.raw.contents().as_ptr().cast::<u8>(), self.len) }
    }

    /// Mutable byte view of the unified memory.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as `as_slice`, with the exclusive borrow guaranteeing no
        // aliasing CPU access. The GPU must not be reading this buffer while
        // the borrow is live; callers uphold that by encoding only after the
        // write completes.
        unsafe {
            std::slice::from_raw_parts_mut(self.raw.contents().as_ptr().cast::<u8>(), self.len)
        }
    }

    /// Fill with a byte value (debug and bandwidth probes).
    pub fn fill(&mut self, value: u8) {
        self.as_mut_slice().fill(value);
    }

    /// Address of the first byte, for kernels and checks.
    #[must_use]
    pub fn as_ptr(&self) -> *const u8 {
        self.raw.contents().as_ptr().cast::<u8>()
    }

    /// The underlying Objective-C object. Used by sibling modules only.
    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }
}

impl Clone for Buffer {
    fn clone(&self) -> Self {
        Self {
            raw: self.raw.clone(),
            len: self.len,
        }
    }
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer")
            .field("len", &self.len)
            .field("ptr", &format_args!("{:p}", self.as_ptr()))
            .finish_non_exhaustive()
    }
}

impl Device {
    /// Allocate a shared buffer of `len` bytes.
    pub fn allocate(&self, len: usize) -> Result<Buffer> {
        let raw = self
            .raw()
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or(MetalError::Allocation { bytes: len })?;
        Ok(Buffer { raw, len })
    }

    /// Allocate a buffer and fill it through a GPU blit so the pages stay out of host RSS.
    pub fn upload(&self, bytes: &[u8]) -> Result<Buffer> {
        if bytes.is_empty() {
            return self.allocate(1);
        }
        // Small tensors skip staging; their resident pages are negligible.
        if bytes.len() <= 256 * 1024 {
            let mut buffer = self.allocate(bytes.len())?;
            buffer.as_mut_slice().copy_from_slice(bytes);
            return Ok(buffer);
        }
        let mut dst = self.allocate(bytes.len())?;
        let queue = self.cached_queue()?;
        const CHUNK: usize = 32 << 20;
        let stage_len = bytes.len().min(CHUNK).next_multiple_of(4);
        let mut stage = self.allocate(stage_len)?;
        let mut offset = 0usize;
        while offset < bytes.len() {
            let take = (bytes.len() - offset).min(CHUNK);
            let aligned = take & !3;
            if aligned > 0 {
                stage.as_mut_slice()[..aligned].copy_from_slice(&bytes[offset..offset + aligned]);
                let command = queue.command_buffer()?;
                {
                    let encoder = command.blit()?;
                    encoder.copy(&stage, 0, &dst, offset, aligned)?;
                }
                command.commit();
                command.wait_until_completed();
                command.check()?;
                offset += aligned;
            }
            // Metal blits need four-byte multiples, so the last few bytes go through the mapping.
            if aligned < take {
                dst.as_mut_slice()[offset..offset + take]
                    .copy_from_slice(&bytes[offset..offset + take]);
                offset += take;
            }
        }
        Ok(dst)
    }

    /// Wrap an existing page-aligned mapping without copying.
    ///
    /// # Safety
    ///
    /// `ptr` must point to at least `len` readable/writable bytes that stay
    /// mapped and unmodified in address for the entire lifetime of the returned
    /// buffer. Oxide uses this exclusively for read-only weight mappings, whose
    /// `MappedFile` is kept alive alongside the buffer.
    pub unsafe fn wrap_no_copy(&self, ptr: NonNull<c_void>, len: usize) -> Result<Buffer> {
        let page = page_size();
        if page == 0 || ptr.as_ptr() as usize % page != 0 || len % page != 0 {
            return Err(MetalError::NoCopyMisaligned {
                ptr: ptr.as_ptr() as usize,
                len,
                page,
            });
        }
        // SAFETY: the caller guarantees the mapping and its lifetime; passing a
        // `None` deallocator means Metal never frees memory it does not own.
        let raw = unsafe {
            self.raw()
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    ptr,
                    len,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }
        .ok_or(MetalError::Allocation { bytes: len })?;
        Ok(Buffer { raw, len })
    }
}

// SAFETY: Metal buffers are immutable handles with thread-safe access; shared
// storage is synchronized by the command queue's ordering, not by Rust.
unsafe impl Send for Buffer {}
// SAFETY: as above; callers still use `&mut` for CPU writes.
unsafe impl Sync for Buffer {}
