//! Command queues, command buffers, and the two encoders Oxide uses.
//!
//! One queue per engine. A command buffer is encoded on the CPU, committed
//! once, and waited on by the engine actor. Every GPU submission goes through
//! here so timing and error handling stay in one place.

use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputeCommandEncoder, MTLDevice, MTLResidencySet, MTLResource,
    MTLResourceUsage, MTLSize,
};

use crate::buffer::Buffer;
use crate::device::Device;
use crate::error::{MetalError, Result};
use crate::event::SharedEvent;
use crate::icb::IndirectCommandBuffer;
use crate::pipeline::ComputePipeline;

/// Widest binding run the encoder can hand the driver in one call.
const MAX_BIND_RUN: usize = 64;

/// A command queue owning the GPU's submission order.
pub struct CommandQueue {
    raw: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

impl Device {
    /// Create the engine's single command queue.
    ///
    /// # Errors
    /// Returns [`MetalError::CommandQueue`] when the driver refuses.
    pub fn command_queue(&self) -> Result<CommandQueue> {
        let raw = self
            .raw()
            .newCommandQueue()
            .ok_or(MetalError::CommandQueue)?;
        Ok(CommandQueue { raw })
    }
}

impl CommandQueue {
    /// Keep a residency set resident for every command in this queue.
    pub fn add_residency_set(&self, set: &crate::ResidencySet) {
        let raw: &ProtocolObject<dyn MTLResidencySet> = set.raw();
        self.raw.addResidencySet(raw);
    }

    /// Stop keeping a residency set resident for commands in this queue.
    pub fn remove_residency_set(&self, set: &crate::ResidencySet) {
        let raw: &ProtocolObject<dyn MTLResidencySet> = set.raw();
        self.raw.removeResidencySet(raw);
    }

    /// Start encoding a new command buffer.
    pub fn command_buffer(&self) -> Result<CommandBuffer> {
        let raw = self
            .raw
            .commandBuffer()
            .ok_or(MetalError::CommandBuffer("could not create command buffer"))?;
        Ok(CommandBuffer { raw })
    }
}

impl std::fmt::Debug for CommandQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommandQueue").finish_non_exhaustive()
    }
}

/// A single submission. Commit once, then wait or attach work via events.
pub struct CommandBuffer {
    raw: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl CommandBuffer {
    /// Open a compute encoder. Only one encoder may be open at a time.
    pub fn compute(&self) -> Result<ComputeEncoder<'_>> {
        let raw = self
            .raw
            .computeCommandEncoder()
            .ok_or(MetalError::CommandBuffer(
                "could not create compute encoder",
            ))?;
        Ok(ComputeEncoder { raw, _buffer: self })
    }

    /// Open a blit encoder for copies and fills.
    pub fn blit(&self) -> Result<BlitEncoder<'_>> {
        let raw = self
            .raw
            .blitCommandEncoder()
            .ok_or(MetalError::CommandBuffer("could not create blit encoder"))?;
        Ok(BlitEncoder { raw, _buffer: self })
    }

    /// Make every later command in this buffer wait for `value` on `event`.
    pub fn encode_wait(&self, event: &SharedEvent, value: u64) {
        let event: &ProtocolObject<dyn objc2_metal::MTLEvent> = event.raw().as_ref();
        // No encoder is open here, as the API requires.
        self.raw.encodeWaitForEvent_value(event, value);
    }

    /// Signal `event` with `value` once this buffer's work is done.
    pub fn encode_signal(&self, event: &SharedEvent, value: u64) {
        let event: &ProtocolObject<dyn objc2_metal::MTLEvent> = event.raw().as_ref();
        // No encoder is open here, as the API requires.
        self.raw.encodeSignalEvent_value(event, value);
    }

    /// Submit the buffer to the queue.
    pub fn commit(&self) {
        self.raw.commit();
    }

    /// Block until the GPU has finished. Engine actors call this once per step.
    pub fn wait_until_completed(&self) {
        self.raw.waitUntilCompleted();
    }

    /// Current lifecycle state.
    #[must_use]
    pub fn status(&self) -> CommandStatus {
        let status = self.raw.status();
        if status == MTLCommandBufferStatus::NotEnqueued {
            CommandStatus::NotEnqueued
        } else if status == MTLCommandBufferStatus::Enqueued {
            CommandStatus::Enqueued
        } else if status == MTLCommandBufferStatus::Committed {
            CommandStatus::Committed
        } else if status == MTLCommandBufferStatus::Scheduled {
            CommandStatus::Scheduled
        } else if status == MTLCommandBufferStatus::Completed {
            CommandStatus::Completed
        } else {
            CommandStatus::Error
        }
    }

    /// GPU execution time in seconds, from the driver's own timestamps.
    #[must_use]
    pub fn gpu_seconds(&self) -> f64 {
        let start = self.raw.GPUStartTime();
        let end = self.raw.GPUEndTime();
        if end > start { end - start } else { 0.0 }
    }

    /// Human-readable driver error, if the buffer failed.
    #[must_use]
    pub fn error(&self) -> Option<String> {
        self.raw.error().map(|error| format!("{error:?}"))
    }

    /// Fail with the driver's error if the buffer did not complete.
    pub fn check(&self) -> Result<()> {
        match self.status() {
            CommandStatus::Completed => Ok(()),
            CommandStatus::Error => Err(MetalError::Gpu(
                self.error().unwrap_or_else(|| "unknown GPU error".into()),
            )),
            other => Err(MetalError::CommandBuffer(match other {
                CommandStatus::NotEnqueued => "not enqueued",
                CommandStatus::Enqueued => "enqueued but not committed",
                CommandStatus::Committed => "committed but not completed",
                CommandStatus::Scheduled => "scheduled but not completed",
                CommandStatus::Completed | CommandStatus::Error => unreachable!(),
            })),
        }
    }
}

impl std::fmt::Debug for CommandBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommandBuffer")
            .field("status", &self.status())
            .finish_non_exhaustive()
    }
}

/// Lifecycle of a command buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandStatus {
    /// Not yet submitted.
    NotEnqueued,
    /// In the queue.
    Enqueued,
    /// Submitted, waiting for the GPU.
    Committed,
    /// Picked up by the GPU.
    Scheduled,
    /// Finished successfully.
    Completed,
    /// Finished with an error.
    Error,
}

/// Compute encoder. Drops close the encoding automatically.
pub struct ComputeEncoder<'a> {
    raw: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    _buffer: &'a CommandBuffer,
}

impl ComputeEncoder<'_> {
    /// Declares the buffers this encoder touches before its dispatches.
    pub fn use_resources(&self, resources: &[&Buffer]) {
        if resources.is_empty() {
            return;
        }
        let mut ptrs: Vec<NonNull<ProtocolObject<dyn MTLResource>>> = resources
            .iter()
            .map(|buffer| {
                let raw: *const AnyObject = std::ptr::from_ref(buffer.raw()).cast();
                NonNull::new(raw.cast_mut().cast::<ProtocolObject<dyn MTLResource>>())
                    .expect("non-null buffer")
            })
            .collect();
        let ptr = NonNull::new(ptrs.as_mut_ptr()).expect("non-empty");
        // SAFETY: the pointer array is valid for this call and every buffer stays alive in the pool.
        unsafe {
            self.raw.useResources_count_usage(
                ptr,
                ptrs.len(),
                MTLResourceUsage::Read | MTLResourceUsage::Write,
            );
        }
    }

    /// Bind a compiled kernel.
    pub fn set_pipeline(&self, pipeline: &ComputePipeline) {
        self.raw.setComputePipelineState(pipeline.raw());
    }

    /// Reserve `length` bytes of dynamic threadgroup memory at `index`.
    ///
    /// The kernel must declare it as `[[threadgroup(index)]]`, and the total has to
    /// stay under the device cap, which the caller is expected to know.
    pub fn set_threadgroup_memory(&self, length: usize, index: usize) {
        // SAFETY: the encoder is live and the length is the kernel's declared request.
        unsafe {
            self.raw.setThreadgroupMemoryLength_atIndex(length, index);
        }
    }

    /// Bind a buffer at `index`. `offset` must stay inside the buffer.
    pub fn set_buffer(&self, buffer: &Buffer, offset: usize, index: usize) -> Result<()> {
        if offset > buffer.len() {
            return Err(MetalError::CommandBuffer("buffer binding out of range"));
        }
        // SAFETY: the range check above guarantees Metal will not read past the
        // allocation; the buffer outlives the command buffer via the caller.
        unsafe {
            self.raw
                .setBuffer_offset_atIndex(Some(buffer.raw()), offset, index);
        }
        Ok(())
    }

    /// Bind a whole run of pool buffers in one driver call.
    ///
    /// `binds` are `(pool index, slot, byte offset)` and must use contiguous
    /// slots, which every Qwen4 step does, so one message replaces each bind.
    ///
    /// # Errors
    /// Returns [`MetalError::CommandBuffer`] when a slot is out of range or an
    /// offset runs past the end of its buffer.
    pub fn set_buffers(&self, pool: &[Buffer], binds: &[(usize, usize, usize)]) -> Result<()> {
        if binds.is_empty() {
            return Ok(());
        }
        let first = binds.iter().map(|bind| bind.1).min().unwrap_or(0);
        let last = binds.iter().map(|bind| bind.1).max().unwrap_or(0);
        let count = last - first + 1;
        if count > MAX_BIND_RUN {
            return Err(MetalError::CommandBuffer("buffer run too wide"));
        }
        let mut raw = [std::ptr::null(); MAX_BIND_RUN];
        let mut offsets = [0usize; MAX_BIND_RUN];
        for &(index, slot, offset) in binds {
            let buffer = pool
                .get(index)
                .ok_or(MetalError::CommandBuffer("binding points outside the pool"))?;
            if offset > buffer.len() {
                return Err(MetalError::CommandBuffer("buffer binding out of range"));
            }
            raw[slot - first] = std::ptr::from_ref::<ProtocolObject<dyn MTLBuffer>>(buffer.raw());
            offsets[slot - first] = offset;
        }
        let range = NSRange {
            location: first,
            length: count,
        };
        // SAFETY: both arrays hold `count` entries, the pointers stay alive in the
        // caller's pool, and the range is checked against MAX_BIND_RUN above.
        unsafe {
            self.raw.setBuffers_offsets_withRange(
                std::ptr::NonNull::new(raw.as_mut_ptr()).expect("non-empty"),
                std::ptr::NonNull::new(offsets.as_mut_ptr()).expect("non-empty"),
                range,
            );
        }
        Ok(())
    }

    /// Inline bytes (scalars, small argument blocks), at most 4 KiB.
    pub fn set_bytes(&self, bytes: &[u8], index: usize) -> Result<()> {
        if bytes.is_empty() || bytes.len() > 4096 {
            return Err(MetalError::CommandBuffer("inline bytes must be 1..=4096"));
        }
        // SAFETY: pointer is valid for `bytes.len()` bytes for the duration of
        // the call, and Metal copies inline bytes into the command stream.
        unsafe {
            self.raw.setBytes_length_atIndex(
                std::ptr::NonNull::new(bytes.as_ptr().cast_mut().cast()).expect("non-empty"),
                bytes.len(),
                index,
            );
        }
        Ok(())
    }

    /// Dispatch a 3D grid of threadgroups.
    pub fn dispatch(&self, groups: [usize; 3], threads_per_group: [usize; 3]) {
        let grid = MTLSize {
            width: groups[0],
            height: groups[1],
            depth: groups[2],
        };
        let group = MTLSize {
            width: threads_per_group[0],
            height: threads_per_group[1],
            depth: threads_per_group[2],
        };
        self.raw
            .dispatchThreadgroups_threadsPerThreadgroup(grid, group);
    }

    /// Dispatch threadgroups whose dimensions are read from a GPU buffer.
    ///
    /// # Errors
    /// Returns a typed error when the offset is unaligned or out of range.
    pub fn dispatch_indirect(
        &self,
        buffer: &Buffer,
        offset: usize,
        threads_per_group: [usize; 3],
    ) -> Result<()> {
        if offset % 4 != 0 || offset + 12 > buffer.len() {
            return Err(MetalError::CommandBuffer(
                "indirect dispatch offset out of range",
            ));
        }
        let group = MTLSize {
            width: threads_per_group[0],
            height: threads_per_group[1],
            depth: threads_per_group[2],
        };
        // SAFETY: the offset is aligned and inside the buffer, and the buffer
        // stays alive in the caller's pool until the command completes.
        unsafe {
            self.raw
                .dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    buffer.raw(),
                    offset,
                    group,
                );
        }
        Ok(())
    }

    /// Dispatch an exact number of threads (non-uniform threadgroups).
    pub fn dispatch_threads(&self, threads: [usize; 3], threads_per_group: [usize; 3]) {
        let grid = MTLSize {
            width: threads[0],
            height: threads[1],
            depth: threads[2],
        };
        let group = MTLSize {
            width: threads_per_group[0],
            height: threads_per_group[1],
            depth: threads_per_group[2],
        };
        self.raw.dispatchThreads_threadsPerThreadgroup(grid, group);
    }

    /// Replays `length` pre-encoded commands starting at `location`.
    ///
    /// This is the whole point of an indirect command buffer: one encoder call
    /// replaces `length` dispatches. The caller must keep every buffer the
    /// commands bind alive until this encoder's command buffer has completed.
    ///
    /// # Errors
    /// Returns [`MetalError::CommandBuffer`] when the range is empty or runs past
    /// the end of `commands`, or when it does not fit the `u32` range fields.
    pub fn execute_commands(
        &self,
        commands: &IndirectCommandBuffer,
        location: usize,
        length: usize,
    ) -> Result<()> {
        let end = location
            .checked_add(length)
            .ok_or(MetalError::CommandBuffer(
                "indirect execution range overflows",
            ))?;
        if length == 0 || end > commands.len() {
            return Err(MetalError::CommandBuffer(
                "indirect execution range is outside the command buffer",
            ));
        }
        let range = NSRange { location, length };
        // SAFETY: the range was checked against `commands.len()` immediately
        // above, and `commands` outlives this call; the commands it holds bind
        // buffers the caller is required to keep alive until completion.
        unsafe {
            self.raw
                .executeCommandsInBuffer_withRange(commands.raw(), range);
        }
        Ok(())
    }
}

impl Drop for ComputeEncoder<'_> {
    fn drop(&mut self) {
        self.raw.endEncoding();
    }
}

/// Blit encoder for copies and fills.
pub struct BlitEncoder<'a> {
    raw: Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>,
    _buffer: &'a CommandBuffer,
}

impl BlitEncoder<'_> {
    /// Copy `len` bytes between buffers. Ranges are checked on the CPU.
    pub fn copy(
        &self,
        source: &Buffer,
        source_offset: usize,
        destination: &Buffer,
        destination_offset: usize,
        len: usize,
    ) -> Result<()> {
        let source_end = source_offset.saturating_add(len);
        let destination_end = destination_offset.saturating_add(len);
        if source_end > source.len() || destination_end > destination.len() {
            return Err(MetalError::CommandBuffer("blit copy out of range"));
        }
        // SAFETY: both ranges were bounds-checked against their allocations.
        unsafe {
            self.raw
                .copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    source.raw(),
                    source_offset,
                    destination.raw(),
                    destination_offset,
                    len,
                );
        }
        Ok(())
    }

    /// Fill a byte range with a constant.
    pub fn fill(&self, buffer: &Buffer, offset: usize, len: usize, value: u8) -> Result<()> {
        if offset.saturating_add(len) > buffer.len() {
            return Err(MetalError::CommandBuffer("blit fill out of range"));
        }
        let range = NSRange {
            location: offset,
            length: len,
        };
        self.raw.fillBuffer_range_value(buffer.raw(), range, value);
        Ok(())
    }
}

impl Drop for BlitEncoder<'_> {
    fn drop(&mut self) {
        self.raw.endEncoding();
    }
}

// SAFETY: `MTLCommandQueue` is documented as thread-safe.
unsafe impl Send for CommandQueue {}
// SAFETY: as above; buffers are created per submission.
unsafe impl Sync for CommandQueue {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_completion_is_checked_explicitly() {
        let Ok(device) = Device::system_default() else {
            return;
        };
        let queue = device.cached_queue().expect("queue");
        let mut buffer = device.allocate(256).expect("buffer");
        buffer.fill(0);
        let command = queue.command_buffer().expect("command");
        {
            let blit = command.blit().expect("blit");
            blit.fill(&buffer, 0, buffer.len(), 0x5a).expect("fill");
        }
        // An encoded but unsubmitted buffer must not report as completed.
        assert!(command.check().is_err());
        assert_ne!(command.status(), CommandStatus::Completed);
        command.commit();
        command.wait_until_completed();
        command.check().expect("completed");
        assert_eq!(command.status(), CommandStatus::Completed);
        assert!(buffer.as_slice().iter().all(|byte| *byte == 0x5a));
    }
}
