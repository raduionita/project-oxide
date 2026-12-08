//! Indirect command buffers.
//!
//! A decode step dispatches the same kernels with the same buffers many times,
//! changing only which buffer a binding points at. Encoding that list once into
//! an `MTLIndirectCommandBuffer` moves the work off the CPU: the encoder issues
//! a single `executeCommandsInBuffer` and the GPU walks the list itself.
//!
//! The wrapper covers what the engine actually replays — reset, bind a pipeline,
//! bind buffers, dispatch a threadgroup grid — and nothing else. Commands are
//! encoded on the host; execution goes through
//! [`ComputeEncoder::execute_commands`](crate::ComputeEncoder::execute_commands).
//!
//! Two constraints are load-bearing and documented on the methods:
//!
//! - An indirect command has no `setBytes`. Every kernel constant must live in a
//!   real buffer, so a caller that needs `cols`/`group`/`rows` binds one small
//!   constants buffer at three offsets rather than passing three inline values.
//! - `MTLIndirectCommandBuffer` does **not** retain the buffers it references.
//!   The caller owns every bound [`Buffer`] and must keep it alive until the
//!   command buffer that replays these commands has completed.

use std::fmt;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLDevice, MTLIndirectCommandBuffer, MTLIndirectCommandBufferDescriptor,
    MTLIndirectCommandType, MTLIndirectComputeCommand, MTLResourceOptions, MTLSize,
};

use crate::buffer::Buffer;
use crate::device::Device;
use crate::error::{MetalError, Result};
use crate::pipeline::ComputePipeline;

/// A pre-encoded list of compute dispatches the GPU replays.
pub struct IndirectCommandBuffer {
    raw: Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>,
    commands: usize,
    bindings: usize,
}

impl fmt::Debug for IndirectCommandBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IndirectCommandBuffer")
            .field("commands", &self.commands)
            .field("bindings", &self.bindings)
            .finish_non_exhaustive()
    }
}

impl Device {
    /// Creates a buffer holding `commands` indirect dispatch slots, each able to
    /// bind up to `bindings` kernel arguments.
    ///
    /// # Errors
    /// Returns [`MetalError::CommandBuffer`] when `commands` is zero or the
    /// driver refuses the allocation.
    pub fn new_indirect_command_buffer(
        &self,
        commands: usize,
        bindings: usize,
    ) -> Result<IndirectCommandBuffer> {
        if commands == 0 {
            return Err(MetalError::CommandBuffer(
                "an indirect command buffer needs at least one command",
            ));
        }
        let descriptor = MTLIndirectCommandBufferDescriptor::new();
        descriptor.setCommandTypes(MTLIndirectCommandType::ConcurrentDispatch);
        // The engine binds a pipeline and its buffers per command, so nothing is
        // inherited from the encoder that replays the list.
        descriptor.setInheritPipelineState(false);
        descriptor.setInheritBuffers(false);
        descriptor.setMaxKernelBufferBindCount(bindings);
        // SAFETY: `descriptor` is a live descriptor owned by this scope, and the
        // command count and bind count were both defined by the caller. The
        // returned buffer is retained by the `Retained` below.
        let raw = unsafe {
            self.raw()
                .newIndirectCommandBufferWithDescriptor_maxCommandCount_options(
                    &descriptor,
                    commands,
                    MTLResourceOptions::StorageModeShared,
                )
        }
        .ok_or(MetalError::CommandBuffer(
            "could not create an indirect command buffer",
        ))?;
        Ok(IndirectCommandBuffer {
            raw,
            commands,
            bindings,
        })
    }
}

impl IndirectCommandBuffer {
    /// Number of command slots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.commands
    }

    /// Whether the buffer has no command slots. Always false in practice: the
    /// constructor refuses an empty buffer.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.commands == 0
    }

    /// Kernel argument bindings each command may set.
    #[must_use]
    pub fn bindings(&self) -> usize {
        self.bindings
    }

    /// The raw command buffer, for the encoder that replays it.
    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLIndirectCommandBuffer> {
        &self.raw
    }

    /// The command at `index`, checked against the slot count.
    fn command(
        &self,
        index: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLIndirectComputeCommand>>> {
        if index >= self.commands {
            return Err(MetalError::CommandBuffer(
                "indirect command index is outside the buffer",
            ));
        }
        // SAFETY: `index` was just checked against the command count the buffer
        // was created with, and the returned command is retained.
        Ok(unsafe { self.raw.indirectComputeCommandAtIndex(index) })
    }

    /// Clears command `index` back to an empty dispatch.
    ///
    /// # Errors
    /// Returns [`MetalError::CommandBuffer`] when `index` is out of range.
    pub fn reset(&self, index: usize) -> Result<()> {
        self.command(index)?.reset();
        Ok(())
    }

    /// Sets the pipeline command `index` dispatches.
    ///
    /// # Errors
    /// Returns [`MetalError::CommandBuffer`] when `index` is out of range.
    pub fn set_pipeline(&self, index: usize, pipeline: &ComputePipeline) -> Result<()> {
        self.command(index)?.setComputePipelineState(pipeline.raw());
        Ok(())
    }

    /// Binds `buffer` at kernel argument `binding` for command `index`.
    ///
    /// `offset` must lie inside `buffer`, and the caller must keep `buffer` alive
    /// until the command buffer that replays this list has completed: an
    /// indirect command does not retain what it binds.
    ///
    /// # Errors
    /// Returns [`MetalError::CommandBuffer`] for an out-of-range `index`, a
    /// `binding` beyond the descriptor's bind count, or an `offset` past the end
    /// of `buffer`.
    pub fn set_buffer(
        &self,
        index: usize,
        binding: usize,
        buffer: &Buffer,
        offset: usize,
    ) -> Result<()> {
        if binding >= self.bindings {
            return Err(MetalError::CommandBuffer(
                "kernel argument binding exceeds the descriptor's bind count",
            ));
        }
        if offset > buffer.len() {
            return Err(MetalError::CommandBuffer(
                "kernel argument offset is outside the buffer",
            ));
        }
        let command = self.command(index)?;
        // SAFETY: `binding` was checked against the bind count and `offset`
        // against `buffer`'s length; the caller keeps `buffer` alive for as long
        // as the list may execute, which is the precondition the setter requires.
        unsafe { command.setKernelBuffer_offset_atIndex(buffer.raw(), offset, binding) };
        Ok(())
    }

    /// Sets command `index` to dispatch `threadgroups` of `threads` each.
    ///
    /// # Errors
    /// Returns [`MetalError::CommandBuffer`] when `index` is out of range or
    /// either grid dimension is zero.
    pub fn dispatch(
        &self,
        index: usize,
        threadgroups: [usize; 3],
        threads: [usize; 3],
    ) -> Result<()> {
        if threadgroups.contains(&0) || threads.contains(&0) {
            return Err(MetalError::CommandBuffer(
                "an indirect dispatch needs non-zero threadgroups and threads",
            ));
        }
        let command = self.command(index)?;
        command.concurrentDispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: threadgroups[0],
                height: threadgroups[1],
                depth: threadgroups[2],
            },
            MTLSize {
                width: threads[0],
                height: threads[1],
                depth: threads[2],
            },
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_command_buffer_is_refused() {
        let Ok(device) = Device::system_default() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let error = device.new_indirect_command_buffer(0, 8).unwrap_err();
        assert!(matches!(error, MetalError::CommandBuffer(_)), "{error}");
    }

    #[test]
    fn the_slot_and_binding_counts_are_reported_back() {
        let Ok(device) = Device::system_default() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let icb = device
            .new_indirect_command_buffer(4, 8)
            .expect("indirect command buffer");
        assert_eq!(icb.len(), 4);
        assert!(!icb.is_empty());
        assert_eq!(icb.bindings(), 8);
        // Out-of-range indices are refused before touching the driver.
        assert!(icb.reset(4).is_err());
        assert!(icb.dispatch(4, [1, 1, 1], [32, 1, 1]).is_err());
    }
}
