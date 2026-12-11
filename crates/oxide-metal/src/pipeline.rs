//! Compiled compute pipelines.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSArray;
use objc2_metal::{
    MTLBinaryArchive, MTLComputePipelineDescriptor, MTLComputePipelineState, MTLDevice,
    MTLPipelineOption,
};

use crate::archive::PipelineArchive;
use crate::device::Device;
use crate::error::{MetalError, Result};
use crate::library::Function;

/// A specialised compute pipeline ready for encoding.
#[derive(Clone)]
pub struct ComputePipeline {
    raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    max_threads: usize,
    execution_width: usize,
}

impl Device {
    /// Compile one function into a pipeline state.
    ///
    /// Pipeline creation is the expensive part of startup (tens to hundreds of
    /// milliseconds per kernel). The engine prewarms these on a background
    /// thread while weights are being mapped.
    pub fn compute_pipeline(&self, function: &Function) -> Result<ComputePipeline> {
        self.build_pipeline(function, &[], MTLPipelineOption::None, false)
    }

    /// Compile one function into a pipeline that an indirect command buffer can
    /// reference.
    ///
    /// Metal refuses to bind a pipeline to an `MTLIndirectComputeCommand` unless
    /// it was created with `supportIndirectCommandBuffers = YES`; the debug
    /// layer asserts and the process dies otherwise. It is a separate builder
    /// because the flag has a real cost — it forbids some optimisations — so
    /// only kernels the engine actually replays pay for it.
    pub fn compute_pipeline_indirect(&self, function: &Function) -> Result<ComputePipeline> {
        self.build_pipeline(function, &[], MTLPipelineOption::None, true)
    }

    /// Compile one function, looking up compiled code in `archives` first.
    ///
    /// With `require_hit`, a miss is an error instead of a fallback compile.
    /// That turns startup into a cache proof: it fails loudly when the archive
    /// was written by a different OS build or GPU family.
    pub fn compute_pipeline_with_archives(
        &self,
        function: &Function,
        archives: &[&PipelineArchive],
        require_hit: bool,
    ) -> Result<ComputePipeline> {
        let options = if require_hit {
            MTLPipelineOption::FailOnBinaryArchiveMiss
        } else {
            MTLPipelineOption::None
        };
        self.build_pipeline(function, archives, options, false)
    }

    fn build_pipeline(
        &self,
        function: &Function,
        archives: &[&PipelineArchive],
        options: MTLPipelineOption,
        indirect: bool,
    ) -> Result<ComputePipeline> {
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(function.raw()));
        if indirect {
            descriptor.setSupportIndirectCommandBuffers(true);
        }
        if !archives.is_empty() {
            let raw: Vec<&ProtocolObject<dyn MTLBinaryArchive>> =
                archives.iter().map(|archive| archive.raw()).collect();
            let array = NSArray::from_slice(&raw);
            descriptor.setBinaryArchives(Some(&array));
        }

        let raw = self
            .raw()
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &descriptor,
                options,
                None,
            )
            .map_err(|error| MetalError::Pipeline(format!("{error:?}")))?;
        let max_threads = raw.maxTotalThreadsPerThreadgroup();
        let execution_width = raw.threadExecutionWidth();
        Ok(ComputePipeline {
            raw,
            max_threads,
            execution_width,
        })
    }
}

impl ComputePipeline {
    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLComputePipelineState> {
        &self.raw
    }

    /// Hard limit on threads per threadgroup for this kernel.
    #[must_use]
    pub fn max_threads_per_threadgroup(&self) -> usize {
        self.max_threads
    }

    /// SIMD width (32 on every Apple GPU).
    #[must_use]
    pub fn execution_width(&self) -> usize {
        self.execution_width
    }
}

// SAFETY: `MTLComputePipelineState` is immutable and documented as thread-safe.
unsafe impl Send for ComputePipeline {}
// SAFETY: as above; encoding binds the state without mutating it.
unsafe impl Sync for ComputePipeline {}

impl std::fmt::Debug for ComputePipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComputePipeline")
            .field("max_threads", &self.max_threads)
            .field("execution_width", &self.execution_width)
            .finish_non_exhaustive()
    }
}
