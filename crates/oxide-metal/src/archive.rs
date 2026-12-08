//! Binary archives: compiled pipelines persisted across runs.
//!
//! Pipeline compilation is the only unbounded cost at startup (tens of
//! milliseconds per kernel on M3). `MTLBinaryArchive` lets Oxide record the
//! compiled code once and reload it, so warm starts do not pay it twice.
//!
//! The archive is device-local: an archive written on one GPU family may miss
//! on another. A miss is not an error — the device falls back to compiling,
//! unless the caller passes `require_hit` to
//! [`crate::Device::compute_pipeline_with_archives`], which requests
//! `FailOnBinaryArchiveMiss` and is therefore a cache *proof*.

use std::path::Path;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLComputePipelineDescriptor, MTLDevice,
};

use crate::device::Device;
use crate::error::{MetalError, Result};
use crate::library::Function;

/// A collection of compiled pipeline states for one device.
pub struct PipelineArchive {
    raw: Retained<ProtocolObject<dyn MTLBinaryArchive>>,
}

impl Device {
    /// Create an in-memory archive that can be populated and serialised.
    pub fn empty_archive(&self) -> Result<PipelineArchive> {
        let descriptor = MTLBinaryArchiveDescriptor::new();
        self.new_archive(&descriptor)
    }

    /// Open an archive previously written by [`PipelineArchive::serialize`].
    pub fn open_archive(&self, path: &Path) -> Result<PipelineArchive> {
        let descriptor = MTLBinaryArchiveDescriptor::new();
        descriptor.setUrl(Some(&file_url(path)));
        self.new_archive(&descriptor)
    }

    fn new_archive(&self, descriptor: &MTLBinaryArchiveDescriptor) -> Result<PipelineArchive> {
        let raw = self
            .raw()
            .newBinaryArchiveWithDescriptor_error(descriptor)
            .map_err(|error| MetalError::Archive(format!("{error:?}")))?;
        Ok(PipelineArchive { raw })
    }

    /// Build a pipeline, preferring compiled code in `archive`.
    ///
    /// A miss falls through to compilation and is not reported.
    pub fn compute_pipeline_from_archive(
        &self,
        function: &Function,
        archive: &PipelineArchive,
    ) -> Result<crate::pipeline::ComputePipeline> {
        self.compute_pipeline_with_archives(function, &[archive], false)
    }
}

impl PipelineArchive {
    /// Record the compiled code for `function`'s pipeline in this archive.
    ///
    /// The descriptor must match what pipeline creation will use, or the entry
    /// will never be found. Oxide always creates pipelines from a descriptor
    /// with only `computeFunction` set, so this stays in sync.
    pub fn add_compute(&self, function: &Function) -> Result<()> {
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(function.raw()));
        self.raw
            .addComputePipelineFunctionsWithDescriptor_error(&descriptor)
            .map_err(|error| MetalError::Archive(format!("{error:?}")))
    }

    /// Write the archive to disk. The parent directory must exist.
    pub fn serialize(&self, path: &Path) -> Result<()> {
        self.raw
            .serializeToURL_error(&file_url(path))
            .map_err(|error| MetalError::Archive(format!("{error:?}")))
    }

    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLBinaryArchive> {
        &self.raw
    }
}

impl std::fmt::Debug for PipelineArchive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PipelineArchive").finish_non_exhaustive()
    }
}

fn file_url(path: &Path) -> Retained<NSURL> {
    let path = NSString::from_str(&path.to_string_lossy());
    NSURL::fileURLWithPath(&path)
}
