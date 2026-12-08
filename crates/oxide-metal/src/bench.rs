//! Bandwidth probes.
//!
//! The copy loop is the machine's ceiling: no kernel can beat memcpy on a
//! bandwidth-bound decode step. Every performance gate in `PLAN.md` is
//! expressed relative to these numbers.
//!
//! All iterations are encoded into **one** command buffer and waited on once,
//! so the measurement is bandwidth, not per-commit driver overhead.

use std::time::Instant;

use objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLDevice,
};

use crate::buffer::Buffer;
use crate::device::Device;
use crate::error::{MetalError, Result};

/// Result of a copy probe.
#[derive(Debug, Clone, Copy)]
pub struct CopyBench {
    /// Bytes per copy.
    pub bytes: u64,
    /// Copies performed.
    pub iterations: u32,
    /// Wall-clock seconds for the measured command buffer.
    pub seconds: f64,
    /// Effective traffic bandwidth (read + write).
    pub gbps: f64,
    /// GPU execution time reported by the driver.
    pub gpu_seconds: Option<f64>,
}

impl CopyBench {
    /// Bandwidth as a fraction of `peak_gbps`.
    #[must_use]
    pub fn fraction_of(self, peak_gbps: f64) -> f64 {
        if peak_gbps <= 0.0 {
            0.0
        } else {
            self.gbps / peak_gbps
        }
    }

    /// Overhead not attributed to the GPU.
    #[must_use]
    pub fn overhead_fraction(self) -> f64 {
        match self.gpu_seconds {
            Some(gpu) if self.seconds > 0.0 => (1.0 - gpu / self.seconds).clamp(0.0, 1.0),
            _ => 0.0,
        }
    }
}

fn encode_copies(
    queue: &objc2::runtime::ProtocolObject<dyn MTLCommandQueue>,
    src: &Buffer,
    dst: &Buffer,
    bytes: usize,
    iterations: u32,
) -> Result<(f64, Option<f64>)> {
    let start = Instant::now();
    let cb = queue
        .commandBuffer()
        .ok_or(MetalError::CommandBuffer("could not create command buffer"))?;
    let enc = cb
        .blitCommandEncoder()
        .ok_or(MetalError::CommandBuffer("could not create blit encoder"))?;
    for _ in 0..iterations {
        // SAFETY: both buffers are alive for the whole command buffer, `bytes`
        // is within both allocations, and the offsets are zero.
        unsafe {
            enc.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                src.raw(),
                0,
                dst.raw(),
                0,
                bytes,
            );
        }
    }
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    let wall = start.elapsed().as_secs_f64();

    let gpu_start = cb.GPUStartTime();
    let gpu_end = cb.GPUEndTime();
    let gpu = (gpu_end > gpu_start && gpu_start > 0.0).then_some(gpu_end - gpu_start);
    Ok((wall, gpu))
}

/// Copy `bytes` between two shared buffers `iterations` times and report
/// effective traffic bandwidth.
///
/// `bytes` should be at least a few hundred MiB for a stable number.
pub fn copy_bandwidth(device: &Device, bytes: usize, iterations: u32) -> Result<CopyBench> {
    if bytes == 0 || iterations == 0 {
        return Err(MetalError::CommandBuffer("empty copy probe"));
    }
    let mut src = device.allocate(bytes)?;
    let dst = device.allocate(bytes)?;
    src.fill(0x5A);

    let queue = device
        .raw()
        .newCommandQueue()
        .ok_or(MetalError::CommandQueue)?;

    // Warm the queue, fault in both allocations, then measure.
    encode_copies(&queue, &src, &dst, bytes, 1)?;
    let (seconds, gpu_seconds) = encode_copies(&queue, &src, &dst, bytes, iterations)?;

    let traffic = 2.0 * bytes as f64 * f64::from(iterations);
    Ok(CopyBench {
        bytes: bytes as u64,
        iterations,
        seconds,
        gbps: traffic / seconds / 1e9,
        gpu_seconds,
    })
}
