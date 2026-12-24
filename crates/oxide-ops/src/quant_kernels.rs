//! Metal implementations of the quantized projections and their fused forms.
//!
//! Every function here is a thin binding: it uploads inputs, binds buffers,
//! dispatches one compiled kernel and copies the result back. The numerical
//! reference lives in [`oxide_quant`] and [`crate`], and the tests compare the
//! two — a binding that quietly bound the wrong buffer index would otherwise
//! look like a successful kernel.
//!
//! The candidate registry below is the engine's contract for path selection:
//! for a given quantization and activation count there is exactly one default
//! kernel, and it is the registered one. Throughput is recorded, not gated
//! (speed gates start at 1.3.0), but a candidate with no measurement is
//! reported as unmeasured rather than assumed fast.

use std::sync::Arc;
use std::time::Instant;

use oxide_metal::{Buffer, ComputePipeline, Device, Library, MetalError, Result};
use oxide_quant::{GgmlType, Quantized, values_per_word};

use crate::half;

/// Why a quantized kernel call was refused before reaching the GPU.
fn refused(what: &'static str) -> MetalError {
    MetalError::CommandBuffer(what)
}

/// The embedded shader library, loaded once per device.
///
/// # Errors
/// Returns an error when no metallib was built or the image is invalid.
pub fn shader_library(device: &Device) -> Result<Arc<Library>> {
    library(device)
}

fn library(device: &Device) -> Result<Arc<Library>> {
    let metallib = oxide_kernels::METALLIB.ok_or_else(|| refused("no metallib built"))?;
    device.cached_library(metallib)
}

fn pipeline(device: &Device, library: &Library, name: &str) -> Result<ComputePipeline> {
    device.cached_pipeline(library, name)
}

fn upload_u32(device: &Device, values: &[u32]) -> Result<Buffer> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    device.upload(&bytes)
}

fn upload_f32(device: &Device, values: &[f32]) -> Result<Buffer> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    device.upload(&bytes)
}

fn upload_bytes(device: &Device, bytes: &[u8]) -> Result<Buffer> {
    device.upload(bytes)
}

fn upload_half(device: &Device, values: &[f32]) -> Result<Buffer> {
    let bytes = half::encode(values);
    device.upload(&bytes)
}

fn read_f32(buffer: &Buffer, count: usize) -> Vec<f32> {
    buffer.as_slice()[..count * 4]
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn read_u32(buffer: &Buffer, count: usize) -> Vec<u32> {
    buffer.as_slice()[..count * 4]
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn read_half(buffer: &Buffer, count: usize) -> Vec<f32> {
    half::decode(&buffer.as_slice()[..count * 2])
}

/// Bytes one dispatch of `tensor` must read from its weights.
fn weight_bytes(tensor: &GpuAffine) -> f64 {
    (tensor.packed_bytes() + tensor.side_bytes() * 2) as f64
}

/// An affine-quantized weight matrix resident on the GPU.
#[derive(Clone, Debug)]
pub struct GpuAffine {
    /// Bits per value.
    pub bits: u8,
    /// Values per scale/bias pair.
    pub group: usize,
    /// Output rows.
    pub rows: usize,
    /// Input columns.
    pub cols: usize,
    /// Packed codes.
    pub packed: Buffer,
    /// Byte offset of this matrix inside `packed`.
    pub packed_offset: usize,
    /// Per-group scales, `half` or source BF16.
    pub scales: Buffer,
    /// Byte offset of this matrix inside `scales`.
    pub scales_offset: usize,
    /// Per-group biases, `half` or source BF16.
    pub biases: Buffer,
    /// Byte offset of this matrix inside `biases`.
    pub biases_offset: usize,
    /// Whether the side channels are source BF16 bytes rather than F16 uploads.
    pub side_bf16: bool,
    /// Half-precision copy of the same weights, absent until it is repacked.
    pub w16: Option<Buffer>,
    /// Rows the half copy holds, including zero padding to whole 64-row tiles.
    pub w16_rows: usize,
    /// Tiled 4-bit plane copy, absent until it is repacked for verify.
    pub tiled: Option<Buffer>,
    /// Tiled per-group metadata plane for [`Self::tiled`].
    pub tiled_meta: Option<Buffer>,
    /// Rows the tiled copy holds, padded to whole 64-row tiles.
    pub tiled_rows: usize,
    /// Native GGUF block type when this matrix is stored as GGUF.
    pub ggml: Option<GgmlType>,
}

impl GpuAffine {
    /// Uploads a [`Quantized`] tensor with the layout the kernels expect.
    ///
    /// # Errors
    /// Returns an error when the tensor does not hold `rows × cols` values or
    /// its scheme differs from the requested geometry.
    pub fn upload(
        device: &Device,
        quantized: &Quantized,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        if quantized.count != rows * cols {
            return Err(refused("tensor does not cover rows x cols"));
        }
        Ok(Self {
            bits: quantized.bits,
            group: quantized.group_size,
            rows,
            cols,
            packed: upload_u32(device, &quantized.packed)?,
            packed_offset: 0,
            scales: upload_half(device, &quantized.scales)?,
            scales_offset: 0,
            biases: upload_half(device, &quantized.biases)?,
            biases_offset: 0,
            side_bf16: false,
            w16: None,
            w16_rows: 0,
            tiled: None,
            tiled_meta: None,
            tiled_rows: 0,
            ggml: None,
        })
    }

    /// Uploads a native GGUF tensor without changing its block format.
    ///
    /// # Errors
    /// Returns an error when the byte range does not match the shape.
    pub fn gguf(
        device: &Device,
        kind: GgmlType,
        rows: usize,
        cols: usize,
        bytes: &[u8],
    ) -> Result<Self> {
        let need = kind
            .tensor_bytes(rows, cols)
            .map_err(|_| refused("GGUF row is not whole quantized blocks"))?;
        if bytes.len() != need {
            return Err(refused("GGUF tensor byte length does not match its shape"));
        }
        let packed = upload_bytes(device, bytes)?;
        Ok(Self::gguf_view(kind, rows, cols, &packed, 0))
    }

    /// A GGUF matrix view over an existing packed buffer.
    #[must_use]
    pub fn gguf_view(
        kind: GgmlType,
        rows: usize,
        cols: usize,
        packed: &Buffer,
        packed_offset: usize,
    ) -> Self {
        Self {
            bits: 0,
            group: 0,
            rows,
            cols,
            packed: packed.clone(),
            packed_offset,
            scales: packed.clone(),
            scales_offset: 0,
            biases: packed.clone(),
            biases_offset: 0,
            side_bf16: false,
            w16: None,
            w16_rows: 0,
            tiled: None,
            tiled_meta: None,
            tiled_rows: 0,
            ggml: Some(kind),
        }
    }

    /// Whether this matrix stores native GGUF blocks.
    #[must_use]
    pub fn is_gguf(&self) -> bool {
        self.ggml.is_some()
    }

    /// A view of one matrix inside buffers that hold several matrices.
    ///
    /// Offsets are in bytes. The buffers are retained, not copied.
    #[allow(clippy::too_many_arguments)]
    pub fn view(
        bits: u8,
        group: usize,
        rows: usize,
        cols: usize,
        packed: &Buffer,
        packed_offset: usize,
        scales: &Buffer,
        scales_offset: usize,
        biases: &Buffer,
        biases_offset: usize,
    ) -> Self {
        Self {
            bits,
            group,
            rows,
            cols,
            packed: packed.clone(),
            packed_offset,
            scales: scales.clone(),
            scales_offset,
            biases: biases.clone(),
            biases_offset,
            side_bf16: false,
            w16: None,
            w16_rows: 0,
            tiled: None,
            tiled_meta: None,
            tiled_rows: 0,
            ggml: None,
        }
    }

    /// Marks the side channels as the checkpoint's source BF16 bytes.
    #[must_use]
    pub fn with_bf16_sides(mut self) -> Self {
        self.side_bf16 = true;
        self
    }

    /// Repacks this matrix into half on the device and keeps both copies.
    ///
    /// # Errors
    /// Returns an error when the allocation or the GPU dispatch fails.
    pub fn with_half(&self, device: &Device) -> Result<Self> {
        if self.ggml.is_some() {
            return Err(refused("GGUF weights do not use the affine half copy"));
        }
        let mut out = Self::view(
            self.bits,
            self.group,
            self.rows,
            self.cols,
            &self.packed,
            self.packed_offset,
            &self.scales,
            self.scales_offset,
            &self.biases,
            self.biases_offset,
        );
        out.side_bf16 = self.side_bf16;
        out.w16 = Some(repack_half(device, self)?);
        out.w16_rows = self.rows.div_ceil(64) * 64;
        Ok(out)
    }

    /// Repacks this matrix into tiled 4-bit planes and keeps both copies.
    ///
    /// # Errors
    /// Returns an error for a non-4-bit tensor or a failed GPU dispatch.
    pub fn with_tiled(&self, device: &Device) -> Result<Self> {
        if self.ggml.is_some() {
            return Err(refused("GGUF weights do not use the affine tiled copy"));
        }
        let (tiled, meta, rows) = repack_tiled4(device, self)?;
        let mut out = self.clone();
        out.tiled = Some(tiled);
        out.tiled_meta = Some(meta);
        out.tiled_rows = rows;
        Ok(out)
    }

    /// Repacks this 4-bit matrix into tiled planes and releases the packed source.
    ///
    /// # Errors
    /// Returns an error for a non-4-bit tensor or a failed GPU dispatch.
    pub fn with_tiled4_only(self, device: &Device) -> Result<Self> {
        let (tiled, meta, rows) = repack_tiled4(device, &self)?;
        let empty = device.allocate(1)?;
        let mut out = self;
        out.packed = empty.clone();
        out.packed_offset = 0;
        out.scales = empty.clone();
        out.scales_offset = 0;
        out.biases = empty;
        out.biases_offset = 0;
        out.tiled = Some(tiled);
        out.tiled_meta = Some(meta);
        out.tiled_rows = rows;
        Ok(out)
    }

    /// Repacks this 8-bit matrix into tiled planes and keeps both copies.
    ///
    /// # Errors
    /// Returns an error for a non-8-bit tensor or a failed GPU dispatch.
    pub fn with_tiled8(&self, device: &Device) -> Result<Self> {
        let (tiled, meta, rows) = repack_tiled8(device, self)?;
        let mut out = self.clone();
        out.tiled = Some(tiled);
        out.tiled_meta = Some(meta);
        out.tiled_rows = rows;
        Ok(out)
    }

    /// Repacks this 8-bit matrix into tiled planes and releases the packed source.
    ///
    /// # Errors
    /// Returns an error for a non-8-bit tensor or a failed GPU dispatch.
    pub fn with_tiled8_only(self, device: &Device) -> Result<Self> {
        let (tiled, meta, rows) = repack_tiled8(device, &self)?;
        let empty = device.allocate(1)?;
        let mut out = self;
        out.packed = empty.clone();
        out.packed_offset = 0;
        out.scales = empty.clone();
        out.scales_offset = 0;
        out.biases = empty;
        out.biases_offset = 0;
        out.tiled = Some(tiled);
        out.tiled_meta = Some(meta);
        out.tiled_rows = rows;
        Ok(out)
    }

    /// Bytes of packed codes this matrix reads.
    #[must_use]
    pub fn packed_bytes(&self) -> usize {
        if let Some(kind) = self.ggml {
            return kind.tensor_bytes(self.rows, self.cols).unwrap_or(0);
        }
        let per_word = values_per_word(self.bits).unwrap_or(8);
        self.rows * (self.cols / per_word) * 4
    }

    /// Bytes of one side channel this matrix reads.
    #[must_use]
    pub fn side_bytes(&self) -> usize {
        if self.ggml.is_some() {
            return 0;
        }
        self.rows * (self.cols / self.group) * 2
    }

    /// Bytes the packed codes and side channels occupy on the device.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.packed_bytes() + self.side_bytes() * 2
    }

    /// Checks the invariants every GEMV kernel assumes.
    fn validate(&self) -> Result<()> {
        if let Some(kind) = self.ggml {
            if self.rows == 0 || self.cols == 0 {
                return Err(refused("empty matrix"));
            }
            let bytes = kind
                .tensor_bytes(self.rows, self.cols)
                .map_err(|_| refused("GGUF row is not whole quantized blocks"))?;
            if self.packed_offset + bytes > self.packed.len() {
                return Err(refused("GGUF matrix view exceeds its backing buffer"));
            }
            return Ok(());
        }
        let per_word =
            values_per_word(self.bits).ok_or_else(|| refused("unsupported quantization width"))?;
        if self.rows == 0 || self.cols == 0 {
            return Err(refused("empty matrix"));
        }
        if self.cols % self.group != 0 {
            return Err(refused("cols must be a multiple of group"));
        }
        if self.cols % (4 * per_word) != 0 {
            return Err(refused("cols must be a multiple of a uint4 block"));
        }
        let block = 32 * per_word / 8;
        if self.group % block != 0 {
            return Err(refused("group must cover whole uint4 blocks"));
        }
        let words = self.rows * self.cols / per_word;
        let groups = self.rows * (self.cols / self.group);
        if self.packed_offset + words * 4 > self.packed.len()
            || self.scales_offset + groups * 2 > self.scales.len()
            || self.biases_offset + groups * 2 > self.biases.len()
        {
            return Err(refused("matrix view exceeds its backing buffer"));
        }
        Ok(())
    }

    /// Kernel name for this width's single-block GEMV.
    #[must_use]
    pub fn gemv_kernel(&self) -> &'static str {
        if self.ggml.is_some() {
            return "gemv_ggml";
        }
        // 4-bit and any unexpected width share the block kernel: an unknown
        // width never reaches here because `validate` rejects it first.
        if self.bits == 4 && self.side_bf16 {
            return "gemv_q4_bf16";
        }
        match self.bits {
            2 => "gemv_q2",
            6 => "gemv_q6",
            8 => "gemv_q8",
            _ => "gemv_q4",
        }
    }
}

/// `y = dequant(weights) · x` with the registered default kernel.
///
/// This is the entry point the engine calls: for 4-bit GEMV the registry's
/// fastest measured candidate is the split-K kernel, so that is what runs, and a
/// geometry the split does not divide falls back to the single-block kernel
/// rather than refusing. Returns the output and the GPU seconds.
///
/// # Errors
/// Returns an error when the geometry violates a kernel invariant or the GPU
/// reports a failure.
pub fn gemv_default(device: &Device, tensor: &GpuAffine, x: &[f32]) -> Result<(Vec<f32>, f64)> {
    if tensor.is_gguf() {
        return gemv_gguf(device, tensor, x);
    }
    gemv_select(device, tensor, x, 1)
}

fn gemv_gguf(device: &Device, tensor: &GpuAffine, x: &[f32]) -> Result<(Vec<f32>, f64)> {
    tensor.validate()?;
    if x.len() != tensor.cols {
        return Err(refused("x length does not match cols"));
    }
    let kind = tensor.ggml.ok_or_else(|| refused("missing GGUF type"))?;
    let library = library(device)?;
    let pipeline = pipeline(device, &library, "gemv_ggml")?;
    let x_buffer = upload_f32(device, x)?;
    let y = device.allocate(tensor.rows * 4)?;
    let cols = u32::try_from(tensor.cols).map_err(|_| refused("cols exceed u32"))?;
    let rows = u32::try_from(tensor.rows).map_err(|_| refused("rows exceed u32"))?;
    let kind_id = kind.id();
    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    let started = Instant::now();
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&tensor.packed, tensor.packed_offset, 0)?;
        encoder.set_buffer(&x_buffer, 0, 1)?;
        encoder.set_buffer(&y, 0, 2)?;
        encoder.set_bytes(&cols.to_le_bytes(), 3)?;
        encoder.set_bytes(&rows.to_le_bytes(), 4)?;
        encoder.set_bytes(&kind_id.to_le_bytes(), 5)?;
        encoder.dispatch([tensor.rows, 1, 1], [32, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    let gpu = command.gpu_seconds();
    let seconds = if gpu > 0.0 {
        gpu
    } else {
        started.elapsed().as_secs_f64()
    };
    Ok((read_f32(&y, tensor.rows), seconds))
}

/// [`gemv_default`] with the default kernel dispatched `iterations` times.
///
/// # Errors
/// As [`gemv_default`].
pub fn gemv_select(
    device: &Device,
    tensor: &GpuAffine,
    x: &[f32],
    iterations: u32,
) -> Result<(Vec<f32>, f64)> {
    if let Some(candidate) = default_candidate(tensor.bits, ShapeClass::Gemv)
        && candidate.kernel == "gemv_q4_splitk"
        && (!tensor.side_bf16 || tensor.bits == 4)
        && tensor.cols % (candidate.splits * 32) == 0
    {
        return gemv_split_repeat(device, tensor, x, candidate.splits, iterations);
    }
    gemv_repeat(device, tensor, x, iterations)
}

/// `y = dequant(weights) · x` with the fixed single-block kernel.
///
/// Used by the tests to pin one kernel against the reference independently of
/// whatever the registry currently prefers.
///
/// # Errors
/// Returns an error when the geometry violates a kernel invariant or the GPU
/// reports a failure.
pub fn gemv_block(device: &Device, tensor: &GpuAffine, x: &[f32]) -> Result<Vec<f32>> {
    gemv_repeat(device, tensor, x, 1).map(|(y, _)| y)
}

/// GEMV executed `iterations` times in one command buffer.
///
/// Returns the final output and the measured seconds. Repeating inside one
/// command buffer measures the kernel rather than the per-commit driver cost.
///
/// # Errors
/// As [`gemv`].
pub fn gemv_repeat(
    device: &Device,
    tensor: &GpuAffine,
    x: &[f32],
    iterations: u32,
) -> Result<(Vec<f32>, f64)> {
    if tensor.is_gguf() {
        return gemv_gguf(device, tensor, x)
            .map(|(values, _)| (values, 0.0 * f64::from(iterations)));
    }
    tensor.validate()?;
    if x.len() != tensor.cols {
        return Err(refused("x length does not match cols"));
    }
    let library = library(device)?;
    let pipeline = pipeline(device, &library, tensor.gemv_kernel())?;
    let x_buffer = upload_f32(device, x)?;
    let y = device.allocate(tensor.rows * 4)?;
    let cols = u32::try_from(tensor.cols).map_err(|_| refused("cols exceed u32"))?;
    let group = u32::try_from(tensor.group).map_err(|_| refused("group exceeds u32"))?;
    let rows = u32::try_from(tensor.rows).map_err(|_| refused("rows exceed u32"))?;

    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    let started = Instant::now();
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&tensor.packed, tensor.packed_offset, 0)?;
        encoder.set_buffer(&tensor.scales, tensor.scales_offset, 1)?;
        encoder.set_buffer(&tensor.biases, tensor.biases_offset, 2)?;
        encoder.set_buffer(&x_buffer, 0, 3)?;
        encoder.set_buffer(&y, 0, 4)?;
        encoder.set_bytes(&cols.to_le_bytes(), 5)?;
        encoder.set_bytes(&group.to_le_bytes(), 6)?;
        encoder.set_bytes(&rows.to_le_bytes(), 7)?;
        for _ in 0..iterations.max(1) {
            encoder.dispatch([tensor.rows.div_ceil(4), 1, 1], [128, 1, 1]);
        }
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    let gpu = command.gpu_seconds();
    let seconds = if gpu > 0.0 {
        gpu
    } else {
        started.elapsed().as_secs_f64()
    };
    Ok((read_f32(&y, tensor.rows), seconds))
}

/// One independent matrix-vector product in a [`gemv_batch`] call.
pub struct GemvJob<'a> {
    /// Weight matrix.
    pub tensor: &'a GpuAffine,
    /// Input vector, length `tensor.cols`.
    pub x: &'a [f32],
}

thread_local! {
    static GEMV_PARTS: std::cell::RefCell<[u128; 4]> = const { std::cell::RefCell::new([0; 4]) };
}

/// Time split of `gemv_batch`: upload, allocate, submit, read back, all in nanoseconds.
pub fn take_gemv_parts() -> [u128; 4] {
    GEMV_PARTS.with(|value| value.replace([0; 4]))
}

fn add_part(index: usize, nanos: u128) {
    GEMV_PARTS.with(|value| value.borrow_mut()[index] += nanos);
}

/// Several independent GEMVs encoded into one command buffer.
///
/// Decode issues dozens of projections per layer; committing each one
/// separately spends more time in the driver than in the memory system. This
/// keeps every dispatch in one command buffer and copies the results back once.
///
/// # Errors
/// Returns an error when any geometry is invalid or the GPU reports a failure.
pub fn gemv_batch(device: &Device, jobs: &[GemvJob<'_>]) -> Result<Vec<Vec<f32>>> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    if jobs.iter().any(|job| job.tensor.is_gguf()) {
        let mut out = Vec::with_capacity(jobs.len());
        for job in jobs {
            out.push(gemv_default(device, job.tensor, job.x)?.0);
        }
        return Ok(out);
    }
    let library = library(device)?;
    let mut pipelines: std::collections::HashMap<&'static str, ComputePipeline> =
        std::collections::HashMap::new();
    let mut x_buffers = Vec::with_capacity(jobs.len());
    let mut y_buffers = Vec::with_capacity(jobs.len());
    let mut geometry = Vec::with_capacity(jobs.len());
    for job in jobs {
        job.tensor.validate()?;
        if job.x.len() != job.tensor.cols {
            return Err(refused("x length does not match cols"));
        }
        let kernel = job.tensor.gemv_kernel();
        if let std::collections::hash_map::Entry::Vacant(slot) = pipelines.entry(kernel) {
            slot.insert(pipeline(device, &library, kernel)?);
        }
        let start = Instant::now();
        x_buffers.push(upload_f32(device, job.x)?);
        add_part(0, start.elapsed().as_nanos());
        let start = Instant::now();
        y_buffers.push(device.allocate(job.tensor.rows * 4)?);
        add_part(1, start.elapsed().as_nanos());
        geometry.push((
            u32::try_from(job.tensor.cols).map_err(|_| refused("cols exceed u32"))?,
            u32::try_from(job.tensor.group).map_err(|_| refused("group exceeds u32"))?,
            u32::try_from(job.tensor.rows).map_err(|_| refused("rows exceed u32"))?,
        ));
    }

    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    {
        let encoder = command.compute()?;
        for (index, job) in jobs.iter().enumerate() {
            encoder.set_pipeline(&pipelines[job.tensor.gemv_kernel()]);
            encoder.set_buffer(&job.tensor.packed, job.tensor.packed_offset, 0)?;
            encoder.set_buffer(&job.tensor.scales, job.tensor.scales_offset, 1)?;
            encoder.set_buffer(&job.tensor.biases, job.tensor.biases_offset, 2)?;
            encoder.set_buffer(&x_buffers[index], 0, 3)?;
            encoder.set_buffer(&y_buffers[index], 0, 4)?;
            let (cols, group, rows) = geometry[index];
            encoder.set_bytes(&cols.to_le_bytes(), 5)?;
            encoder.set_bytes(&group.to_le_bytes(), 6)?;
            encoder.set_bytes(&rows.to_le_bytes(), 7)?;
            encoder.dispatch([job.tensor.rows.div_ceil(4), 1, 1], [128, 1, 1]);
        }
    }
    let start = Instant::now();
    command.commit();
    command.wait_until_completed();
    add_part(2, start.elapsed().as_nanos());
    command.check()?;
    let start = Instant::now();
    let out = jobs
        .iter()
        .zip(y_buffers.iter())
        .map(|(job, y)| read_f32(y, job.tensor.rows))
        .collect();
    add_part(3, start.elapsed().as_nanos());
    Ok(out)
}

/// Throughput of [`gemv_repeat`] in bytes per second, counting weight bytes only.
///
/// # Errors
/// As [`gemv_repeat`].
pub fn gemv_bandwidth(
    device: &Device,
    tensor: &GpuAffine,
    x: &[f32],
    iterations: u32,
) -> Result<f64> {
    let (_, seconds) = gemv_repeat(device, tensor, x, iterations)?;
    Ok(weight_bytes(tensor) * f64::from(iterations) / seconds)
}

/// Split-K GEMV: each row is reduced by `splits` threadgroups, then summed.
///
/// # Errors
/// Returns an error when `splits` is zero, does not divide `cols` into whole
/// 32-value blocks, or the GPU reports a failure.
pub fn gemv_split(
    device: &Device,
    tensor: &GpuAffine,
    x: &[f32],
    splits: usize,
) -> Result<Vec<f32>> {
    gemv_split_repeat(device, tensor, x, splits, 1).map(|(y, _)| y)
}

/// Split-K GEMV executed `iterations` times in one command buffer.
///
/// # Errors
/// As [`gemv_split`].
pub fn gemv_split_repeat(
    device: &Device,
    tensor: &GpuAffine,
    x: &[f32],
    splits: usize,
    iterations: u32,
) -> Result<(Vec<f32>, f64)> {
    tensor.validate()?;
    if tensor.bits != 4 {
        return Err(refused("split-K is 4-bit only"));
    }
    if splits == 0 || tensor.cols % (splits * 32) != 0 {
        return Err(refused("splits must divide cols into 32-value blocks"));
    }
    if x.len() != tensor.cols {
        return Err(refused("x length does not match cols"));
    }
    let library = library(device)?;
    let split_kernel = if tensor.side_bf16 {
        "gemv_q4_splitk_bf16"
    } else {
        "gemv_q4_splitk"
    };
    let split_pipeline = pipeline(device, &library, split_kernel)?;
    let reduce_pipeline = pipeline(device, &library, "gemv_reduce_splits")?;
    let x_buffer = upload_f32(device, x)?;
    let partial = device.allocate(tensor.rows * splits * 4)?;
    let y = device.allocate(tensor.rows * 4)?;
    let cols = u32::try_from(tensor.cols).map_err(|_| refused("cols exceed u32"))?;
    let group = u32::try_from(tensor.group).map_err(|_| refused("group exceeds u32"))?;
    let rows = u32::try_from(tensor.rows).map_err(|_| refused("rows exceed u32"))?;
    let split_count = u32::try_from(splits).map_err(|_| refused("splits exceed u32"))?;

    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    let started = Instant::now();
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&split_pipeline);
        encoder.set_buffer(&tensor.packed, tensor.packed_offset, 0)?;
        encoder.set_buffer(&tensor.scales, tensor.scales_offset, 1)?;
        encoder.set_buffer(&tensor.biases, tensor.biases_offset, 2)?;
        encoder.set_buffer(&x_buffer, 0, 3)?;
        encoder.set_buffer(&partial, 0, 4)?;
        encoder.set_bytes(&cols.to_le_bytes(), 5)?;
        encoder.set_bytes(&group.to_le_bytes(), 6)?;
        encoder.set_bytes(&rows.to_le_bytes(), 7)?;
        encoder.set_bytes(&split_count.to_le_bytes(), 8)?;
        for _ in 0..iterations.max(1) {
            encoder.dispatch([tensor.rows.div_ceil(4), splits, 1], [128, 1, 1]);
        }
    }
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&reduce_pipeline);
        encoder.set_buffer(&partial, 0, 0)?;
        encoder.set_buffer(&y, 0, 1)?;
        encoder.set_bytes(&rows.to_le_bytes(), 2)?;
        encoder.set_bytes(&split_count.to_le_bytes(), 3)?;
        encoder.dispatch([tensor.rows.div_ceil(64), 1, 1], [64, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    let gpu = command.gpu_seconds();
    let seconds = if gpu > 0.0 {
        gpu
    } else {
        started.elapsed().as_secs_f64()
    };
    Ok((read_f32(&y, tensor.rows), seconds))
}

/// Throughput of [`gemv_split_repeat`] in bytes per second.
///
/// # Errors
/// As [`gemv_split_repeat`].
pub fn gemv_split_bandwidth(
    device: &Device,
    tensor: &GpuAffine,
    x: &[f32],
    splits: usize,
    iterations: u32,
) -> Result<f64> {
    let (_, seconds) = gemv_split_repeat(device, tensor, x, splits, iterations)?;
    Ok(weight_bytes(tensor) * f64::from(iterations) / seconds)
}

/// `Y = X · dequant(weights)ᵀ` for `batch` activation rows (prefill path).
///
/// # Errors
/// Returns an error when the matrix is neither 4-bit nor 8-bit, `batch` is
/// zero, or the GPU reports a failure.
pub fn gemm(device: &Device, tensor: &GpuAffine, x: &[f32], batch: usize) -> Result<Vec<f32>> {
    gemm_repeat(device, tensor, x, batch, 1).map(|(y, _)| y)
}

/// GEMM executed `iterations` times in one command buffer.
///
/// Both affine widths the engine ships have a tiled kernel: 4-bit for the
/// primary path and 8-bit for the draft backbone.
///
/// # Errors
/// As [`gemm`].
pub fn gemm_repeat(
    device: &Device,
    tensor: &GpuAffine,
    x: &[f32],
    batch: usize,
    iterations: u32,
) -> Result<(Vec<f32>, f64)> {
    tensor.validate()?;
    let kernel = match tensor.bits {
        4 if tensor.side_bf16 => "gemm_q4_bf16",
        4 => "gemm_q4",
        8 => "gemm_q8",
        _ => return Err(refused("the tiled GEMM is 4-bit or 8-bit only")),
    };
    if batch == 0 || x.len() != batch * tensor.cols {
        return Err(refused("x length does not match batch x cols"));
    }
    let library = library(device)?;
    let pipeline = pipeline(device, &library, kernel)?;
    let x_buffer = upload_f32(device, x)?;
    let y = device.allocate(batch * tensor.rows * 4)?;
    let cols = u32::try_from(tensor.cols).map_err(|_| refused("cols exceed u32"))?;
    let group = u32::try_from(tensor.group).map_err(|_| refused("group exceeds u32"))?;
    let rows = u32::try_from(tensor.rows).map_err(|_| refused("rows exceed u32"))?;
    let batch = u32::try_from(batch).map_err(|_| refused("batch exceeds u32"))?;

    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    let started = Instant::now();
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&tensor.packed, tensor.packed_offset, 0)?;
        encoder.set_buffer(&tensor.scales, tensor.scales_offset, 1)?;
        encoder.set_buffer(&tensor.biases, tensor.biases_offset, 2)?;
        encoder.set_buffer(&x_buffer, 0, 3)?;
        encoder.set_buffer(&y, 0, 4)?;
        encoder.set_bytes(&cols.to_le_bytes(), 5)?;
        encoder.set_bytes(&group.to_le_bytes(), 6)?;
        encoder.set_bytes(&rows.to_le_bytes(), 7)?;
        encoder.set_bytes(&batch.to_le_bytes(), 8)?;
        for _ in 0..iterations.max(1) {
            encoder.dispatch(
                [
                    tensor.rows.div_ceil(32),
                    usize::try_from(batch).unwrap_or(0).div_ceil(32),
                    1,
                ],
                [1024, 1, 1],
            );
        }
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    let gpu = command.gpu_seconds();
    let seconds = if gpu > 0.0 {
        gpu
    } else {
        started.elapsed().as_secs_f64()
    };
    Ok((read_f32(&y, batch as usize * tensor.rows), seconds))
}

/// 4-bit GEMM on the fp16 matrix units for multi-row chunks.
///
/// The kernel needs `batch` and the output stride padded to 64, so the result
/// is copied back into a dense `batch x rows` vector here.
///
/// # Errors
/// Returns an error when the matrix is not 4-bit or the GPU fails.
pub fn gemm_simd(device: &Device, tensor: &GpuAffine, x: &[f32], batch: usize) -> Result<Vec<f32>> {
    gemm_simd_repeat(device, tensor, x, batch, 1).map(|(y, _)| y)
}

/// [`gemm_simd`] executed `iterations` times in one command buffer.
///
/// # Errors
/// As [`gemm_simd`].
pub fn gemm_simd_repeat(
    device: &Device,
    tensor: &GpuAffine,
    x: &[f32],
    batch: usize,
    iterations: u32,
) -> Result<(Vec<f32>, f64)> {
    gemm_simd_strided(device, tensor, x, batch, tensor.cols, iterations)
}

/// Same GEMM over activation rows `x_ld` floats apart.
///
/// # Errors
/// As [`gemm_simd_repeat`], plus a stride shorter than `cols`.
pub fn gemm_simd_strided(
    device: &Device,
    tensor: &GpuAffine,
    x: &[f32],
    batch: usize,
    x_ld: usize,
    iterations: u32,
) -> Result<(Vec<f32>, f64)> {
    tensor.validate()?;
    if tensor.bits != 4 {
        return Err(refused("the tensor-core GEMM is 4-bit only"));
    }
    if batch == 0 || x_ld < tensor.cols || x.len() != batch * x_ld {
        return Err(refused("x length does not match batch x x_ld"));
    }
    let library = library(device)?;
    let pipeline = pipeline(device, &library, "gemm_q4_simd")?;
    let x_buffer = upload_f32(device, x)?;
    let ld = tensor.rows.div_ceil(128) * 128;
    let padded = batch.div_ceil(128) * 128;
    let y = device.allocate(padded * ld * 4)?;
    let cols = u32::try_from(tensor.cols).map_err(|_| refused("cols exceed u32"))?;
    let group = u32::try_from(tensor.group).map_err(|_| refused("group exceed u32"))?;
    let rows = u32::try_from(tensor.rows).map_err(|_| refused("rows exceed u32"))?;
    let batch32 = u32::try_from(batch).map_err(|_| refused("batch exceeds u32"))?;
    let ld32 = u32::try_from(ld).map_err(|_| refused("stride exceeds u32"))?;
    let x_ld32 = u32::try_from(x_ld).map_err(|_| refused("x stride exceeds u32"))?;

    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    let started = Instant::now();
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&tensor.packed, tensor.packed_offset, 0)?;
        encoder.set_buffer(&tensor.scales, tensor.scales_offset, 1)?;
        encoder.set_buffer(&tensor.biases, tensor.biases_offset, 2)?;
        encoder.set_buffer(&x_buffer, 0, 3)?;
        encoder.set_buffer(&y, 0, 4)?;
        encoder.set_bytes(&cols.to_le_bytes(), 5)?;
        encoder.set_bytes(&group.to_le_bytes(), 6)?;
        encoder.set_bytes(&rows.to_le_bytes(), 7)?;
        encoder.set_bytes(&batch32.to_le_bytes(), 8)?;
        encoder.set_bytes(&ld32.to_le_bytes(), 9)?;
        encoder.set_bytes(&x_ld32.to_le_bytes(), 10)?;
        // Zero span means the whole reduction in one grid layer.
        encoder.set_bytes(&0u32.to_le_bytes(), 11)?;
        encoder.set_bytes(&0u32.to_le_bytes(), 12)?;
        for _ in 0..iterations.max(1) {
            encoder.dispatch([ld.div_ceil(64), padded.div_ceil(128), 1], [256, 1, 1]);
        }
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    let gpu = command.gpu_seconds();
    let seconds = if gpu > 0.0 {
        gpu
    } else {
        started.elapsed().as_secs_f64()
    };
    let bytes = y.as_slice();
    let mut out = Vec::with_capacity(batch * tensor.rows);
    // Copy the valid rows out of the padded tile layout.
    for m in 0..batch {
        let at = m * ld * 4;
        out.extend(
            bytes[at..at + tensor.rows * 4]
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
        );
    }
    Ok((out, seconds))
}

/// Expands one 4-bit matrix into a half-precision copy on the device.
///
/// # Errors
/// Returns an error when the matrix is not 4-bit or the GPU fails.
pub fn repack_half(device: &Device, tensor: &GpuAffine) -> Result<Buffer> {
    tensor.validate()?;
    if tensor.bits != 4 {
        return Err(refused("only 4-bit matrices repack into half"));
    }
    let library = library(device)?;
    let pipeline = pipeline(
        device,
        &library,
        if tensor.side_bf16 {
            "unpack_q4_half_bf16"
        } else {
            "unpack_q4_half"
        },
    )?;
    let padded_rows = tensor.rows.div_ceil(64) * 64;
    let out = device.allocate(padded_rows * tensor.cols * 2)?;
    let cols = u32::try_from(tensor.cols).map_err(|_| refused("cols exceed u32"))?;
    let group = u32::try_from(tensor.group).map_err(|_| refused("group exceeds u32"))?;
    let count =
        u32::try_from(tensor.rows * tensor.cols).map_err(|_| refused("count exceeds u32"))?;
    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&tensor.packed, tensor.packed_offset, 0)?;
        encoder.set_buffer(&tensor.scales, tensor.scales_offset, 1)?;
        encoder.set_buffer(&tensor.biases, tensor.biases_offset, 2)?;
        encoder.set_buffer(&out, 0, 3)?;
        encoder.set_bytes(&cols.to_le_bytes(), 4)?;
        encoder.set_bytes(&group.to_le_bytes(), 5)?;
        if tensor.side_bf16 {
            let words = u32::try_from(tensor.rows * (tensor.cols / 8))
                .map_err(|_| refused("words exceed u32"))?;
            let dst_words = u32::try_from(padded_rows * (tensor.cols / 8))
                .map_err(|_| refused("pad words exceed u32"))?;
            encoder.set_bytes(&words.to_le_bytes(), 6)?;
            encoder.set_bytes(&dst_words.to_le_bytes(), 7)?;
            encoder.dispatch([(dst_words as usize).div_ceil(256), 1, 1], [256, 1, 1]);
        } else {
            encoder.set_bytes(&count.to_le_bytes(), 6)?;
            encoder.dispatch([(count as usize).div_ceil(256), 1, 1], [256, 1, 1]);
        }
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    Ok(out)
}

/// Folds a low-rank update into an F16 weight copy in place.
///
/// # Errors
/// Returns an error for an empty shape or a failed GPU dispatch.
pub fn merge_lora_half(
    device: &Device,
    w16: &Buffer,
    rows: usize,
    cols: usize,
    a: &Buffer,
    a_off: usize,
    b: &Buffer,
    b_off: usize,
    scale: f32,
) -> Result<()> {
    if rows == 0 || cols == 0 {
        return Err(refused("empty LoRA merge"));
    }
    let library = library(device)?;
    let pipeline = pipeline(device, &library, "lora_merge_w16")?;
    let count = rows * cols;
    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(a, a_off, 0)?;
        encoder.set_buffer(b, b_off, 1)?;
        encoder.set_buffer(w16, 0, 2)?;
        encoder.set_bytes(&(rows as u32).to_le_bytes(), 3)?;
        encoder.set_bytes(&(cols as u32).to_le_bytes(), 4)?;
        encoder.set_bytes(&scale.to_bits().to_le_bytes(), 5)?;
        encoder.dispatch([count.div_ceil(256), 1, 1], [256, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    Ok(())
}

/// Repacks a 4-bit affine matrix into tiled 64-row planes for the register GEMM.
///
/// # Errors
/// Returns an error for a non-4-bit matrix or a failed GPU dispatch.
pub fn repack_tiled4(device: &Device, tensor: &GpuAffine) -> Result<(Buffer, Buffer, usize)> {
    tensor.validate()?;
    if tensor.bits != 4 || tensor.group != 64 || !tensor.side_bf16 || tensor.cols % 64 != 0 {
        return Err(refused("tiled repack needs 4-bit group 64 bf16 sides"));
    }
    let library = library(device)?;
    let pipeline = pipeline(device, &library, "dense_repack4")?;
    let padded = tensor.rows.div_ceil(64) * 64;
    let groups = tensor.cols / 32;
    let units = tensor.cols / 64;
    let plane0 = device.allocate(padded * groups * 16)?;
    let meta = device.allocate(padded * units * 4)?;
    let rows = u32::try_from(tensor.rows).map_err(|_| refused("rows exceed u32"))?;
    let pad = u32::try_from(padded).map_err(|_| refused("padded rows exceed u32"))?;
    let cols = u32::try_from(tensor.cols).map_err(|_| refused("cols exceed u32"))?;
    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&tensor.packed, tensor.packed_offset, 0)?;
        encoder.set_buffer(&tensor.scales, tensor.scales_offset, 1)?;
        encoder.set_buffer(&tensor.biases, tensor.biases_offset, 2)?;
        encoder.set_buffer(&plane0, 0, 3)?;
        encoder.set_buffer(&meta, 0, 4)?;
        let params: Vec<u8> = [rows, pad, cols]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        encoder.set_bytes(&params, 5)?;
        let total = padded * groups;
        encoder.dispatch([total.div_ceil(256), 1, 1], [256, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    Ok((plane0, meta, padded))
}

/// Repacks a 4-bit affine matrix into natural-order 64-row planes for MoE.
///
/// # Errors
/// Returns an error for a non-4-bit tensor or a failed GPU dispatch.
pub fn repack_expert4(device: &Device, tensor: &GpuAffine) -> Result<(Buffer, Buffer, usize)> {
    tensor.validate()?;
    if tensor.bits != 4 || tensor.group != 64 || !tensor.side_bf16 || tensor.cols % 64 != 0 {
        return Err(refused("expert tiled repack needs 4-bit group 64 bf16 sides"));
    }
    let library = library(device)?;
    let pipeline = pipeline(device, &library, "expert_repack4")?;
    let padded = tensor.rows.div_ceil(64) * 64;
    let groups = tensor.cols / 32;
    let units = tensor.cols / 64;
    let plane0 = device.allocate(padded * groups * 16)?;
    let meta = device.allocate(padded * units * 4)?;
    let rows = u32::try_from(tensor.rows).map_err(|_| refused("rows exceed u32"))?;
    let pad = u32::try_from(padded).map_err(|_| refused("padded rows exceed u32"))?;
    let cols = u32::try_from(tensor.cols).map_err(|_| refused("cols exceed u32"))?;
    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&tensor.packed, tensor.packed_offset, 0)?;
        encoder.set_buffer(&tensor.scales, tensor.scales_offset, 1)?;
        encoder.set_buffer(&tensor.biases, tensor.biases_offset, 2)?;
        encoder.set_buffer(&plane0, 0, 3)?;
        encoder.set_buffer(&meta, 0, 4)?;
        let params: Vec<u8> = [rows, pad, cols]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        encoder.set_bytes(&params, 5)?;
        let total = padded * groups;
        encoder.dispatch([total.div_ceil(256), 1, 1], [256, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    Ok((plane0, meta, padded))
}

/// Repacks an 8-bit affine matrix into tiled 64-row planes with half meta.
///
/// # Errors
/// Returns an error for a non-8-bit matrix or a failed GPU dispatch.
pub fn repack_tiled8(device: &Device, tensor: &GpuAffine) -> Result<(Buffer, Buffer, usize)> {
    tensor.validate()?;
    if tensor.bits != 8 || tensor.group != 64 || tensor.side_bf16 {
        return Err(refused(
            "tiled 8-bit repack needs 8-bit group 64 half sides",
        ));
    }
    let library = library(device)?;
    let pipeline = pipeline(device, &library, "dense_repack8")?;
    let padded = tensor.rows.div_ceil(64) * 64;
    let groups = tensor.cols / 32;
    let units = tensor.cols / 64;
    let plane0 = device.allocate(padded * groups * 32)?;
    let meta = device.allocate(padded * units * 4)?;
    let rows = u32::try_from(tensor.rows).map_err(|_| refused("rows exceed u32"))?;
    let pad = u32::try_from(padded).map_err(|_| refused("padded rows exceed u32"))?;
    let cols = u32::try_from(tensor.cols).map_err(|_| refused("cols exceed u32"))?;
    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&tensor.packed, tensor.packed_offset, 0)?;
        encoder.set_buffer(&tensor.scales, tensor.scales_offset, 1)?;
        encoder.set_buffer(&tensor.biases, tensor.biases_offset, 2)?;
        encoder.set_buffer(&plane0, 0, 3)?;
        encoder.set_buffer(&meta, 0, 4)?;
        let params: Vec<u8> = [rows, pad, cols]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        encoder.set_bytes(&params, 5)?;
        let total = padded * groups;
        encoder.dispatch([total.div_ceil(256), 1, 1], [256, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    Ok((plane0, meta, padded))
}

/// Repacks a hyper up projection into the interleaved 16-column half layout.
///
/// # Errors
/// Returns an error for a non-4-bit matrix or a failed GPU dispatch.
pub fn repack_half_hyper(device: &Device, tensor: &GpuAffine, hidden: usize) -> Result<Buffer> {
    tensor.validate()?;
    if tensor.bits != 4 || tensor.group != 64 || tensor.cols % 64 != 0 {
        return Err(refused("hyper repack needs 4-bit group 64 columns"));
    }
    let library = library(device)?;
    let pipeline = pipeline(device, &library, "unpack_q4_half_hyper_bf16")?;
    let out = device.allocate(tensor.rows * tensor.cols * 2)?;
    let cols = u32::try_from(tensor.cols).map_err(|_| refused("cols exceed u32"))?;
    let group = u32::try_from(tensor.group).map_err(|_| refused("group exceeds u32"))?;
    let hidden = u32::try_from(hidden).map_err(|_| refused("hidden exceeds u32"))?;
    let words =
        u32::try_from(tensor.rows * (tensor.cols / 8)).map_err(|_| refused("words exceed u32"))?;
    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&tensor.packed, tensor.packed_offset, 0)?;
        encoder.set_buffer(&tensor.scales, tensor.scales_offset, 1)?;
        encoder.set_buffer(&tensor.biases, tensor.biases_offset, 2)?;
        encoder.set_buffer(&out, 0, 3)?;
        encoder.set_bytes(&cols.to_le_bytes(), 4)?;
        encoder.set_bytes(&group.to_le_bytes(), 5)?;
        encoder.set_bytes(&hidden.to_le_bytes(), 6)?;
        encoder.set_bytes(&words.to_le_bytes(), 7)?;
        encoder.dispatch([(words as usize).div_ceil(256), 1, 1], [256, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    Ok(out)
}

/// Half-precision weight matrix for [`gemm_f16_repeat`], laid out row-major as `[rows][cols]`.
///
/// # Errors
/// Returns an error when the allocation fails.
pub fn upload_f16_matrix(
    device: &Device,
    values: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Buffer> {
    if values.len() != rows * cols {
        return Err(refused("f16 matrix length does not match rows x cols"));
    }
    let mut bytes = Vec::with_capacity(rows * cols * 2);
    for value in values {
        bytes.extend_from_slice(&half::to_f16(*value).to_le_bytes());
    }
    device.upload(&bytes)
}

/// The prefill tile with half weights, which is how much of the 4-bit GEMM is dequant.
///
/// # Errors
/// Returns an error when the shapes do not agree or the GPU fails.
pub fn gemm_f16_repeat(
    device: &Device,
    w: &Buffer,
    rows: usize,
    cols: usize,
    x: &[f32],
    batch: usize,
    iterations: u32,
) -> Result<(Vec<f32>, f64)> {
    if batch == 0 || x.len() != batch * cols {
        return Err(refused("x length does not match batch x cols"));
    }
    let library = library(device)?;
    let pipeline = pipeline(device, &library, "gemm_f16_m64n128_k32d")?;
    let x_buffer = upload_f32(device, x)?;
    let ld = rows.div_ceil(128) * 128;
    let y = device.allocate(batch.div_ceil(64) * 64 * ld * 4)?;
    let cols32 = u32::try_from(cols).map_err(|_| refused("cols exceed u32"))?;
    let rows32 = u32::try_from(rows).map_err(|_| refused("rows exceed u32"))?;
    let batch32 = u32::try_from(batch).map_err(|_| refused("batch exceeds u32"))?;
    let ld32 = u32::try_from(ld).map_err(|_| refused("stride exceeds u32"))?;
    let x_ld32 = cols32;

    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(w, 0, 0)?;
        encoder.set_buffer(&x_buffer, 0, 1)?;
        encoder.set_buffer(&y, 0, 2)?;
        encoder.set_bytes(&cols32.to_le_bytes(), 3)?;
        encoder.set_bytes(&rows32.to_le_bytes(), 4)?;
        encoder.set_bytes(&batch32.to_le_bytes(), 5)?;
        encoder.set_bytes(&ld32.to_le_bytes(), 6)?;
        encoder.set_bytes(&x_ld32.to_le_bytes(), 7)?;
        // Zero span means the whole reduction in one grid layer.
        encoder.set_bytes(&0u32.to_le_bytes(), 8)?;
        encoder.set_bytes(&0u32.to_le_bytes(), 9)?;
        encoder.set_threadgroup_memory(24704, 0);
        for _ in 0..iterations.max(1) {
            encoder.dispatch([ld.div_ceil(128), batch.div_ceil(64), 1], [256, 1, 1]);
        }
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    let gpu = command.gpu_seconds();
    let seconds = if gpu > 0.0 { gpu } else { 0.0 };
    let bytes = y.as_slice();
    let mut out = Vec::with_capacity(batch * rows);
    // The tile stride is padded to 128 output columns, so the valid rows are gathered.
    for m in 0..batch {
        let at = m * ld * 4;
        out.extend(
            bytes[at..at + rows * 4]
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
        );
    }
    Ok((out, seconds))
}

/// Expert-major order of the `(token, expert)` pairs a `MoE` layer routed to.
#[derive(Debug, Clone, Default)]
pub struct MoeGroups {
    /// Assignments routed to each expert.
    pub counts: Vec<u32>,
    /// Index of the first assignment of each expert in the routed order.
    pub offsets: Vec<u32>,
    /// First padded row of each expert; the last entry is the row total.
    pub padded: Vec<u32>,
    /// Token index of every padded row.
    pub tokens: Vec<u32>,
    /// Padded row of every routed assignment, in the order they arrived.
    pub slots: Vec<u32>,
    /// Rows per tile that the padded layout was built for.
    pub pad: u32,
}

impl MoeGroups {
    /// Sorts `(token, expert)` pairs into the layout the grouped GEMM wants.
    ///
    /// # Errors
    /// Returns an error when an expert index is out of range.
    pub fn build(experts: usize, pairs: &[(u32, u32)]) -> Result<Self> {
        Self::build_padded(experts, pairs, 64)
    }

    /// Same sort but with a chosen tile height, 16 or 64.
    ///
    /// # Errors
    /// Returns an error when an expert index is out of range or `pad` is not a
    /// supported tile height.
    pub fn build_padded(experts: usize, pairs: &[(u32, u32)], pad: u32) -> Result<Self> {
        if experts == 0 {
            return Err(refused("the grouped GEMM needs at least one expert"));
        }
        if pad != 16 && pad != 64 {
            return Err(refused("tile height must be 16 or 64"));
        }
        let mut counts = vec![0u32; experts];
        for &(_, expert) in pairs {
            let index = usize::try_from(expert).map_err(|_| refused("expert index"))?;
            let slot = counts
                .get_mut(index)
                .ok_or_else(|| refused("expert index is out of range"))?;
            *slot += 1;
        }
        let mut offsets = vec![0u32; experts + 1];
        let mut padded = vec![0u32; experts + 1];
        for expert in 0..experts {
            offsets[expert + 1] = offsets[expert] + counts[expert];
            let groups = counts[expert].div_ceil(pad);
            padded[expert + 1] = padded[expert] + groups * pad;
        }
        let mut tokens = vec![0u32; padded[experts] as usize];
        let mut slots = vec![0u32; pairs.len()];
        let mut cursor = offsets.clone();
        for (at, &(token, expert)) in pairs.iter().enumerate() {
            let e = expert as usize;
            let row = padded[e] + (cursor[e] - offsets[e]);
            cursor[e] += 1;
            tokens[row as usize] = token;
            slots[at] = row;
        }
        Ok(Self {
            counts,
            offsets,
            padded,
            tokens,
            slots,
            pad,
        })
    }

    /// Number of tiles the widest expert needs at this tile height.
    fn group_count(&self) -> u32 {
        self.counts
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .div_ceil(self.pad)
    }
}

/// Grouped 4-bit GEMM over expert-sorted assignments.
///
/// `tensor` is expert 0 and every expert follows it in the same buffer, `rows`
/// apart. Returns the padded output, `padded[experts] * rows` floats; use
/// [`MoeGroups::slots`] to pick the rows that carry a real assignment.
///
/// # Errors
/// Returns an error for a non-4-bit tensor, a short `x`, or a failed dispatch.
pub fn moe_gather(
    device: &Device,
    tensor: &GpuAffine,
    x: &[f32],
    groups: &MoeGroups,
) -> Result<Vec<f32>> {
    moe_gather_repeat(device, tensor, x, groups, 1).map(|(out, _)| out)
}

/// Same as [`moe_gather`], but dispatches `iterations` times and returns the time.
///
/// # Errors
/// As [`moe_gather`].
pub fn moe_gather_repeat(
    device: &Device,
    tensor: &GpuAffine,
    x: &[f32],
    groups: &MoeGroups,
    iterations: u32,
) -> Result<(Vec<f32>, f64)> {
    tensor.validate()?;
    if tensor.bits != 4 {
        return Err(refused("the grouped GEMM is 4-bit only"));
    }
    if groups.counts.is_empty() || x.len() % tensor.cols != 0 {
        return Err(refused("x is not a whole number of rows"));
    }
    let total = *groups.padded.last().unwrap_or(&0) as usize;
    if total == 0 {
        return Ok((Vec::new(), 0.0));
    }
    let library = library(device)?;
    let tile64 = groups.pad == 64;
    let name = if tile64 {
        "moe_gather_q4_wide"
    } else {
        "moe_gather_q4_16"
    };
    let pipeline = pipeline(device, &library, name)?;
    let x_buffer = upload_f32(device, x)?;
    let offset_buffer = upload_u32(device, &groups.padded)?;
    let count_buffer = upload_u32(device, &groups.counts)?;
    let assign_buffer = upload_u32(device, &groups.tokens)?;
    let y = device.allocate(total * tensor.rows * 4)?;
    let experts = groups.counts.len();
    let ngroups = groups.group_count().max(1) as usize;
    // Trailing words are the token indirection flag and the z-tile count.
    let params = [
        u32::try_from(tensor.cols).map_err(|_| refused("cols exceed u32"))?,
        u32::try_from(tensor.group).map_err(|_| refused("group exceed u32"))?,
        u32::try_from(tensor.rows).map_err(|_| refused("rows exceed u32"))?,
        0,
        u32::try_from(ngroups).map_err(|_| refused("groups exceed u32"))?,
    ];
    let params = upload_u32(device, &params)?;

    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    let started = Instant::now();
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&tensor.packed, tensor.packed_offset, 0)?;
        encoder.set_buffer(&tensor.scales, tensor.scales_offset, 1)?;
        encoder.set_buffer(&tensor.biases, tensor.biases_offset, 2)?;
        encoder.set_buffer(&x_buffer, 0, 3)?;
        encoder.set_buffer(&y, 0, 4)?;
        encoder.set_buffer(&offset_buffer, 0, 5)?;
        encoder.set_buffer(&count_buffer, 0, 6)?;
        encoder.set_buffer(&assign_buffer, 0, 7)?;
        encoder.set_buffer(&params, 0, 8)?;
        let threads = if tile64 { 256 } else { 64 };
        for _ in 0..iterations.max(1) {
            encoder.dispatch(
                [tensor.rows.div_ceil(64), experts, ngroups],
                [threads, 1, 1],
            );
        }
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    let gpu = command.gpu_seconds();
    let seconds = if gpu > 0.0 {
        gpu
    } else {
        started.elapsed().as_secs_f64()
    };
    let bytes = y.as_slice();
    let mut out = Vec::with_capacity(total * tensor.rows);
    for chunk in bytes[..total * tensor.rows * 4].chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok((out, seconds))
}

/// Issues `groups * iterations * 32` simdgroup matmuls and returns the time.
///
/// This is the matrix-unit ceiling with no weight traffic; a real GEMM can only
/// land below it.
///
/// # Errors
/// Returns an error when the dispatch fails.
pub fn simd_peak(device: &Device, groups: usize, iterations: u32) -> Result<(f64, f64)> {
    let library = library(device)?;
    let pipeline = pipeline(device, &library, "simd_peak")?;
    let out = device.allocate(4)?;
    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&out, 0, 0)?;
        encoder.set_bytes(&iterations.to_le_bytes(), 1)?;
        encoder.dispatch([groups.max(1), 1, 1], [128, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    let seconds = command.gpu_seconds();
    let flops = 2.0 * 512.0 * 8.0 * f64::from(iterations) * groups as f64 * 4.0;
    Ok((seconds, flops))
}

/// Throughput of [`gemm_repeat`] in bytes per second.
///
/// # Errors
/// As [`gemm_repeat`].
pub fn gemm_bandwidth(
    device: &Device,
    tensor: &GpuAffine,
    x: &[f32],
    batch: usize,
    iterations: u32,
) -> Result<f64> {
    let (_, seconds) = gemm_repeat(device, tensor, x, batch, iterations)?;
    Ok(weight_bytes(tensor) * f64::from(iterations) / seconds)
}

/// Fused `rmsnorm(x) · dequant(weights)ᵀ`.
///
/// # Errors
/// Returns an error when `x`, `norm` or `eps` do not match the matrix.
pub fn rmsnorm_linear(
    device: &Device,
    x: &[f32],
    norm: &[f32],
    tensor: &GpuAffine,
    eps: f32,
) -> Result<Vec<f32>> {
    tensor.validate()?;
    if tensor.bits != 4 {
        return Err(refused("rmsnorm_linear is 4-bit only"));
    }
    if x.len() != tensor.cols || norm.len() != tensor.cols {
        return Err(refused("x and norm must be cols wide"));
    }
    let library = library(device)?;
    let pipeline = pipeline(device, &library, "rmsnorm_linear")?;
    let x_buffer = upload_half(device, x)?;
    let norm_buffer = upload_half(device, norm)?;
    let y = device.allocate(tensor.rows * 4)?;
    let cols = u32::try_from(tensor.cols).map_err(|_| refused("cols exceed u32"))?;
    let group = u32::try_from(tensor.group).map_err(|_| refused("group exceeds u32"))?;
    let rows = u32::try_from(tensor.rows).map_err(|_| refused("rows exceed u32"))?;

    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&x_buffer, 0, 0)?;
        encoder.set_buffer(&norm_buffer, 0, 1)?;
        encoder.set_buffer(&tensor.packed, tensor.packed_offset, 2)?;
        encoder.set_buffer(&tensor.scales, tensor.scales_offset, 3)?;
        encoder.set_buffer(&tensor.biases, tensor.biases_offset, 4)?;
        encoder.set_buffer(&y, 0, 5)?;
        encoder.set_bytes(&cols.to_le_bytes(), 6)?;
        encoder.set_bytes(&group.to_le_bytes(), 7)?;
        encoder.set_bytes(&rows.to_le_bytes(), 8)?;
        encoder.set_bytes(&eps.to_le_bytes(), 9)?;
        encoder.dispatch([tensor.rows.div_ceil(4), 1, 1], [128, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    Ok(read_f32(&y, tensor.rows))
}

/// Fused `rmsnorm` over the concatenated Q and K matrices.
///
/// Returns `(q, k)` in row-major order, `q` with `q_rows` rows.
///
/// # Errors
/// Returns an error when the slice lengths do not match the geometry.
#[allow(clippy::too_many_arguments)] // five slices plus width, rows and eps
pub fn rmsnorm_qk(
    device: &Device,
    q: &[f32],
    k: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    width: usize,
    q_rows: usize,
    eps: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if width == 0
        || q_rows == 0
        || q.len() != q_rows * width
        || k.is_empty()
        || k.len() % width != 0
    {
        return Err(refused("q/k geometry does not match width"));
    }
    let k_rows = k.len() / width;
    if q_norm.len() != width || k_norm.len() != width {
        return Err(refused("norm vectors must be one head wide"));
    }
    let library = library(device)?;
    let pipeline = pipeline(device, &library, "rmsnorm_qk")?;
    let q_buffer = upload_half(device, q)?;
    let k_buffer = upload_half(device, k)?;
    let q_norm_buffer = upload_half(device, q_norm)?;
    let k_norm_buffer = upload_half(device, k_norm)?;
    let q_out = device.allocate(q.len() * 2)?;
    let k_out = device.allocate(k.len() * 2)?;
    let width_u32 = u32::try_from(width).map_err(|_| refused("width exceeds u32"))?;
    let q_rows_u32 = u32::try_from(q_rows).map_err(|_| refused("rows exceed u32"))?;
    let total = u32::try_from(q_rows + k_rows).map_err(|_| refused("rows exceed u32"))?;

    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&q_buffer, 0, 0)?;
        encoder.set_buffer(&k_buffer, 0, 1)?;
        encoder.set_buffer(&q_norm_buffer, 0, 2)?;
        encoder.set_buffer(&k_norm_buffer, 0, 3)?;
        encoder.set_buffer(&q_out, 0, 4)?;
        encoder.set_buffer(&k_out, 0, 5)?;
        encoder.set_bytes(&width_u32.to_le_bytes(), 6)?;
        encoder.set_bytes(&q_rows_u32.to_le_bytes(), 7)?;
        encoder.set_bytes(&total.to_le_bytes(), 8)?;
        encoder.set_bytes(&eps.to_le_bytes(), 9)?;
        encoder.dispatch([(q_rows + k_rows).div_ceil(4), 1, 1], [128, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    Ok((read_half(&q_out, q.len()), read_half(&k_out, k.len())))
}

/// Result of a fused `RoPE` + affine-4 KV write.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedTile {
    /// Packed 4-bit codes, eight per word.
    pub packed: Vec<u32>,
    /// One scale per head.
    pub scales: Vec<f32>,
    /// One bias per head.
    pub biases: Vec<f32>,
}

/// Fused `RoPE` + affine-4 quantization for one token's K or V vectors.
///
/// `heads` vectors of `head_dim` values, each quantized as one group. Pass
/// `rope = false` for V, which is written unrotated.
///
/// # Errors
/// Returns an error when `values` is not `heads × head_dim` or `head_dim` is
/// zero.
pub fn rope_kv_quant_write(
    device: &Device,
    values: &[f32],
    heads: usize,
    head_dim: usize,
    position: u32,
    theta: f32,
    rope: bool,
) -> Result<QuantizedTile> {
    // The kernel stages one head in a 1024-float threadgroup tile and packs at
    // most 128 words for it, so a wider head would overrun static storage.
    if head_dim == 0 || head_dim > 1024 || head_dim % 8 != 0 || values.len() != heads * head_dim {
        return Err(refused(
            "values must be heads x head_dim with head_dim % 8 and <= 1024",
        ));
    }
    let library = library(device)?;
    let pipeline = pipeline(device, &library, "rope_kv_quant_write")?;
    let values_buffer = upload_half(device, values)?;
    let words = head_dim / 8;
    let packed = device.allocate(heads * words * 4)?;
    let scales = device.allocate(heads * 2)?;
    let biases = device.allocate(heads * 2)?;
    let head_dim_u32 = u32::try_from(head_dim).map_err(|_| refused("head_dim exceeds u32"))?;
    let rope_flag: u32 = u32::from(rope);

    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&values_buffer, 0, 0)?;
        encoder.set_buffer(&packed, 0, 1)?;
        encoder.set_buffer(&scales, 0, 2)?;
        encoder.set_buffer(&biases, 0, 3)?;
        encoder.set_bytes(&head_dim_u32.to_le_bytes(), 4)?;
        encoder.set_bytes(&position.to_le_bytes(), 5)?;
        encoder.set_bytes(&theta.to_le_bytes(), 6)?;
        encoder.set_bytes(&rope_flag.to_le_bytes(), 7)?;
        encoder.dispatch([heads, 1, 1], [32, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    Ok(QuantizedTile {
        packed: read_u32(&packed, heads * words),
        scales: read_half(&scales, heads),
        biases: read_half(&biases, heads),
    })
}

/// Fused Q/K/V projections from one activation vector.
///
/// # Errors
/// Returns an error when the three matrices disagree on `cols`/`group` or the
/// activation is the wrong width.
pub fn qkv_fused_gemv(
    device: &Device,
    x: &[f32],
    q: &GpuAffine,
    k: &GpuAffine,
    v: &GpuAffine,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    for tensor in [q, k, v] {
        tensor.validate()?;
        if tensor.bits != 4 {
            return Err(refused("qkv_fused_gemv is 4-bit only"));
        }
    }
    if q.cols != k.cols || q.cols != v.cols || q.group != k.group || q.group != v.group {
        return Err(refused("q/k/v matrices must share cols and group"));
    }
    if x.len() != q.cols {
        return Err(refused("x length does not match cols"));
    }
    let library = library(device)?;
    let pipeline = pipeline(device, &library, "qkv_fused_gemv")?;
    let x_buffer = upload_f32(device, x)?;
    let q_out = device.allocate(q.rows * 4)?;
    let k_out = device.allocate(k.rows * 4)?;
    let v_out = device.allocate(v.rows * 4)?;
    let cols = u32::try_from(q.cols).map_err(|_| refused("cols exceed u32"))?;
    let group = u32::try_from(q.group).map_err(|_| refused("group exceeds u32"))?;
    let q_rows = u32::try_from(q.rows).map_err(|_| refused("rows exceed u32"))?;
    let k_rows = u32::try_from(k.rows).map_err(|_| refused("rows exceed u32"))?;
    let v_rows = u32::try_from(v.rows).map_err(|_| refused("rows exceed u32"))?;
    let widest = q.rows.max(k.rows).max(v.rows);

    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&x_buffer, 0, 0)?;
        encoder.set_buffer(&q.packed, q.packed_offset, 1)?;
        encoder.set_buffer(&q.scales, q.scales_offset, 2)?;
        encoder.set_buffer(&q.biases, q.biases_offset, 3)?;
        encoder.set_buffer(&k.packed, k.packed_offset, 4)?;
        encoder.set_buffer(&k.scales, k.scales_offset, 5)?;
        encoder.set_buffer(&k.biases, k.biases_offset, 6)?;
        encoder.set_buffer(&v.packed, v.packed_offset, 7)?;
        encoder.set_buffer(&v.scales, v.scales_offset, 8)?;
        encoder.set_buffer(&v.biases, v.biases_offset, 9)?;
        encoder.set_buffer(&q_out, 0, 10)?;
        encoder.set_buffer(&k_out, 0, 11)?;
        encoder.set_buffer(&v_out, 0, 12)?;
        encoder.set_bytes(&cols.to_le_bytes(), 13)?;
        encoder.set_bytes(&group.to_le_bytes(), 14)?;
        encoder.set_bytes(&q_rows.to_le_bytes(), 15)?;
        encoder.set_bytes(&k_rows.to_le_bytes(), 16)?;
        encoder.set_bytes(&v_rows.to_le_bytes(), 17)?;
        encoder.dispatch([widest.div_ceil(4), 1, 1], [128, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    Ok((
        read_f32(&q_out, q.rows),
        read_f32(&k_out, k.rows),
        read_f32(&v_out, v.rows),
    ))
}

/// `SwiGLU` over a gate and up vector, written as `half` for the down projection.
///
/// # Errors
/// Returns an error when the vectors differ in length.
pub fn swiglu(device: &Device, gate: &[f32], up: &[f32]) -> Result<Vec<f32>> {
    if gate.len() != up.len() || gate.is_empty() {
        return Err(refused("gate and up must have equal non-zero length"));
    }
    let library = library(device)?;
    let pipeline = pipeline(device, &library, "swiglu")?;
    let gate_buffer = upload_f32(device, gate)?;
    let up_buffer = upload_f32(device, up)?;
    let out = device.allocate(gate.len() * 2)?;
    let count = u32::try_from(gate.len()).map_err(|_| refused("count exceeds u32"))?;

    let queue = device.cached_queue()?;
    let command = queue.command_buffer()?;
    {
        let encoder = command.compute()?;
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&gate_buffer, 0, 0)?;
        encoder.set_buffer(&up_buffer, 0, 1)?;
        encoder.set_buffer(&out, 0, 2)?;
        encoder.set_bytes(&count.to_le_bytes(), 3)?;
        encoder.dispatch([gate.len().div_ceil(256), 1, 1], [256, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    Ok(read_half(&out, gate.len()))
}

/// Which kernel shape a projection uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeClass {
    /// One to sixteen activation rows: weights are read once, so bandwidth rules.
    Gemv,
    /// Thirty-two or more activation rows: tiles reuse the weights.
    Gemm,
}

impl ShapeClass {
    /// Classifies by activation count. Rows between the two thresholds are
    /// prefill-sized and use the GEMM, which is never slower than a GEMV there.
    #[must_use]
    pub fn for_batch(batch: usize) -> Self {
        if batch <= 16 { Self::Gemv } else { Self::Gemm }
    }
}

/// A registered kernel candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Kernel name as compiled into the metallib.
    pub kernel: &'static str,
    /// Quantization width the kernel implements (0 for fused forms).
    pub bits: u8,
    /// Shape class the kernel serves.
    pub shape: ShapeClass,
    /// Split-K factor, 1 when the kernel is not split.
    pub splits: usize,
    /// Measured weight bandwidth in bytes per second, if it has been measured.
    pub measured_bandwidth: Option<f64>,
}

impl Candidate {
    const fn new(
        kernel: &'static str,
        bits: u8,
        shape: ShapeClass,
        splits: usize,
        measured_bandwidth: Option<f64>,
    ) -> Self {
        Self {
            kernel,
            bits,
            shape,
            splits,
            measured_bandwidth,
        }
    }
}

/// The candidates Update 0.3.0 ships, with the throughput recorded for each.
///
/// The numbers are the M3 Max 40-core run that produced
/// `tests/bench/0.3.0.json` (32K-row matrices, 50 dispatches, residency-set
/// held). They are recorded, not gated: `tests/bench_registry.rs` fails if the
/// source and the artifact disagree, so a stale number cannot hide here. A
/// different machine re-runs `cargo xtask bench matrix` and refreshes both.
#[must_use]
pub fn candidates() -> Vec<Candidate> {
    use ShapeClass::{Gemm, Gemv};
    vec![
        Candidate::new("gemv_q2", 2, Gemv, 1, Some(253.4e9)),
        Candidate::new("gemv_q4", 4, Gemv, 1, Some(342.4e9)),
        Candidate::new("gemv_q4_splitk", 4, Gemv, 4, Some(353.9e9)),
        Candidate::new("gemv_q6", 6, Gemv, 1, Some(116.5e9)),
        Candidate::new("gemv_q8", 8, Gemv, 1, Some(387.2e9)),
        Candidate::new("gemm_q4", 4, Gemm, 1, Some(6.2e9)),
        Candidate::new("gemm_q8", 8, Gemm, 1, Some(11.6e9)),
    ]
}

/// Registered default kernel for a width and shape class.
///
/// The default is the fastest *measured* candidate, except that a candidate
/// within five percent of the leader wins on fewer split dispatches, so the
/// run-to-run noise of the bandwidth bench cannot flip the choice.
///
/// Returns `None` for a width no kernel implements.
#[must_use]
pub fn default_candidate(bits: u8, shape: ShapeClass) -> Option<Candidate> {
    let ranked = ranking(bits, shape);
    let best = ranked.first()?.measured_bandwidth?;
    let close = |candidate: &Candidate| {
        candidate
            .measured_bandwidth
            .is_some_and(|bandwidth| bandwidth >= best * 0.95)
    };
    ranked
        .iter()
        .filter(|candidate| close(candidate))
        .min_by_key(|candidate| candidate.splits)
        .copied()
}

/// Candidates for a width and shape, fastest measured first.
///
/// Unmeasured candidates sort after measured ones, in registration order.
#[must_use]
pub fn ranking(bits: u8, shape: ShapeClass) -> Vec<Candidate> {
    let mut pool: Vec<Candidate> = candidates()
        .into_iter()
        .filter(|candidate| candidate.bits == bits && candidate.shape == shape)
        .collect();
    pool.sort_by(|left, right| {
        let l = left.measured_bandwidth.unwrap_or(f64::NEG_INFINITY);
        let r = right.measured_bandwidth.unwrap_or(f64::NEG_INFINITY);
        r.partial_cmp(&l).unwrap_or(std::cmp::Ordering::Equal)
    });
    pool
}

/// The kernel a Metal 4 `matmul2d` device would use instead of the simdgroup
/// GEMM.
///
/// Metal 4 tensor operations exist only on `Apple10` (M5) with macOS 26.2+.
/// This engine has no `matmul2d` kernel compiled — the toolchain here targets
/// `Apple9`, which rejects the tensor intrinsics — so the gate reports that the
/// fallback is in use rather than pretending a tensor path exists.
#[must_use]
pub fn matmul2d_available(family: oxide_metal::GpuFamily) -> bool {
    family.has_tensor_ops()
}

/// Selection report for one projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Selection {
    /// Width.
    pub bits: u8,
    /// Shape class.
    pub shape: ShapeClass,
    /// Kernel that will run.
    pub kernel: &'static str,
    /// True when the simdgroup fallback is in use because the device has no
    /// Metal 4 tensor operations.
    pub fallback: bool,
}

/// Resolves the kernel for a projection on a specific device.
#[must_use]
pub fn select(bits: u8, shape: ShapeClass, family: oxide_metal::GpuFamily) -> Option<Selection> {
    let candidate = default_candidate(bits, shape)?;
    Some(Selection {
        bits,
        shape,
        kernel: candidate.kernel,
        fallback: shape == ShapeClass::Gemm && !matmul2d_available(family),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_width_has_a_single_default() {
        for bits in [2u8, 4, 6, 8] {
            let vector = default_candidate(bits, ShapeClass::Gemv).expect("gemv");
            assert_eq!(vector.bits, bits);
            let tiled = default_candidate(bits, ShapeClass::Gemm);
            if bits == 4 {
                assert_eq!(tiled.expect("gemm").kernel, "gemm_q4");
            } else if bits == 8 {
                assert_eq!(tiled.expect("gemm").kernel, "gemm_q8");
            } else {
                assert!(tiled.is_none(), "{bits}-bit has no tiled GEMM");
            }
        }
        assert!(default_candidate(3, ShapeClass::Gemv).is_none());
    }

    #[test]
    fn batch_classification_splits_at_sixteen() {
        assert_eq!(ShapeClass::for_batch(1), ShapeClass::Gemv);
        assert_eq!(ShapeClass::for_batch(16), ShapeClass::Gemv);
        assert_eq!(ShapeClass::for_batch(17), ShapeClass::Gemm);
        assert_eq!(ShapeClass::for_batch(512), ShapeClass::Gemm);
    }

    #[test]
    fn ranking_prefers_the_fastest_measured_candidate() {
        let ranked = ranking(4, ShapeClass::Gemv);
        assert_eq!(ranked.len(), 2);
        // The two q4 shapes trade places run to run, so only the ordering rule is asserted.
        let names: Vec<&str> = ranked.iter().map(|candidate| candidate.kernel).collect();
        assert!(names.contains(&"gemv_q4") && names.contains(&"gemv_q4_splitk"));
        assert!(
            ranked[0].measured_bandwidth > ranked[1].measured_bandwidth,
            "ranking must be by measured bandwidth"
        );
        assert!(
            ranked
                .iter()
                .all(|candidate| candidate.measured_bandwidth.is_some())
        );
    }

    #[test]
    fn tensor_ops_are_gated_on_the_gpu_family() {
        assert!(!matmul2d_available(oxide_metal::GpuFamily::Apple9));
        assert!(!matmul2d_available(oxide_metal::GpuFamily::Apple8));
        assert!(matmul2d_available(oxide_metal::GpuFamily::Apple10));

        let selection = select(4, ShapeClass::Gemm, oxide_metal::GpuFamily::Apple9).expect("gemm");
        assert_eq!(selection.kernel, "gemm_q4");
        assert!(
            selection.fallback,
            "Apple9 must report the simdgroup fallback"
        );

        let tensor = select(4, ShapeClass::Gemm, oxide_metal::GpuFamily::Apple10).expect("gemm");
        assert!(!tensor.fallback, "Apple10 must not fall back");
    }

    #[test]
    fn ggml_gemv_matches_the_cpu_reference() {
        let Ok(device) = Device::system_default() else {
            return;
        };
        for kind in [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q4_0,
            GgmlType::Q8_0,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Iq4Nl,
            GgmlType::Iq4Xs,
        ] {
            let rows = 2;
            let cols = if matches!(kind, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
                8
            } else {
                kind.block_elements()
            };
            let mut bytes = vec![0u8; kind.tensor_bytes(rows, cols).unwrap()];
            if matches!(kind, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
                for index in 0..rows * cols {
                    let value = (index as f32) * 0.25 - 1.0;
                    match kind {
                        GgmlType::F32 => {
                            bytes[index * 4..(index + 1) * 4].copy_from_slice(&value.to_le_bytes());
                        }
                        GgmlType::F16 => {
                            let bits = half::to_f16(value);
                            bytes[index * 2..(index + 1) * 2].copy_from_slice(&bits.to_le_bytes());
                        }
                        GgmlType::BF16 => {
                            let bits = (value.to_bits() >> 16) as u16;
                            bytes[index * 2..(index + 1) * 2].copy_from_slice(&bits.to_le_bytes());
                        }
                        _ => {}
                    }
                }
            } else {
                for (index, byte) in bytes.iter_mut().enumerate() {
                    *byte = ((index * 37 + 11) % 251) as u8;
                }
                let block = kind.block_bytes();
                for row in 0..rows {
                    let at = row * (cols / kind.block_elements()) * block;
                    match kind {
                        GgmlType::Q4K | GgmlType::Q5K => {
                            bytes[at..at + 2].copy_from_slice(&0x3800u16.to_le_bytes());
                            bytes[at + 2..at + 4].copy_from_slice(&0x3000u16.to_le_bytes());
                        }
                        GgmlType::Q6K => {
                            bytes[at + 208..at + 210].copy_from_slice(&0x3800u16.to_le_bytes());
                        }
                        _ => {
                            bytes[at..at + 2].copy_from_slice(&0x3800u16.to_le_bytes());
                        }
                    }
                }
            }
            let values = kind.dequantize(&bytes, rows, cols).unwrap();
            let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.125) - 0.5).collect();
            let want: Vec<f32> = (0..rows)
                .map(|row| {
                    values[row * cols..(row + 1) * cols]
                        .iter()
                        .zip(&x)
                        .map(|(w, x)| w * x)
                        .sum()
                })
                .collect();
            let gpu = GpuAffine::gguf(&device, kind, rows, cols, &bytes).unwrap();
            let (got, _) = gemv_default(&device, &gpu, &x).unwrap();
            for (got, want) in got.iter().zip(&want) {
                assert!((got - want).abs() < 1e-4, "{kind}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn default_is_within_noise_of_the_fastest_registered_candidate() {
        for bits in [2u8, 4, 6, 8] {
            let ranked = ranking(bits, ShapeClass::Gemv);
            let chosen = default_candidate(bits, ShapeClass::Gemv).expect("default");
            let fastest = ranked[0].measured_bandwidth.expect("measured");
            let bandwidth = chosen.measured_bandwidth.expect("measured");
            assert!(
                bandwidth >= fastest * 0.95,
                "{bits}-bit default must be within five percent of the fastest measured candidate"
            );
            assert!(
                chosen.splits <= ranked[0].splits,
                "{bits}-bit default splits more"
            );
        }
        // Plain q4 leads or ties within noise, and it needs no split scratch.
        assert_eq!(
            default_candidate(4, ShapeClass::Gemv)
                .expect("default")
                .kernel,
            "gemv_q4"
        );
    }
}
