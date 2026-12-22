//! Device discovery and capability reporting.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily};

use crate::error::{MetalError, Result};
use crate::library::Library;
use crate::pipeline::ComputePipeline;
use crate::queue::CommandQueue;

/// GPU generation, as far as Oxide cares.
///
/// M3 is `Apple9`, M4 is `Apple10`-adjacent, M5 is `Apple10` with Metal 4
/// tensor operations. Families below `Apple9` are reported but unsupported.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum GpuFamily {
    /// `MTLGPUFamilyApple10` — M5 class, Metal 4 tensor operations.
    Apple10,
    /// `MTLGPUFamilyApple9` — M3/M4 class.
    Apple9,
    /// `MTLGPUFamilyApple8` — M2. Present but out of scope.
    Apple8,
    /// `MTLGPUFamilyApple7` — M1. Present but out of scope.
    Apple7,
    /// Unknown or older.
    Unknown,
}

impl GpuFamily {
    /// Detect the highest Apple GPU family the device claims.
    #[must_use]
    pub fn detect(device: &ProtocolObject<dyn MTLDevice>) -> Self {
        for (family, value) in [
            (Self::Apple10, MTLGPUFamily::Apple10),
            (Self::Apple9, MTLGPUFamily::Apple9),
            (Self::Apple8, MTLGPUFamily::Apple8),
            (Self::Apple7, MTLGPUFamily::Apple7),
        ] {
            if device.supportsFamily(value) {
                return family;
            }
        }
        Self::Unknown
    }

    /// Short label used in reports.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Apple10 => "Apple10",
            Self::Apple9 => "Apple9",
            Self::Apple8 => "Apple8",
            Self::Apple7 => "Apple7",
            Self::Unknown => "unknown",
        }
    }

    /// Whether this family is supported by the engine (M3 and newer).
    #[must_use]
    pub fn is_supported(self) -> bool {
        matches!(self, Self::Apple10 | Self::Apple9)
    }

    /// Metal 4 tensor operations (`matmul2d`, cooperative tensors).
    ///
    /// The API exists on `Apple10` hardware; it still has to be enabled per
    /// kernel, and is never assumed on M3/M4.
    #[must_use]
    pub fn has_tensor_ops(self) -> bool {
        self == Self::Apple10
    }
}

impl std::fmt::Display for GpuFamily {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Everything the engine needs to know about the GPU at startup.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    /// Marketing name, e.g. `"Apple M3 Max"`.
    pub name: String,
    /// True on Apple Silicon; a discrete GPU would be false.
    pub unified_memory: bool,
    /// Apple's advisory working-set budget for this GPU.
    pub recommended_working_set: u64,
    /// Largest single `MTLBuffer` the device will allocate.
    pub max_buffer_length: u64,
    /// Detected GPU family.
    pub family: GpuFamily,
}

impl DeviceInfo {
    /// Human-readable summary, one line.
    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "{} · {} · unified={} · working set {:.1} GiB · max buffer {:.1} GiB",
            self.name,
            self.family,
            self.unified_memory,
            self.recommended_working_set as f64 / (1u64 << 30) as f64,
            self.max_buffer_length as f64 / (1u64 << 30) as f64,
        )
    }
}

/// A Metal device, owned by the engine.
pub struct Device {
    raw: Retained<ProtocolObject<dyn MTLDevice>>,
    info: DeviceInfo,
    library: OnceLock<Arc<Library>>,
    pipelines: Mutex<HashMap<String, ComputePipeline>>,
    compile_slots: Mutex<usize>,
    compile_ready: Condvar,
    queue: OnceLock<CommandQueue>,
    pipeline_compile_ns: AtomicU64,
}

impl Device {
    /// Open the system default GPU.
    pub fn system_default() -> Result<Self> {
        let raw = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;
        let info = DeviceInfo {
            name: raw.name().to_string(),
            unified_memory: raw.hasUnifiedMemory(),
            recommended_working_set: raw.recommendedMaxWorkingSetSize(),
            max_buffer_length: raw.maxBufferLength() as u64,
            family: GpuFamily::detect(&raw),
        };
        Ok(Self {
            raw,
            info,
            library: OnceLock::new(),
            pipelines: Mutex::new(HashMap::new()),
            compile_slots: Mutex::new(0),
            compile_ready: Condvar::new(),
            queue: OnceLock::new(),
            pipeline_compile_ns: AtomicU64::new(0),
        })
    }

    /// Capability report captured at open time.
    #[must_use]
    /// Bytes currently allocated by Metal resources on this device.
    pub fn allocated_memory(&self) -> u64 {
        self.raw.currentAllocatedSize() as u64
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// The embedded metallib, loaded once per device.
    ///
    /// # Errors
    /// Returns [`MetalError::Library`] when the image is not a valid metallib.
    pub fn cached_library(&self, metallib: &[u8]) -> Result<Arc<Library>> {
        if let Some(library) = self.library.get() {
            return Ok(Arc::clone(library));
        }
        let library = Arc::new(self.library(metallib)?);
        // A racing thread may have won; either image is equivalent.
        let _ = self.library.set(Arc::clone(&library));
        Ok(library)
    }

    /// The engine's command queue, created once per device.
    ///
    /// # Errors
    /// Returns [`MetalError::CommandQueue`] when the driver refuses.
    pub fn cached_queue(&self) -> Result<&CommandQueue> {
        if let Some(queue) = self.queue.get() {
            return Ok(queue);
        }
        let queue = self.command_queue()?;
        let _ = self.queue.set(queue);
        self.queue.get().ok_or(MetalError::CommandQueue)
    }

    /// A pipeline for `name`, built once per device.
    ///
    /// At most four compiles run at once so startup warms kernels without
    /// serializing the driver's pipeline builder or thrashing it.
    ///
    /// # Errors
    /// Returns a typed error when the function is missing or fails to compile.
    pub fn cached_pipeline(&self, library: &Library, name: &str) -> Result<ComputePipeline> {
        if let Some(pipeline) = self
            .pipelines
            .lock()
            .map_err(|_| MetalError::Pipeline("pipeline cache poisoned".to_string()))?
            .get(name)
        {
            return Ok(pipeline.clone());
        }
        let mut active = self
            .compile_slots
            .lock()
            .map_err(|_| MetalError::Pipeline("pipeline slots poisoned".to_string()))?;
        while *active >= Self::PIPELINE_COMPILES {
            active = self
                .compile_ready
                .wait(active)
                .map_err(|_| MetalError::Pipeline("pipeline slots poisoned".to_string()))?;
        }
        *active += 1;
        drop(active);
        let result = (|| -> Result<ComputePipeline> {
            if let Some(pipeline) = self
                .pipelines
                .lock()
                .map_err(|_| MetalError::Pipeline("pipeline cache poisoned".to_string()))?
                .get(name)
            {
                return Ok(pipeline.clone());
            }
            let function = library.function(name)?;
            let started = std::time::Instant::now();
            let pipeline = self.compute_pipeline(&function)?;
            let nanos = started.elapsed().as_nanos() as u64;
            self.pipeline_compile_ns.fetch_add(nanos, Ordering::Relaxed);
            Ok(pipeline)
        })();
        {
            let mut active = self
                .compile_slots
                .lock()
                .map_err(|_| MetalError::Pipeline("pipeline slots poisoned".to_string()))?;
            *active -= 1;
            self.compile_ready.notify_one();
        }
        let pipeline = result?;
        self.pipelines
            .lock()
            .map_err(|_| MetalError::Pipeline("pipeline cache poisoned".to_string()))?
            .entry(name.to_string())
            .or_insert_with(|| pipeline.clone());
        Ok(pipeline)
    }

    /// Maximum concurrent pipeline compiles.
    pub const PIPELINE_COMPILES: usize = 4;

    /// Precompiles `names` in parallel up to the compile bound.
    ///
    /// # Errors
    /// Returns the first pipeline error seen after all workers finish.
    pub fn precache_pipelines(&self, library: &Library, names: &[String]) -> Result<()> {
        let workers = names.len().min(Self::PIPELINE_COMPILES);
        if workers == 0 {
            return Ok(());
        }
        let errors = Mutex::new(Vec::<String>::new());
        std::thread::scope(|scope| {
            for worker in 0..workers {
                let errors = &errors;
                scope.spawn(move || {
                    for name in names.iter().skip(worker).step_by(workers) {
                        if let Err(error) = self.cached_pipeline(library, name) {
                            if let Ok(mut errors) = errors.lock() {
                                errors.push(format!("{name}: {error}"));
                            }
                        }
                    }
                });
            }
        });
        let errors = errors
            .into_inner()
            .map_err(|_| MetalError::Pipeline("pipeline errors poisoned".to_string()))?;
        if let Some(error) = errors.into_iter().next() {
            return Err(MetalError::Pipeline(error));
        }
        Ok(())
    }

    /// Total time spent compiling pipelines on this device, in seconds.
    #[must_use]
    pub fn pipeline_compile_seconds(&self) -> f64 {
        self.pipeline_compile_ns.load(Ordering::Relaxed) as f64 / 1e9
    }

    /// The underlying Objective-C object. Used by sibling modules only.
    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.raw
    }
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

// SAFETY: `MTLDevice` and its returned objects are documented as thread-safe.
unsafe impl Send for Device {}
// SAFETY: as above; the device handle has no mutable Rust state.
unsafe impl Sync for Device {}
