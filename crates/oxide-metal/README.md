# oxide-metal

## Purpose

`oxide-metal` is Oxide's thin wrapper around Objective-C and Metal APIs. It provides device discovery and memory reporting, shared storage buffers, heaps, indirect command buffers, command queues and encoders, embedded library loading, compute pipelines and binary archives, residency sets, shared events, and a copy-bandwidth probe.

## Responsibilities

- Classify Apple Silicon GPU families and reject unsupported devices early.
- Allocate shared-mode Metal buffers and heaps on unified memory.
- Encode compute and blit work with checked argument setup and explicit command status.
- Load the embedded metallib from `oxide-kernels` through DispatchData and resolve functions and compute pipelines by name.
- Prewarm pipelines and use `MTLBinaryArchive` with miss detection for proven cache hits.
- Wrap indirect command buffers, residency sets, shared events, and command queues.
- Report available, physical, resident, and page-size memory information.
- Run a single-command-buffer copy bandwidth measurement.

## Architecture

This is the only crate that talks to Objective-C and Metal directly. Workspace lints deny unsafe code, and this crate explicitly allows it for FFI bindings. Other crates use only this safe wrapper surface, keeping Objective-C and Metal object lifetimes in one place.

A `Device` owns Metal resource factories. `Buffer` allocations use shared storage because Apple Silicon exposes unified memory. `CommandQueue` creates command buffers, which create compute or blit encoders. `Library` wraps the embedded metallib, `ComputePipeline` wraps a compiled function, and `PipelineArchive` manages binary cache loading and proof of archive hits. `IndirectCommandBuffer` stores pre-recorded dispatches, `ComputeEncoder::use_resources` declares an encoder's touched buffers for per-encoder residency, `Device::precache_pipelines` compiles kernels in parallel up to four at once, and `ResidencySet` and `SharedEvent` support resource residency and synchronization.

## Directory Structure

```text
crates/oxide-metal/
  src/
    lib.rs        public exports and crate policy
    device.rs     Device, DeviceInfo, GpuFamily
    buffer.rs     Buffer allocation and access
    heap.rs       Heap allocation support
    icb.rs        IndirectCommandBuffer
    queue.rs      CommandQueue, CommandBuffer, ComputeEncoder, BlitEncoder, CommandStatus
    library.rs    embedded metallib loading and Function lookup
    pipeline.rs   ComputePipeline, prewarm, binary archive loading
    archive.rs    MTLBinaryArchive wrapper
    residency.rs  MTLResidencySet wrapper
    event.rs      SharedEvent
    memory.rs     MemoryInfo and system memory queries
    bench.rs      copy bandwidth probe
    error.rs      MetalError
  examples/       present but empty in this checkout
```

## Important Files

- `src/device.rs`: system default device, device info, and GPU family checks.
- `src/queue.rs`: one queue per engine, command submission, compute/blit encoding, bind run limit `MAX_BIND_RUN = 64`, and status waiting.
- `src/icb.rs`: indirect command buffer wrapper. Metal ICBs do not retain bound buffers and do not support `setBytes`; callers must keep resources alive and use buffer arguments.
- `src/library.rs`: loads `oxide_kernels::METALLIB` and looks up named functions.
- `src/pipeline.rs`: compute pipeline creation, prewarm, archive population, and `FailOnBinaryArchiveMiss` proof.
- `src/archive.rs`: binary archive wrapper.
- `src/residency.rs`: Metal residency set wrapper.
- `src/memory.rs`: `os_proc_available_memory` with sysctl and VM fallbacks, page size, physical and resident memory.
- `src/bench.rs`: single command-buffer copy bandwidth probe used by CLI `bench copy`.

## Core Concepts

- Unified memory: buffers use shared storage so CPU and GPU can access them without explicit copies; synchronization still follows Metal command ordering and completion.
- Family gating: Apple10 (M5) and Apple9 (M3/M4) are the expected targets. Apple8 (M1) is treated as unsupported by device classification.
- One queue per engine: the engine keeps a single command queue and submits command buffers in order; callers should not create competing queues per forward step.
- Pipeline archive: compiled pipeline caches can be loaded on startup. The wrapper distinguishes an archive miss from a successful hit so benchmarks and diagnostics can prove caching behavior.
- Memory queries are advisory: available memory includes OS pressure and fallbacks, while exact process headroom comes from the most specific API available.

## Execution Flow

A typical GPU step is:

1. `Device::system_default()` obtains a device and `DeviceInfo`.
2. A `Buffer` is allocated in shared storage and populated by the host or a prior GPU step.
3. `Library` is loaded from the embedded metallib, and a named `Function` becomes a `ComputePipeline` (optionally through `PipelineArchive`).
4. `CommandQueue::command_buffer()` creates a command buffer; `compute()` or `blit()` returns an encoder.
5. The encoder binds the pipeline, buffers, and arguments within bind-run limits, then dispatches or copies.
6. `commit()` submits the buffer, and `wait_until_completed()` or shared events establish ordering.
7. Errors from Objective-C calls or invalid arguments surface as `MetalError`.

Indirect command buffers are recorded ahead of time and replayed in one commit where supported, avoiding per-dispatch CPU encoding overhead. Bound resources must stay alive because ICBs do not retain them.

## Public Interfaces

Main exports include:

- Device and memory: `Device`, `DeviceInfo`, `GpuFamily`, `MemoryInfo`, available/physical/resident/page-size queries.
- Resources: `Buffer`, `Heap`, `IndirectCommandBuffer`, `ResidencySet`, `SharedEvent`.
- Submission: `CommandQueue`, `CommandBuffer`, `ComputeEncoder`, `BlitEncoder`, `CommandStatus`.
- Compilation: `Library`, `Function`, `ComputePipeline`, `PipelineArchive`.
- Probe: `CopyBench`, `copy_bandwidth`.
- Error: `MetalError`.

## Internal Dependencies

- `objc2`, `objc2-foundation`, `objc2-metal` with `dispatch2` feature for Objective-C and Metal bindings.
- `dispatch2` and `block2` for dispatch data and blocks.
- `thiserror` for errors.
- `libc` for system memory sysctls.
- Runtime data source for embedded shaders is `oxide-kernels` via its `METALLIB` static, consumed by the engine/ops crates.

## Consumers

- `oxide-ops` wraps GEMV, GEMM, fused, and gather kernels with these primitives.
- `oxide-engine` and `oxide-engine::qwen4_gpu` encode Qwen4, QSA, tree, and speculative kernels with these primitives.
- `oxide` uses device and memory reporting plus copy-bandwidth benchmarks.
- Tests and examples in `oxide-ops`, `oxide-engine`, and `oxide`/`xtask` diagnostics use device setup and buffer helpers.

## Invariants and Constraints

- This crate is the only place Objective-C or Metal FFI lives. No other crate should reopen direct Metal bindings.
- `unsafe` is explicitly allowed for FFI; safe wrapper methods must uphold Objective-C object lifetime and argument validity.
- Buffers are shared-storage unified memory; GPU and CPU access must be ordered by command completion or events.
- ICBs do not retain bound buffers and cannot encode `setBytes`; callers must keep resources alive and use buffer arguments.
- Bind runs are capped at `MAX_BIND_RUN = 64`.
- A binary archive miss must fail when callers request proof of a hit instead of silently recompiling.
- Unsupported GPU families are rejected rather than run with undefined kernel assumptions.

## Extension Points

- Add wrapper methods for additional Metal object types while keeping raw pointers private.
- Extend `MemoryInfo` queries if newer macOS exposes more precise headroom data.
- Add archive metadata or pipeline prewarm policies without exposing Objective-C types.
- Add benchmark probes beside `CopyBench` and wire them into CLI bench commands.

## Testing

- Unit tests live inside wrapper modules for device classification, memory parsing, command status, and archive behavior where runnable on a device.
- GPU-dependent tests skip or return early when no Metal device is available.
- `oxide-ops` integration tests exercise ICB replay and kernel dispatch through this wrapper.
- `oxide bench copy`, `bench mem`, and `bench cache` provide end-to-end diagnostics; `xtask tui-bench` does not require a device.

## Implementation Notes

`memory.rs` prefers `os_proc_available_memory` and falls back to sysctl and VM statistics. The copy probe measures one command buffer per sample after warmup. Objective-C errors are translated into `MetalError`. Keep raw FFI confined to private implementation blocks so higher layers remain unsafe-free.

## Related Documentation

- [Root README](../../README.md)
- [oxide-kernels](../oxide-kernels/README.md)
- [oxide-ops](../oxide-ops/README.md)
- [oxide-engine](../oxide-engine/README.md)
- [metal/README.md](../../metal/README.md)
