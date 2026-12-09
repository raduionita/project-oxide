# Oxide

**A native Rust + Metal inference engine for Apple Silicon that runs models bigger than your RAM.**

Oxide targets M3 / M4 / M5 Macs, a 32 GB memory floor, and the awkward truth that the
interesting models no longer fit. It is written from scratch: no Python, no MLX runtime, no
llama.cpp, no C++ engine underneath. The Metal shaders, the KV cache, the expert tiering, and
the scheduler are all ours.

```
        ┌──────────────────────────────────────────────────────────┐
        │  CLI · TUI · Tauri desktop · OpenAI/Anthropic/Ollama API │
        └───────────────────────────┬──────────────────────────────┘
                                    │
                     ┌──────────────▼──────────────┐
                     │        oxide-engine         │
                     │ graph · KV · scheduler ·    │
                     │ spec decode · reasoning ·   │
                     │ governor · metrics          │
                     └───────┬─────────────┬───────┘
                             │             │
                ┌────────────▼───┐   ┌─────▼─────────────┐
                │  oxide-models  │   │    oxide-quant    │
                └────────┬───────┘   └─────┬─────────────┘
                         │                 │
                ┌────────▼─────────────────▼────────┐
                │            oxide-ops              │
                │   op traits · CPU reference ·     │
                │   Metal implementations           │
                └────────┬──────────────────────────┘
                         │
        ┌────────────────▼─────────────────┐    ┌──────────────────┐
        │          oxide-kernels           │    │     oxide-io     │
        │  .metal → .metallib · manifests  │    │ safetensors ·    │
        └────────────────┬─────────────────┘    │ slabs · SSD pool │
                         │                      └────────┬─────────┘
                ┌────────▼───────────────────────────────▼────────┐
                │                   oxide-metal                   │
                │  device · queue · buffer · heap · residency set │
                └─────────────────────────────────────────────────┘
```

## Why another engine

Most local engines assume the model fits. On a 32 GB Mac, a 125B mixture-of-experts model
does not — but only a small slice of it is active per token. Oxide treats memory as a
hierarchy from the start:

| Tier | Contents | Mechanism |
|---|---|---|
| Unified memory | dense weights, attention, KV, hot experts | `MTLBuffer` in `MTLResidencySet` |
| Expert cache | warm routed experts | ARC with a protected decode segment |
| NVMe | cold experts, PLE tables, spilled KV | `pread(F_NOCACHE)`, whole 16 KiB pages, 32 readers |
| Disk (repacked) | contiguous expert slabs | one read per expert instead of nine scattered ranges |

Experts are **immutable**: eviction drops the slot, it never writes back. Only KV spills.
A slot is only evictable when its lease is free and it is outside the pinned window, so
"swap the ones not in use" is a structural guarantee, not a policy hope.

**Mixed precision is the default** for over-budget models — hot experts at 4-bit, cold at
2-bit. That is the difference between 15 and 60 tok/s on a 64 GB Mac, and between "does not
run" and "runs at 4–7 tok/s" on 32 GB.

## Features

- **MLX checkpoints, zero-copy.** `config.json` + `tokenizer.json` + safetensors, mmap'd one
  buffer per shard; tensors are offset views, never copies.
- **Hybrid architectures.** Full attention, GQA, QK-Norm, RoPE/YaRN, SwiGLU, gated DeltaNet
  (GDN), hyper-connections, and looped layer blocks with correct per-pass KV indexing.
- **Speculative suite, one verifier.** NGram, draft model, MTP, DFlash/DSpark block drafters,
  emitted as a tree and verified in one pass. Exact rejection sampling by default; lossy
  acceptance policies are opt-in and gated.
- **KV compression.** Affine 4/8-bit, INT8 with bf16 queries, and rotation + vector
  quantization codecs, fused into the KV write path.
- **Reasoning mode.** Token budget, separated `reasoning` and `content` streams, configurable
  post-thinking KV retention, encrypted reasoning round-trip for stateless clients.
- **Honest UX.** Before you load anything, Oxide tells you whether it fits: `RESIDENT`,
  `PARTIAL 46%`, or `STREAM-ONLY`, with predicted hit rate, tok/s range, and TTFT. Live
  memory ledger in CLI, TUI, and GUI. A 32K↔128K context slider that re-plans the budget
  instead of OOMing.
- **Local API.** OpenAI, Anthropic, and Ollama dialects with SSE streaming.

## Quickstart

```bash
# Build
cargo build --release

# What does this machine look like?
cargo run -p oxide-cli -- info

# Inspect a checkpoint without loading weights
cargo run -p oxide-cli -- model inspect ~/.cache/huggingface/hub/models--nace-ai--Qwen3.8-27B-MLX-4bit/snapshots/<rev>

# Will it fit? What will it cost?
cargo run -p oxide-cli -- model plan ~/.oxide/models/qwen38-27b-oxide --ram 32G --ctx 32K

# Run it
cargo run -p oxide-cli -- run ~/.oxide/models/qwen38-27b-oxide --prompt "Hello"

# Serve it (OpenAI /v1/chat/completions, Anthropic /v1/messages, Ollama /api/chat)
cargo run -p oxide-cli -- serve ~/.oxide/models/qwen38-27b-oxide --bind 127.0.0.1:8080
```

## Model support

| Model | Shape | Status |
|---|---|---|
| Qwen3.8-27B | hybrid GDN + attention, 24Q/4KV, head_dim 256 | target (Phase 1) |
| Qwen4-35B-A3B | 256 experts, 8 active, hyper-connections, loop adapter | target (Phase 4a) |
| Qwen3.8-Flash-Next | ~125B total / ~6B active, 512 experts, PLE, sparse attention | target (Phase 4b) |

No default model. Every entry in `oxide model list` carries a fit verdict against the live
memory budget.

## Storage

```
~/.oxide/
├── config.toml
├── models/<name>-oxide/      # repacked slabs
├── cache/experts/<hash>/     # calibration + routing statistics
├── cache/kv/                 # spilled KV pages
└── cache/pipelines/          # Metal binary archives
~/.cache/huggingface/hub/     # source checkpoints (never modified)
```

## Performance envelope (M3 Max, 40-core, 400 GB/s)

| Workload | Target |
|---|---|
| 27B 4-bit, plain decode | 15–17 tok/s |
| 27B 4-bit + MTP depth 3 | 35–45 tok/s |
| Qwen4-35B-A3B 4-bit, resident | 90–130 tok/s |
| Flash-Next, 64 GB, 2-bit experts | 45–60 tok/s |
| Flash-Next, 32 GB, 32K context | 4–7 tok/s |

Prefill is the wall on 32 GB, not decode: a 128-token chunk touches hundreds of distinct
experts. The plan budgets for it explicitly.

## Apple Silicon instruction sets and accelerators

Two things are worth saying before the table.

Metal's GPU instruction set is **not public**. You write Metal Shading Language and the driver
lowers it to machine code; there is no hand-written GPU assembly to choose from. So "the
instructions available on the GPU" means the MSL and API features the compiler can map onto
the hardware, and that is what the second table lists.

The x86 names that people usually ask about — MMX, SSE, AVX, AVX2, AVX-512 — **do not exist
on Apple Silicon at all**. ARM's SIMD is NEON, and Apple's recent chips add an undocumented
matrix coprocessor and a neural engine on top. Those are listed too, because "the ANE is
sitting right there" is the question every inference engine gets.

Column meanings:

- **Use** — on the hot or cold path today.
- **Planned** — designed for, not built.
- **No** — available on the hardware, deliberately unused (the reason is in the description).
- **Absent** — does not exist on Apple Silicon.

### CPU: ARM64 and its extensions

| Feature | M3–M5 | In Oxide | What it is, and why it matters here |
|---|---|---|---|
| AArch64 base ISA | yes | **Use** | The scalar substrate: tokenizer, scheduler, memory ledger, and every reference kernel. |
| NEON / AdvSIMD | yes | **Use** | 128-bit SIMD, 32 vector registers. The CPU reference kernels are plain Rust lowered to this, and they are the baseline for every GPU kernel. |
| FP16 arithmetic | yes | **Use** | Half converts and compares; the reference side of every `half` buffer assertion. |
| FMA | yes | **Use** | Fused multiply-add in the reference paths. Fusing changes rounding, which is why bitwise-equality claims are scoped per kernel rather than globally. |
| SDOT / UDOT (dot product) | yes | **Use** | Four int8 (or int16) products per instruction; the CPU counterpart of the int8 KV decode path. |
| I8MM (SMMLA / UMMLA) | yes | **Planned** | Int8 matrix-multiply accumulate. Unused: prefill is GPU work here, and no phase gate asks for a CPU matmul. |
| BF16 (BFMMLA) | yes | **Planned** | Bf16 dot product, matching the "INT8 KV, bf16 queries" codec. Same reasoning as I8MM. |
| LSE atomics (LDADD / CAS) | yes | **Use** (indirect) | What `std::sync::atomic` compiles to. Scheduler queues, buffer leases, the memory ledger. |
| CRC32 / AES / SHA | yes | **No** | Checksums and crypto. Nothing in the data path needs either. |
| SVE / SVE2 | **absent** | — | ARM's scalable vectors. Apple does not implement them; do not write for them. |
| SME / SME2 | M4+ only | **No** | Scalable matrix extension. Undocumented by Apple and unreachable from a stable toolchain, so it is treated as absent. |
| AMX (Apple matrix coprocessor) | yes, private | **No** | The CPU's matrix unit, presumably what Accelerate's BLAS drives. Opcodes are reverse-engineered, not published — not something a shipping engine can rely on. |
| MMX, SSE, SSE2, AVX, AVX2, AVX-512 | **absent** | — | x86-only. Listed because they are the names people ask for; none exist here. |
| `LDNP` / `STNP`, `PRFM`, `DC ZVA` | yes | **Use** | Non-temporal load/store, prefetch and cache-zero hints — relevant where the SSD reader and KV spill touch memory they do not want cached. |
| Unified memory (UMA) | yes | **Use** | Not an instruction, but the reason the architecture works: one physical address space, so weights are never copied between CPU and GPU. |

### GPU: Metal compute

| Feature | M3–M5 | In Oxide | What it is, and why it matters here |
|---|---|---|---|
| Compute pipelines + `MTLComputeCommandEncoder` | yes | **Use** | The engine runs on this and nothing else. Every kernel is a `MTLComputePipelineState` dispatched from an encoder. |
| Threadgroup memory | ≤ 32 KiB | **Use** | On-chip scratch shared by a threadgroup. The GEMM double-buffers two 32×32 float tiles per operand in exactly 16 KiB, the static cap here (the validation layer double-counts it). |
| `threadgroup_barrier`, `simdgroup_barrier` | yes | **Use** | The only ordering primitives inside a kernel. The GEMM spends one per K tile. |
| SIMD-group ops (`simd_sum`, `simd_shuffle`, `simd_broadcast`, `simd_prefix_*`) | yes | **Use** | Exchange across 32 lanes without a barrier. Every GEMV and fusion ends in a `simd_sum`. |
| `simdgroup_matrix` (`float8x8`, `half8x8`, MMA) | yes | **Planned** | 8×8 register tiles per SIMD group, the documented matrix path on M3/M4. The current GEMM is threadgroup-tiled and scalar, so this is a next step, not a claim. |
| Metal 4 tensor ops (`MTLTensor`, `matmul2d`) | M5 + macOS 26.2 | **Planned** (gated) | Dedicated matmul hardware, one unit per GPU core. `Capabilities` refuses it on this M3 Max: no tensor kernel compiles for Apple9, so the registry reports the simdgroup fallback. |
| `MTLBuffer`, shared storage | yes | **Use** | One buffer per safetensors shard; tensors are offset views. No upload step, because storage is shared. |
| No-copy buffers (`newBufferWithBytesNoCopy`) | yes | **Use** | Hands Metal a page-aligned mmap of a shard without copying it. Alignment is enforced by the loader. |
| `MTLHeap` | yes | **Use** | Sub-allocate many tensors from one allocation; what the arena and the KV pool sit on. |
| `MTLResidencySet` | yes | **Use** | Declares which buffers must stay resident. Every benchmark holds its weights in one, so a measurement is not a page-fault test. |
| Indirect command buffers | yes | **Use** | Encode a list of dispatches once, replay with one `executeCommandsInBuffer`. Added in 0.3.0; requires pipelines built with `supportIndirectCommandBuffers`. |
| Argument buffers (`MTLArgumentEncoder`) | yes | **Planned** | Pack many bindings into one buffer to cut per-dispatch CPU cost in the decode loop. |
| Pipeline binary archives | yes | **Use** | Serialised compiled pipelines. Cold 1.2 ms → warm 0.2 ms on `gemv_q4`, with a miss proven fatal by `FailOnBinaryArchiveMiss`. |
| Function constants | yes | **Planned** | Compile-time specialisation so variants share one shader. Documented as the convention in `AGENTS.md`; no shader uses one yet. |
| Metal dynamic libraries | yes | **No** | Shared GPU code across libraries. The engine ships one static metallib; the runtime cost buys nothing at this size. |
| `MTLBlitCommandEncoder` | yes | **Use** | Copies and fills between kernels — staging constants, zeroing accumulators. |
| Device and threadgroup atomics | yes | **Use** | `atomic_fetch_or` is how `rope_kv_quant_write` packs sub-word 4-bit codes without races. Split-K instead writes separate partials and reduces in a second dispatch, which stays deterministic. |
| `MTLIOCommandQueue` / `MTLIOFileHandle` | yes | **Planned** | Direct-to-GPU file reads. The natural way to prefetch expert slabs without a CPU bounce; the reader currently uses `pread` under `F_NOCACHE`. |
| `MTLSharedEvent`, completion handlers | yes | **Use** | CPU/GPU and queue/queue ordering; how the engine actor waits without spinning. |
| `MTLCounterSampleBuffer` | yes | **Planned** | Hardware timestamps per dispatch. The bench currently brackets whole command buffers with `GPUStartTime`. |
| `supportsFamily` capability queries | yes | **Use** | Everything is gated on hardware: `GpuFamily::{Apple8, Apple9, Apple10}`, `has_tensor_ops()`, the `matmul2d` gate. |
| `MTLTexture` (2D/3D, arrays, memoryless, compressed) | yes | **No** | Textures are for sampled data. Weights and activations are linear and indexed, where a buffer is simpler and faster. |
| Sparse heaps / sparse textures | yes | **No** | Driver-managed residency at 64 KiB tile granularity. Expert eviction is ours and 16 KiB page-granular; delegating it would hide the accounting and break the ledger. |
| Imageblocks, tile memory, raster order groups | yes | **No** | Render-side scratch. There is no raster path here. |
| Render pipelines, mesh shaders, tessellation | yes | **No** | Graphics only. |
| Hardware ray tracing | M3+ | **No** | First shipped on M3. Irrelevant to token generation. |
| MetalFX | yes | **No** | Temporal upscaling for images. |
| MPS, MPSGraph, `MPSMatrixMultiplication` | yes | **No** | Apple's tuned kernels. Out of scope by design — the premise is that the shaders are ours — and MPS cannot express expert streaming or the KV codecs. |

### Neural Engine and other accelerators

| Feature | M3–M5 | In Oxide | What it is, and why it matters here |
|---|---|---|---|
| Apple Neural Engine (ANE) | 16-core, ~18 TOPS (M3), ~38 TOPS (M4) | **No** (v1) | A dedicated int8/fp16 NPU. Reachable only via Core ML, MPSGraph or private services, and it takes fixed graphs — the opposite of a streaming decoder with a paged KV cache. |
| Core ML | yes | **No** | Apple's model runtime; can target the ANE, GPU or CPU. A second runtime and a second model format, against the whole premise of this project. |
| MPSGraph | yes | **No** | Graph API over MPS that can also reach the ANE. Same answer. |
| Private ANE services (`_ANEClient`, H11ANE) | yes, private | **No** | Reverse-engineered entry points. Unstable, likely App Store-rejected, and it would be the one component we could not debug. |
| GPU neural accelerators | M5 | **Planned** (gated) | M5 puts a small matrix unit in every GPU core, exposed as Metal 4 tensor ops. This is the accelerator Oxide will use: through Metal, on a path we control. |
| Media engine (H.264 / HEVC / ProRes) | yes | **No** | Video encode and decode blocks. No relation to token generation. |

The short version: Oxide is built on three things — NEON for host-side correctness, Metal
compute for everything hot, and NVMe for what does not fit. The ANE and AMX are deliberately
out, and both are named in `PLAN.md`'s out-of-scope list so the exclusion stays a decision
rather than an oversight.

## Status

Phase 0 — foundation. The roadmap, gates, and risk register live in [`PLAN.md`](PLAN.md).
Engineering conventions live in [`AGENTS.md`](AGENTS.md).

## Requirements

- macOS 26+, Apple Silicon (M3/M4/M5)
- Xcode command line tools (Metal compiler)
- Rust stable (see `rust-toolchain.toml`)

## License

MIT (engine). Derived algorithms carry their upstream notices where applicable.
