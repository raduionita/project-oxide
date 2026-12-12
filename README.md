# Oxide

**A native Rust + Metal inference engine for Apple Silicon that runs models bigger than your RAM.**

Oxide targets M3 / M4 / M5 Macs, a 32 GB memory floor, and the awkward truth that the
interesting models no longer fit. It is written from scratch: no Python, no MLX runtime, no
llama.cpp, no C++ engine underneath. The Metal shaders, the KV cache, the expert tiering, and
the scheduler are all ours. Oxide and its `-oxide` model artifacts are published by qvonyx,
and the local model store mirrors that as `~/.oxide/models/qvonyx/<model>-oxide/`.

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
does not, but only a small slice of it is active per token. Oxide treats memory as a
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

**Mixed precision is the default** for over-budget models: hot experts at 4-bit, cold at
2-bit. That is the difference between 15 and 60 tok/s on a 64 GB Mac, and between "does not
run" and "runs at 4-7 tok/s" on 32 GB. The cold width is not a constant: it is the measured
winner of the quality ladder, and a model floor can veto 2-bit and keep that model at 4-bit.

## Features

- **One format, one container.** Hugging Face checkpoints in, Oxide slabs out. GGUF, MXFP4,
  NVFP4, AQLM, QTIP and Core ML are never runtime formats here, so there is no second reader,
  no second metadata model and no second quant family to keep correct.
- **Zero-copy weights.** `config.json` + `tokenizer.json` + safetensors, mmap'd one buffer per
  shard; tensors are offset views, never copies. A 15 GiB, 1,532-tensor shard set maps in 10.8 ms.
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
- **Local API.** OpenAI, Anthropic, and Ollama dialects with SSE streaming. Adapters (1.5.0)
  and decision models (1.6.0) attach to the same server.

## Build

Prerequisites: macOS 26+, Apple Silicon, Xcode command line tools (the Metal compiler), and
Rust stable from `rust-toolchain.toml`.

```bash
# Debug build of the workspace
cargo build

# Release build, the one to measure
cargo build --release

# Compile metal/ into target/metal/default.metallib explicitly
cargo xtask metal

# fmt + clippy + tests + kernel digest check
cargo xtask ci

# Unit and integration tests only
cargo test --workspace

# Regenerate kernels.lock after touching a shader
cargo xtask digest
```

The CLI binary lands at `target/release/oxide`. Either call it in place or put it on `PATH`:

```bash
cargo install --path crates/oxide-cli
```

The package is named `oxide-cli`; the installed binary is `oxide`.

Before the binary exists, the same commands run through cargo:

```bash
# Device and memory report without installing
cargo run -p oxide-cli -- info

# Build a checkpoint plan
cargo run -p oxide-cli -- model plan ~/.oxide/models/qvonyx/Qwen4-35B-A3B-oxide --ram 32G --ctx 32K
```

The `cargo run -p oxide-cli --` form is the pre-install equivalent of every command in the
next section.

## Quickstart

The examples assume `oxide` is built and on `PATH`. Every command below reports what it did
and refuses with a typed reason rather than guessing.

```bash
# 0. What does this machine look like?
#    Device, unified memory, available memory, storage roots, Metal family.
oxide info

# 1. Inspect a checkpoint without loading weights
#    Architecture, layers, experts, shards, dtypes and the quantization plan.
oxide model inspect ~/.cache/huggingface/hub/models--nace-ai--Qwen3.8-27B-MLX-4bit/snapshots/<rev>

# 2. Will it fit, and what will it cost?
#    Verdict is RESIDENT, PARTIAL n% or STREAM-ONLY, with hit rate and TTFT.
oxide model plan ~/.oxide/models/qvonyx/Qwen4-35B-A3B-oxide --ram 32G --ctx 32K

#    A hard cap is a refusal, not a warning when the resident state cannot fit.
oxide model plan ~/.oxide/models/qvonyx/Qwen4-35B-A3B-oxide --max-memory 24G --max-metal 20G

# 3. What is already on disk?
#    Fit badges against the live budget.
oxide model list --ram 32G

# 4. Run it
oxide run ~/.oxide/models/qvonyx/Qwen4-35B-A3B-oxide --prompt "Hello" --max-tokens 256

#    Stop sequences, a fixed seed, and speculative depth
oxide run ~/.oxide/models/qvonyx/Qwen4-35B-A3B-oxide \
  --prompt "Write a parser" --max-tokens 512 --stop "</answer>" --seed 7 --spec 3

# 5. Serve it
#    OpenAI /v1/chat/completions, Anthropic /v1/messages, Ollama /api/chat.
oxide serve ~/.oxide/models/qvonyx/Qwen4-35B-A3B-oxide \
  --bind 127.0.0.1:8080 --capacity 4 --max-context 32768

#    A packed directory holding model.slab and config.json is self-contained.
oxide serve ~/.oxide/models/qvonyx/Qwen3-0.6B-oxide --allow-reference-fallback --max-memory 8G
```

### Generation stats and run logs

Every generation reports its own timing after the output. The block is meta output, not part of the generated text:

```text
stats        PP TPS 119.5 (17 tok / 142.3 ms) · TG TPS 31.2 (16 tok / 512.8 ms)
             TTFT 148.1 ms · total 660.9 ms · stop eos
log          /Users/Radu/.oxide/logs/session-cli-8123-000001.jsonl
```

`PP TPS` is prompt tokens per second during prefill. `TG TPS` is visible output tokens per second after the first token; EOS is never counted. A zero-length span reports `0.0`, not `NaN`.

`oxide run` and `oxide model generate` write one line per invocation to `~/.oxide/logs/session-<session>.jsonl`. Pass `--session` to name the file, `--log-dir` to move the directory, or `--no-log` to turn it off:

```bash
oxide model generate --slab ~/.oxide/models/qvonyx/Qwen3-0.6B-oxide/model.slab \
  --config ~/.omlx/models/Qwen/Qwen3-0.6B-MLX-4bit \
  --session planning --max-tokens 128 '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n'
```

`oxide serve` uses the `x-oxide-session` header. The same header appends later turns to the same file; a request without it gets a generated session id in `oxide.session_id`:

```bash
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -H 'x-oxide-session: planning' \
  -d '{"model":"qwen3","messages":[{"role":"user","content":"Hi"}],"stream":true}'
```

OpenAI, Anthropic and Ollama responses carry the same `oxide` object next to their native usage. The log stores the SHA-256 of the prompt token ids, token counts, timings and rates. It does not store prompt or output text.

### Benchmarks

```bash
# Copy bandwidth: the machine's ceiling
oxide bench copy --bytes 1G --iterations 10

# Allocate a large shared buffer and report the headroom the kernel grants
oxide bench mem --bytes 20G

# End-to-end shader path: load metallib, build a pipeline, dispatch, verify
oxide bench fill --bytes 64M

# Dense 4-bit GEMV at M = 1: the decode hot path's ceiling
oxide bench gemv --rows 32768 --cols 16384 --group 64 --iterations 20 --passes 5

# Every registered kernel candidate, written to JSON
oxide bench matrix --out tests/bench/<version>.json

# Pipeline archive round-trip: compile, populate, reload, prove the hit
oxide bench cache --kernel gemv_q4
```

`bench gemv` on an M3 Max 40-core measures 387-391 GB/s, which is 97-98% of the 400 GB/s
peak. That is why format work here is about bytes per weight, not about finding a faster
kernel.

### Logits and floors

```bash
# Provenance, shape and key range of a dump
oxide logit info tests/golden/<dump>

# Compare a candidate against the reference arm, optionally enforcing a floor file
oxide logit compare tests/golden/<candidate> --reference tests/golden/<reference> \
  --floor tests/floors/<model>.json

# Round-trip the dump format on synthetic logits, no weights required
oxide logit selftest
```

### Planned verbs

These are designed and scheduled but not in the binary yet:

| Command | Lands in | Purpose |
|---|---|---|
| `oxide model pack` | 1.0.0 | Pack and quantize a checkpoint into an Oxide slab |
| `oxide model pull` | 1.0.0 | Fetch a supported checkpoint into `~/.oxide/models` |
| `oxide model import` | 1.7.0+ | Convert a foreign checkpoint (compressed-tensors, MXFP4) at pack time |
| `oxide adapter inspect\|add\|list\|remove` | 1.5.0 | Manage LoRA adapters next to a base model |

The pack and import invocations are written out in [Packing a checkpoint](#packing-a-checkpoint).

## Model support

| Model | Shape | Status |
|---|---|---|
| Qwen4-35B-A3B | 40L: 10 attention + 30 GDN, 256 experts x 8 active, PLE ~10.7 GiB, hyper-connections | shipped, 1.0.0 |
| Qwen3.8-27B | hybrid GDN + attention, 24Q/4KV, head_dim 256, dense 64L | target, 1.1.0 |
| Qwen3.8-Flash-Next | ~125B total / ~6B active, 512 experts, PLE, sparse attention, 4-stream hyper-connections | target, 1.2.0 |

No default model. Every entry in `oxide model list` carries a fit verdict against the live
memory budget.

`Qwen/Qwen3-0.6B-MLX-4bit` is not on that list on purpose. It is the 0.8.0 conformance
fixture: the first real, published checkpoint the engine packs, loads and runs, used to prove
the frozen container against an artifact this repository did not produce. Fixture-class means
no registered code path, no model-list entry and no throughput claim.

## Model format

One ingest format: `config.json` + `*.safetensors` + `tokenizer.json`. One runtime format: the
Oxide slab directory.

```
~/.oxide/models/<org>/<name>-oxide/
├── manifest.json             # format_version, fingerprint, quant plan, per-slot bits,
│                             # residency classes, capability sections, digests
├── dense.safetensors         # resident weights, offset views
├── experts/layer_NN.slab     # contiguous 16 KiB-aligned experts, one record each
└── ple.slab                  # PLE tables, stream-only
```

Each tensor record is `(dtype, bits, group_size, packing, byte_offset, byte_length, checksum)`.
Each expert is one contiguous, page-aligned, checksummed record, so a cold read is exactly one
`pread` per expert.

The payload is affine group quantization at 2, 4, 6 and 8 bits. Four bits is the hot default.
The 0.8.0 ladder vetoed 2-bit cold on the real checkpoint (mean KL 0.0252, top-1 loss 1.0), so
cold stays 4-bit until a model floor says otherwise; the mixed 2/4 case remains available
through the per-slot descriptor. The 2, 4 and 8-bit packings are word-compatible with MLX;
6-bit is Oxide-specific because MLX does not define it.

The container freezes at `0.8.0`, before `1.0.0` packs anything that must never be repacked.
After that the format is versioned and additive: an unknown `format_version`, unknown section
or unknown packing refuses with a field-level report, and an Apple10 capability section can be
added later without repacking the canonical tiers.

Layout is part of the payload, not a load-time detail. Apple9 reads row-major weights for the
`simdgroup_float8x8` path. Apple10 can carry a pre-tiled section (innermost stride 1, B
transposed) written by the pack step for Metal 4 tensor ops. M3 is the canonical target and
the floor; the Apple10 section is an optional overlay, never a redesign.

### Packing a checkpoint

Packing is the only place a checkpoint changes shape. It runs once, on the host, and never
touches an inference path.

```bash
# Preview the plan, the byte total per tier and the manifest it would write
oxide model pack <checkpoint> --dry-run

# Pack an MLX or unquantized HF checkpoint; the default lands in ~/.oxide/models/<org>/<name>-oxide
oxide model pack <checkpoint> --bits 4 --cold-bits 2

# An explicit directory works too; a path ending in .slab names the file itself
oxide model pack <checkpoint> --out ~/.oxide/models/<org>/<name>-oxide

# Convert a foreign container at pack time, not at load
oxide model import <gguf|compressed-tensors> --out ~/.oxide/models/<org>/<name>-oxide
```

What `pack` does, in order:

0. Bundles `config.json` and the tokenizer files next to the slab, so the output directory can
   be served directly and a later update does not need the original checkpoint.
1. Reads `group_size` and `bits` from `config.json`. It is never a constant, because MLX itself
   defaults to 64 while published checkpoints ship 128.
2. Treats a tensor as quantized only if its `.scales` and `.biases` siblings exist. The config
   is a hint; the triples are the authority, which is what makes mixed-precision checkpoints
   work without a parser per publisher.
3. Copies 2, 4 and 8-bit payloads verbatim, since those word layouts are already MLX's. It
   never dequantizes and requantizes, which would cost a full pass over tens of GiB and add
   rounding for nothing.
4. Repacks 6-bit, the one tier where the word layout differs.
5. Leaves 16-bit tensors at their checkpoint dtype, per tensor rather than per model.
6. Writes the tied `embed_tokens` and `lm_head` as one record when `tie_word_embeddings` is set.
7. Writes the manifest, reads every record back and verifies its checksum before the pack is
   accepted.

These verbs are scheduled, not shipped: `pack` lands in 1.0.0, `import` in 1.7.0+. Until then
the engine reads safetensors shards in place, which is enough to run a checkpoint but not
enough to stream one efficiently, because streaming needs one contiguous page-aligned record
per expert.

## Storage

```
~/.oxide/
├── config.toml
├── models/<org>/<name>-oxide/      # packed slabs
├── cache/experts/<hash>/     # calibration + routing statistics
├── cache/kv/                 # spilled KV pages
└── cache/pipelines/          # Metal binary archives
~/.cache/huggingface/hub/     # source checkpoints (never modified)
```

## Performance envelope (M3 Max, 40-core, 400 GB/s)

| Workload | Target |
|---|---|
| 27B 4-bit, plain decode | 15-17 tok/s |
| 27B 4-bit + MTP depth 3 | 35-45 tok/s |
| Qwen4-35B-A3B 4-bit, resident | 101-107 tok/s |
| Flash-Next, 64 GB, 2-bit experts | 45-60 tok/s |
| Flash-Next, 32 GB, 32K context | 4-7 tok/s |

Prefill is the wall on 32 GB, not decode: a 128-token chunk touches hundreds of distinct
experts. The plan budgets for it explicitly.

## Apple Silicon instruction sets and accelerators

Two things are worth saying before the table.

Metal's GPU instruction set is **not public**. You write Metal Shading Language and the driver
lowers it to machine code; there is no hand-written GPU assembly to choose from. So "the
instructions available on the GPU" means the MSL and API features the compiler can map onto
the hardware, and that is what the second table lists.

The x86 names that people usually ask about, MMX, SSE, AVX, AVX2 and AVX-512, **do not exist
on Apple Silicon at all**. ARM's SIMD is NEON, and Apple's recent chips add an undocumented
matrix coprocessor and a neural engine on top. Those are listed too, because "the ANE is
sitting right there" is the question every inference engine gets.

Column meanings:

- **Use**: on the hot or cold path today.
- **Planned**: designed for, not built.
- **No**: available on the hardware, deliberately unused (the reason is in the description).
- **Absent**: does not exist on Apple Silicon.
- **n/a**: the row does not apply.

### CPU: ARM64 and its extensions

| Feature | M3-M5 | In Oxide | What it is, and why it matters here |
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
| SVE / SVE2 | **absent** | n/a | ARM's scalable vectors. Apple does not implement them; do not write for them. |
| SME / SME2 | M4+ only | **No** | Scalable matrix extension. Undocumented by Apple and unreachable from a stable toolchain, so it is treated as absent. |
| AMX (Apple matrix coprocessor) | yes, private | **No** | The CPU's matrix unit, presumably what Accelerate's BLAS drives. Opcodes are reverse-engineered, not published, so not something a shipping engine can rely on. |
| MMX, SSE, SSE2, AVX, AVX2, AVX-512 | **absent** | n/a | x86-only. Listed because they are the names people ask for; none exist here. |
| `LDNP` / `STNP`, `PRFM`, `DC ZVA` | yes | **Use** | Non-temporal load/store, prefetch and cache-zero hints: relevant where the SSD reader and KV spill touch memory they do not want cached. |
| Unified memory (UMA) | yes | **Use** | Not an instruction, but the reason the architecture works: one physical address space, so weights are never copied between CPU and GPU. |

### GPU: Metal compute

| Feature | M3-M5 | In Oxide | What it is, and why it matters here |
|---|---|---|---|
| Compute pipelines + `MTLComputeCommandEncoder` | yes | **Use** | The engine runs on this and nothing else. Every kernel is a `MTLComputePipelineState` dispatched from an encoder. |
| Threadgroup memory | ≤ 32 KiB | **Use** | On-chip scratch shared by a threadgroup. The GEMM double-buffers two 32×32 float tiles per operand in exactly 16 KiB, the static cap here (the validation layer double-counts it). |
| `threadgroup_barrier`, `simdgroup_barrier` | yes | **Use** | The only ordering primitives inside a kernel. The GEMM spends one per K tile. |
| SIMD-group ops (`simd_sum`, `simd_shuffle`, `simd_broadcast`, `simd_prefix_*`) | yes | **Use** | Exchange across 32 lanes without a barrier. Every GEMV and fusion ends in a `simd_sum`. |
| `simdgroup_matrix` (`float8x8`, `half8x8`, MMA) | yes | **Planned** | 8×8 register tiles per SIMD group, the documented matrix path on M3/M4 and the registered prefill candidate. The current GEMM is threadgroup-tiled and scalar, so this is a next step, not a claim. |
| Metal 4 tensor ops (`MTLTensor`, `matmul2d`) | M5 + macOS 26.2 | **Planned** (gated) | Dedicated matmul hardware, one unit per GPU core. `Capabilities` refuses it on this M3 Max: no tensor kernel compiles for Apple9, so the registry reports the simdgroup fallback. It takes f16, bf16 and f32, never a block-scaled type. |
| `MTLBuffer`, shared storage | yes | **Use** | One buffer per safetensors shard; tensors are offset views. No upload step, because storage is shared. |
| No-copy buffers (`newBufferWithBytesNoCopy`) | yes | **Use** | Hands Metal a page-aligned mmap of a shard without copying it. Alignment is enforced by the loader. |
| `MTLHeap` | yes | **Use** | Sub-allocate many tensors from one allocation; what the arena and the KV pool sit on. |
| `MTLResidencySet` | yes | **Use** | Declares which buffers must stay resident. Every benchmark holds its weights in one, so a measurement is not a page-fault test. |
| Indirect command buffers | yes | **Use** | Encode a list of dispatches once, replay with one `executeCommandsInBuffer`. Added in 0.3.0; requires pipelines built with `supportIndirectCommandBuffers`. |
| Argument buffers (`MTLArgumentEncoder`) | yes | **Planned** | Pack many bindings into one buffer to cut per-dispatch CPU cost in the decode loop. |
| Pipeline binary archives | yes | **Use** | Serialised compiled pipelines. Cold 1.2 ms to warm 0.2 ms on `gemv_q4`, with a miss proven fatal by `FailOnBinaryArchiveMiss`. |
| Function constants | yes | **Planned** | Compile-time specialisation so variants share one shader. Documented as the convention in `AGENTS.md`; no shader uses one yet. |
| Metal dynamic libraries | yes | **No** | Shared GPU code across libraries. The engine ships one static metallib; the runtime cost buys nothing at this size. |
| `MTLBlitCommandEncoder` | yes | **Use** | Copies and fills between kernels: staging constants, zeroing accumulators. |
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
| MPS, MPSGraph, `MPSMatrixMultiplication` | yes | **No** | Apple's tuned kernels. Out of scope by design: the premise is that the shaders are ours, and MPS cannot express expert streaming or the KV codecs. |

### Neural Engine and other accelerators

| Feature | M3-M5 | In Oxide | What it is, and why it matters here |
|---|---|---|---|
| Apple Neural Engine (ANE) | ~18 TOPS (M3), ~38 (M4), 42 (M5) | **No** (v1) | A dedicated int8/fp16 NPU. Reachable only via Core ML, MPSGraph or private services, and it takes fixed graphs, the opposite of a streaming decoder with a paged KV cache. |
| Core ML | yes | **No** | Apple's model runtime; can target the ANE, GPU or CPU. A second runtime and a second model format, against the whole premise of this project. A non-default Core ML export for decision models is a possible later arm, never the engine. |
| MPSGraph | yes | **No** | Graph API over MPS that can also reach the ANE. Same answer. |
| Private ANE services (`_ANEClient`, H11ANE) | yes, private | **No** | Reverse-engineered entry points. Unstable, likely App Store-rejected, and it would be the one component we could not debug. |
| GPU neural accelerators | M5 | **Planned** (gated) | M5 puts a small matrix unit in every GPU core, exposed as Metal 4 tensor ops. This is the accelerator Oxide will use: through Metal, on a path we control, and as an additive slab section rather than a second format. |
| Media engine (H.264 / HEVC / ProRes) | yes | **No** | Video encode and decode blocks. No relation to token generation. |

The short version: Oxide is built on three things, NEON for host-side correctness, Metal
compute for everything hot, and NVMe for what does not fit. The ANE and AMX are deliberately
out, and both are named in `docs/implementation/ARCHITECTURE.md`'s out-of-scope list so the
exclusion stays a decision rather than an oversight.

## Status

`0.0.0` through `0.8.3` are complete. The 0.7.0 soak ran 86,400 seconds with zero leaked
leases, zero stale leases and zero ledger drift. `0.8.0` froze slab v1 on a real checkpoint:
704 of 704 tensors round-trip byte-identically, 192 conformance rows match `mlx-lm` at top-1
0.9896 and mean KL 0.000984, and a slab-loaded generation ends on EOS. `0.8.1` is a CLI patch:
`oxide model pack` defaults to the Oxide model store and the installed binary is named `oxide`.
`0.8.2` reports PP TPS, TG TPS, TTFT and total time with every generation, and writes one
JSONL line per session under `~/.oxide/logs`. `0.8.3` closes the pre-1.0 audit: the fingerprint
covers every Qwen4 switch, multimodal checkpoints exclude the vision tower, slabs are read with
`pread` instead of copied, serve loads weights once, the chat template comes from the
checkpoint, `run` and `model generate` share the serving engine, and `--max-memory` turns a bad
fit into a typed refusal.
`1.0.0` ships the first model, Qwen4-35B-A3B, on its own GPU-resident path: the published
4-bit checkpoint runs at 103 tok/s decode on an M3 Max (107 on a quiet one), 557 dispatches per
token in one submission split across two command buffers, with mean KL 5.5e-11 and 24/24 greedy
agreement against the CPU reference. The 4-bit shards are mapped resident; expert streaming is designed but not part of
this release.

Next are Qwen3.8-27B, Flash-Next, cross-model optimization, the agent terminal, LoRA
adapters and decision models.

The roadmap, gates, and risk register live in [`docs/implementation/`](docs/implementation/README.md). The layered explanation
of how the pieces fit lives in [`HOW-IT-WORKS.md`](HOW-IT-WORKS.md). Engineering conventions
live in [`AGENTS.md`](AGENTS.md).

## Requirements

- macOS 26+, Apple Silicon (M3/M4/M5)
- Xcode command line tools (Metal compiler)
- Rust stable (see `rust-toolchain.toml`)

## License

MIT (engine). Derived algorithms carry their upstream notices where applicable.
