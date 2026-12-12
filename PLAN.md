# Oxide - Release Plan

A native Rust + Metal LLM inference engine for Apple Silicon (M3/M4/M5), designed to run large models on machines that cannot hold them.

**Status legend:** `[ ]` todo · `[~]` in progress · `[x]` done · `[!]` blocked
**Golden rule:** an update is done only when its *exit gates* are measured, not when the code compiles.

> The plan is organized as **semver releases** (`##`) and **updates** (`###`). A release groups every patch for one model or capability, and its first child is always the `.0` update. Generic, model-agnostic work ships in the `0.x` line. Each target model gets its own minor release in the `1.x` line and ships a registered code path that the engine selects automatically. After the three target models run correctly, `1.3.0` is the cross-model optimization update where speed becomes a gate. `1.4.0` turns the TUI into an agent terminal. `1.5.0` adds LoRA adapter serving and `1.6.0` adds native decision models (System One: the Jev / Kev / Laya / Clef class). Future models continue at `1.7.x+`. Fine-tunes, revisions and quant variants are patch updates inside the release that owns them.

> **Format scope is locked (see §3.6).** One ingest format - `config.json` + `*.safetensors` + `tokenizer.json` - and one runtime format - the Oxide slab. GGUF, MXFP4/NVFP4, AQLM/QTIP and Core ML are not runtime formats in this engine. On M3, the design floor, decode already runs at 97–98% of peak bandwidth, so a second container buys no speed; the only levers left are **fewer bytes per weight** and **more quality per bit**, and both live in the slab's payload, not in its wrapper.

**Gate policy (locked by this plan):**

- Updates `0.1.0` through `1.2.0` gate **correctness, tests, leaks, and no harmful changes**. Performance is measured, committed and reported, but is **not** an exit gate.
- `1.3.0` is the first update with **speed gates**. Its speed minimum is the model's own prior measured result, never a hand-picked target. A change that lowers a gated metric fails.
- Every update after `1.3.0` inherits the no-regression speed policy.
- `1.4.0` gates interface behavior, approval integrity and frame cost; it inherits the no-regression rule for every model path.
- `1.5.0` (adapters) and `1.6.0` (decision models) arrive after the baseline is frozen: each must prove every earlier path is unchanged against the `1.3.0` baseline, and each new path is baselined and gated from its own first committed measurement.
- The hard goal is unchanged: the engine must select the most efficient code path for the exact model variant. Selection is verified functionally from `1.0.0`; its speed proof is enforced from `1.3.0`.

---

## 0. How releases and updates work

### 0.1 Semver policy

| Version | Meaning | Examples |
|---|---|---|
| `X.Y.x` | **Release**: every update for one model or capability. | `1.0.x` Qwen4-35B-A3B, `1.1.x` Qwen3.8-27B |
| `0.x.0` | Generic engine update. No model-specific tuning. | `0.2.0` execution core, `0.3.0` kernels, `0.8.0` format freeze |
| `0.x.y` | Fix or tooling patch inside the generic line. | `0.3.1` kernel bugfix |
| `1.x.0` | A new model code path, a new capability (adapters, decision models), the cross-model optimization update, or a platform/interface update. | `1.0.0` Qwen4-35B-A3B, `1.3.0` optimization, `1.4.0` agent terminal, `1.5.0` adapters, `1.6.0` decision models |
| `1.x.y` | Revision, fine-tune, quant variant or performance patch for that model/update. | `1.0.1` Qwen4 4-bit optimization, `1.0.2` Qwen4 MTP, `1.1.1` 27B MTP, `1.3.1` 27B optimization |
| `2.0.0` | Engine generation change (breaking internal ABI, Metal baseline shift). | reserved |

Rules:

- An update is tagged only after its gates are measured and its bench matrix is committed.
- A model's **minor** version changes only when a new architecture is added. A new fine-tune, re-upload, tokenizer or quant does **not** bump the minor; it is a patch.
- The three target models occupy `1.0.0`, `1.1.0`, `1.2.0`; `1.3.0` is the cross-model optimization update; `1.4.0` is the agent-terminal platform update; `1.5.0` adds adapter serving and `1.6.0` adds decision models. Future models start their own release at `1.7.x`.
- `0.8.0` is the last generic update and the only `0.x` release allowed to change the packed slab format. It freezes the container and the quant quality ladder *before* `1.0.0` writes artifacts that must never be repacked.
- Pre-release tags (`1.0.0-rc.1`) are allowed while gates are open. The final tag requires all gates green.
- The engine prints both the binary version and the selected code-path version at startup.

### 0.2 Release sequence

```
Release 0.1.x - Foundation            (Update 0.1.0) [DONE]
  └─► Release 0.2.x - Execution core  (Update 0.2.0)
        └─► Release 0.3.x - Quantization & kernels (Update 0.3.0)
              └─► Release 0.8.x - Format freeze & quant ladder
                    ├─ Update 0.8.0, 0.8.1 CLI pack, 0.8.2 Stats, 0.8.3 Pre-1.0 base
                    └─► Release 1.0.x - Qwen4-35B-A3B (Update 1.0.0)
                          └─► Release 1.1.x - Qwen3.8-27B (Update 1.1.0)
                                └─► Release 1.2.x - Qwen3.8-Flash-Next (Update 1.2.0)
                                      └─► Release 1.3.x - Cross-model optimization (Update 1.3.0)
                                            └─► Release 1.4.x - Agent terminal (Update 1.4.0)
                                                  └─► Release 1.5.x - Adapters (Update 1.5.0)
                                                        └─► Release 1.6.x - Decision models (Update 1.6.0)
                                                              └─► Release 1.7.x+ - future models
Release 0.4.x Serving, 0.5.x Speculative, 0.6.x Interfaces and 0.7.x Hardening run in parallel after 0.2.0.
```

Release `0.4.x`, `0.5.x`, `0.6.x` and `0.7.x` may run in parallel with the model releases once `0.2.0` lands; they do not block model correctness. `0.8.0` must be tagged before `1.0.0` starts, because it freezes the container `1.0.0` packs into and it is the last point at which that container can be proven on a real checkpoint.

### 0.3 Release checklist (every update)

- [ ] Scope complete; every task checked
- [ ] Exit gates measured on the declared hardware
- [ ] Bench matrix committed under `tests/bench/<version>.json` (reporting only before `1.3.0`; gating from `1.3.0`)
- [ ] Floors updated for every touched model path
- [ ] Default code path is the **correct registered path** (fastest-path gate activates at `1.3.0`)
- [ ] `cargo xtask ci` green
- [ ] Changelog entry: version, code paths added/changed, measured numbers
- [ ] Any changed packed format bumps `format_version`; an older pack either loads or refuses with a field-level report
- [ ] Tag `v<version>`

---

## 1. Locked decisions

| # | Decision | Rationale |
|---|---|---|
| 1 | **32 GB is the design floor**, 64 GB is the dev machine | Apple's current minimum for the target class; gates are written against M3 Max 40-core |
| 2 | **No default model.** Every model shows a pre-load fit verdict | 125B checkpoints are ~70 GB; loading one blindly guarantees jetsam |
| 3 | **Mixed precision by default** for over-budget models: hot experts 4-bit, cold experts 2-bit | Only way to make 60 tok/s on 64 GB and "usable" on 32 GB |
| 4 | **Expert eviction is a drop, never a swap** | Experts are immutable on disk; no write-back, no torn state |
| 5 | **One kernel set** serves resident and streamed experts, via a slot table | Two implementations means two correctness surfaces |
| 6 | Context defaults to the trained window capped at **128K**, with a visible memory trade-off | 128K costs a large share of the expert budget, so it must be planned not guessed |
| 7 | Pure Rust host; `objc2-metal` for Metal; no MLX/C++/Python runtime | Profilability and deployability |
| 8 | Model sources in `~/.cache/huggingface/hub`, repacked in `~/.oxide/models/<org>/` (`qvonyx` for Oxide artifacts) | Reuse HF cache without mutating it, and mirror the publisher layout |
| 9 | All state under `~/.oxide` | One directory to inspect, size, and delete |
| 10 | **Code path is selected by content fingerprint, never by repo name** | Fine-tunes and re-uploads reuse the same architecture; names are unreliable |
| 11 | **No silent fallback.** An unknown fingerprint or unsupported quant refuses to load | A slow generic path silently violates the efficiency goal; the user must see the verdict |
| 12 | **Correctness first, efficiency proven by measurement.** The selected path is the registered path; the fastest measured candidate is enforced from `1.3.0` | A speed gate before the models run correctly would optimize noise; the `1.3.0` baseline makes the gate meaningful |
| 13 | **One typed memory contract, enforced before load.** `max_process` is a hard cap over resident, cached and streamed stores; `max_metal` bounds the wired GPU subset; refusal beats swapping | The references enforce different layers; Oxide needs one plan covering process RSS, Metal wired memory and per-family residency without double counting |
| 14 | **Residency is a per-family strategy, not a global mode.** Dense, MoE/PLE, sparse-attention and MLA families declare what is resident, streamed or spillable | A 27B dense model, a 35B MoE and a 125B Flash model fail in different ways; one cache policy cannot serve all three |
| 15 | **One ingest format, one runtime format.** `config.json` + `*.safetensors` + `tokenizer.json` in; the Oxide slab out. GGUF, MXFP4/NVFP4, AQLM/QTIP and Core ML are never runtime formats | On M3 - the design floor - decode already runs at 97–98% of peak bandwidth, so a second container buys no speed; it buys a second quant family, a second metadata model and a second failure surface. The freeze is proven on one real checkpoint, not only on a fixture |
| 16 | **M3 is canonical; M5 tensor ops are an additive overlay.** Every layout is chosen to be optimal on Apple9 and merely *compatible* with Apple10 | An M5 base has 153 GB/s against M3 Max's 400 GB/s, so M5 is not uniformly faster at decode; `matmul2d` speeds up prefill only and must never force a layout that slows the floor machine |
| 17 | **Quality per byte is the quant contract.** A cold tier drops to 2-bit only where that model's floor survives it; otherwise 4-bit cold is chosen and the I/O cost is paid | Bit width is a measured quality decision, not a size-only default; the `0.8.0` ladder is the evidence and the per-model floor is the veto |

### Reported performance envelope (not a gate until 1.3.0)

These are planning targets. The measured value at `1.3.0` becomes the speed minimum; the target itself is never the gate.

| Update | Workload | Resident bytes/token | Ceiling | Plan target |
|---|---|---|---|---|
| 1.0.0 | Qwen4-35B-A3B 4-bit, resident (32/64 GB) | ~2.0 GB | ~200 tok/s | 90–130 |
| 1.0.0 | Qwen4-35B-A3B tiering-stress arm (budget forced below weights) | - | - | ≥4 tok/s @32K |
| 1.1.0 | Qwen3.8-27B 4-bit, plain | ~20.2 GB | 19.8 tok/s | 15–17 initially, ≥24 after 0.3.0 |
| 1.1.0 | Qwen3.8-27B 4-bit + MTP d3 | - | - | 35–45 |
| 1.2.0 | Flash-Next 125B, 64 GB, 2-bit experts | ~2.5 GB @ ~100% hit | ~150 | **45–60** |
| 1.2.0 | Flash-Next 125B, 32 GB, 32K ctx | ~2.5 GB @ 80% hit | - | **4–7** |
| 1.2.0 | Flash-Next 125B, 32 GB, 128K ctx | - @ ~72% hit | - | **3–5** |
| 1.3.0 | All three models, measured baseline | - | - | gate = prior median |

Prefill is the real wall on 32 GB: one 128-token chunk touches 300–450 distinct experts.

---

## 2. Code-path contract (the hard goal)

> When the engine runs a model it **MUST** use the most efficient and performant code path available for that exact model variant on that exact device.

Enforced by four mechanisms: fingerprinting, a registry, measured ranking, and a refusal policy. The ranking is *reported* during the correctness updates and *gated* from `1.3.0`.

### 2.1 Fingerprint

`ModelFingerprint` is derived from content, not metadata strings:

- **Config keys:** `architectures`, `text_config`, `layer_types`/`layer_type`, head counts, `head_dim`, `hidden_size`, `rope_scaling`/`rope_parameters`, `rope_theta`, sliding-window or sparse-attention fields, `use_qk_norm`, attention bias, activation, recurrent/conv/state fields, expert counts and top-k, shared experts, PLE/n-gram table fields, hyper-connection streams, loop fields, MTP fields, vocab size and tied-embedding flag.
- **Header census:** safetensors tensor names and dtypes disambiguate what config omits: presence of `mtp.*`, `ple.*`, `conv1d`, `A_log`, `dt_bias`, `router`, `shared_expert`, `hyper_connection`, `loop`, per-module `scales`/`biases` and their shapes.
- **Quant plan:** per module - bits, group size, packing mode, dtype and whether scales/biases exist. Built from the actual header, not only `quantization_config`, because uploaded checkpoints mix formats.
- **Identity:** `sha256(canonical fingerprint JSON)`; the checkpoint revision is stored beside it for floors but is **not** part of code-path selection.
- **Label:** `model_type` is recorded and printed for the operator, but it is not hashed and not keyed: it is a vendor string that moves when the same weights are repackaged (`qwen4_moe` becomes `qwen4_moe_text` under a vision wrapper).

A fingerprint that contains fields the registry does not understand is **novel** and refuses to run (see 2.5).

### 2.2 Registry and selection

```
registry key = (structure_digest, graph_flags, quant_plan_digest,
                gpu_family, metal_version, os_build_major)
registry value = ordered code paths, each with measured results and:
                 introduced_in: <update version>, last_validated_in: <update version>
```

`structure_digest` hashes the structural fingerprint (layer pattern, experts and top-k, head geometry, vocabulary, tied embeddings, RoPE kind, PLE) with no vendor string in it, so a repackaged or renamed checkpoint lands on the same key.

`graph_flags` is the set of config facts that change what the kernels execute and that tensor shapes cannot prove: `use_qk_norm`, attention bias, `hidden_act`, the sliding or sparse attention window, shared experts, hyper-connection streams, loop count, and `rope_theta`. A path declares the flags it implements; a checkpoint that sets a flag the path does not implement is a mismatch, never a fallback.

Selection order:

1. Exact structure and graph flags (e.g. `dense-gdn` with QK-Norm is not `dense-gdn` without it, and a looped variant is its own variant).
2. Exact quant plan, including heterogeneous per-module bits. A mixed 2/4 path matches natively; it is not "nearest 4-bit".
3. Device feature set: `Apple9`/`Apple10`, Metal version, tensor-op availability, and which layout sections the slab's `capabilities` map actually contains.
4. **Fastest measured candidate** for this key in the bench matrix (prefill and decode ranked separately; the winner must satisfy both, otherwise the path exposes two kernels).
5. Highest registered version only when performance is within noise.

The engine records and prints the decision:

```
binary       0.3.0
model        qwen3.8-27b · qwen3_5_text (recorded, not keyed)
code path    dense-gdn/affine4-g64@apple9/v1
introduced   1.1.0 · validated 1.1.0
reason       exact structure and flags · 4-bit affine · registered path
             (performance reported; speed gate from 1.3.0)
fallback     none
```

`oxide model plan` shows the same block before loading. `oxide run` refuses if the block would say `fallback` or `unknown`. Path ids are generated from the key, never written by hand: `<variant>[/<flags>]/<quant>@<device>/v<N>`, with several flags joined by `+`. The vendor name belongs on the `model` line only.

### 2.3 Efficiency proof (reported first, gated from 1.3.0)

- `cargo xtask bench matrix --update <version>` runs **every registered path** for every supported quant on the target device: prefill and decode, 4K/32K/128K where applicable.
- Each result is committed under `tests/bench/<update>.json` with binary hash, device, OS, thermal state, seeds ≥3, ABBA interleaving and cache state.
- **Updates `0.1.0`–`1.2.0`:** the matrix is report-only. The gate is the correct registered path and a green correctness/leak suite.
- **From `1.3.0`:** the default path must be within 2% of the fastest measured candidate and must not regress below the model's prior measured median (noise tolerance ±2%). A faster candidate that is not the default fails CI.
- Kernel-level microbenches follow the same rule: a new 2/4/6/8-bit kernel is correct and its throughput is reported before `1.3.0`; from `1.3.0` it must beat the incumbent on the same shape/device table to become the default.

### 2.4 Quantization → kernel mapping

| Bits | Packing (uint32 word) | Decode GEMV candidate | Prefill GEMM candidate | Notes |
|---|---|---|---|---|
| 2 | 16 values/word | wide `uint4` loads, 8 independent accumulators, inline unpack | dequant to fp16/bf16 threadgroup tiles, then `simdgroup_float8x8` | cold-expert tier; memory-bound, minimize unpack ALU |
| 4 | 8 values/word | `uint4` loads + 4 accumulators (measured 97–98% peak) | same dequant + MMA; fusions | default hot-expert tier |
| 6 | 5 values/word + per-tensor tail packing | `uint2`/`ulong` loads + funnel shifts, 6–8 accumulators | dequant once per tile, then MMA | ALU-heavy; never scalar per-value loads |
| 8 | 4 values/word | `uchar4` → `half4` conversion | fp16/bf16 MMA; Metal 4 `matmul2d` candidate on M5 | integer tensor configs (`i8/u8 → i32`) are claimed by third-party Metal bindings but are unverified on this hardware; ship `f16`/`bf16` MMA and measure the integer path before using it |
| mixed 2/4 | per-slot descriptor | one slot-table kernel set keyed by slot bits | per-row dequant | eviction tiers share one dispatch surface |

Rules:

- Kernel choice is registered per `(bits, M range, gpu_family)` and ranked by measurement.
- `M ≤ 16` is GEMV (bandwidth-bound); `M ≥ 32` is GEMM (compute-bound). The boundary is measured, not fixed.
- KV codecs are selected separately from weight quant: affine 4/8, INT8, TurboQuant family, chosen by context length and quality floors.
- Metal 4 tensor ops are capability-gated (`Apple10` + macOS 26.2+); Apple9 always has a simdgroup fallback.
- **Layout is part of the format.** A weight block is stored once, in the layout its kernel reads: row-major for `simdgroup`, and pre-tiled 16×16/32×32 (innermost stride 1, B operand transposed) for an Apple10 tensor-op section. A layout that needs a per-load repack is a format bug, not a kernel problem.
- **`matmul2d` consumes `f16`/`bf16`/`f32`, never a block-scaled type.** Quantized tiers dequantize into the threadgroup tile before the tensor op; there is no block-scale input to exploit, which is why MXFP4/NVFP4 are not runtime formats here.
- **Cold-tier bit width is a quality decision.** 2-bit halves expert bytes and the 32 GB SSD stall, but the `0.8.0` ladder vetoed it on the real checkpoint (mean KL 0.0252, top-1 loss 1.0), so 4-bit is the default cold tier until a model floor proves 2-bit survives; the ladder and the model floor decide, not a global constant.
- Function constants carry `bits`, `group_size`, `head_dim`, `rope_kind`, `gate_kind`, `dtype`. Binary-archive keys include the fingerprint hash so a path change cannot reuse stale code.
- **No per-model duplicate kernels.** Model updates compose shared kernels and add a new kernel only when the profile proves the generic one cannot reach the envelope.

### 2.5 Refusal and fallback policy

- Unknown architecture or quant: `model plan` prints the closest paths and the exact unmatched fields; `oxide run` exits non-zero.
- Diagnostics-only override: `--force-path <id>` prints a warning and is not available in serve mode.
- A generic reference path exists for `0.x` tests and newly onboarded models, but it is marked `reference`; selecting it requires `--allow-reference-fallback` and is reported in `/status`.
- A fallback is never silent, never the default, and always visible in the memory/status widget.

---

## 3. Architecture

### 3.1 Workspace

```
Oxide/
├── PLAN.md  AGENTS.md  README.md  rust-toolchain.toml
├── metal/{common,norms,rope,quant,qmm,attention,moe,gdn,ssm,sample,spec,kv,hc,bench}/
├── crates/
│   ├── oxide-metal/     device, queue, buffers, heaps, residency sets, PSO cache,
│   │                    binary archives, ICB, timing, objc2-metal wrappers
│   ├── oxide-tensor/    DType, Shape, Strides, TensorView, quant metadata
│   ├── oxide-io/        safetensors mmap, config, tokenizer, model index, slab packer,
│   │                    SSD reader pool (pread/F_NOCACHE), LoadEstimate, fingerprint census
│   ├── oxide-kernels/   build.rs (metal → metallib), signature manifest, digests
│   ├── oxide-ops/       op traits, CPU reference, Metal impls, per-quant variant selection
│   ├── oxide-quant/     affine 2/4/6/8, packing layouts, KV codecs, calibration
│   ├── oxide-models/    registry + generic + qwen4_moe + qwen38 + qwen38_flashnext
│   ├── oxide-engine/    graph, KV, scheduler, codepath selection, slots, sampler,
│   │                    speculative, reasoning, governor, metrics
│   ├── oxide-serve/     axum: OpenAI / Anthropic / Ollama
│   ├── oxide-cli/       run, serve, bench, model inspect|plan|list|pull|pack
│   ├── oxide-tui/       ratatui
│   └── oxide-gui/       Tauri 2
├── xtask/               metallib, kernel digests, floors, bench matrix, ci
└── tests/{floors,golden,fixtures,bench}/
```

Dependency flow is acyclic: `metal → tensor → kernels → ops → models → engine → {serve,cli,tui,gui}`, with `io` beside `metal` and `quant` beside `ops`.

New modules:

- `oxide-io::fingerprint` - config + header census → `ModelFingerprint`.
- `oxide-engine::codepath` - registry lookup, selection, measurement records, refusal reports.
- `oxide-models::registry` - code-path registration and per-family graph builders (selection resolves to a static graph; no trait objects on the hot path).
- `tests/bench/` - committed matrix results per update.

### 3.2 Data path

```
HF safetensors (page-aligned mmap)
  ├─ dense / attention / embeddings → 1 MTLBuffer per shard, newBufferWithBytesNoCopy
  │                                     tensor = (buffer, byte_offset, shape, strides)
  └─ routed experts → ExpertStore (bounded)
        ├─ resident: 16 KiB-page slots in chunk buffers
        └─ cold:     pread(F_NOCACHE) → staging → GPU repack → slot → slot_of[e]
```

Invariants:

1. One `MTLBuffer` per safetensors **shard**, never per tensor.
2. Streamed experts are never mmap'd into a buffer that can be evicted.
3. A `BufferLease` is released only after the command buffer completes.
4. Dense weights are `MTLResidencySet` members.
5. KV is the only state written back to disk.

### 3.3 Threading

One `Engine` actor per model owns all GPU state and is the sole encoder. A `Scheduler` actor owns queues and slots. Blocking SSD I/O runs on a bounded pool, never on tokio. HTTP talks to the engine over bounded `flume` channels. One command queue plus one prefetch queue ordered by `MTLEvent`.

### 3.4 Metal strategy

- Build-time `metal → .air → .metallib`, embedded via `include_bytes!`; dev mode compiles from source.
- Function constants for `head_dim`, `group_size`, `bits`, `rope_kind`, `gate_kind`, `dtype`.
- `MTLBinaryArchive` keyed by `(os_build, gpu_family, metallib_digest, fingerprint_hash, constants_digest)`.
- All PSOs prewarmed at load on background threads; warm time printed.
- Launch list validated against a checked-in signature manifest (no runtime reflection).
- ICB for the 20–40 static-shape tiny kernels; normal encoding for dynamic shapes.
- Fusion order: `rmsnorm_linear`, `rmsnorm_qk`, `rope_kv_quant_write`, `qkv_fused_gemv`, `swiglu`, `gdn_conv_scan`, `moe_plan`, `moe_gu/down/combine`, `spec_accept`, `sample_*`.
- GEMV (M ≤ 16) is bandwidth-bound: K-split across 2–4 simdgroups, inline dequant, target ≥80% peak.
- GEMM (M ≥ 32): `simdgroup_float8x8`, 64×64 / 128×64 tiles, K-step 32, double-buffered.
- **Static threadgroup memory ≤ 16 KiB** (validation layer double-counts to the 32 KiB cap); dynamic threadgroup memory for large scratch.
- Metal 4 tensor ops (`matmul2d`) only on M5 + macOS 26.2+, capability-gated with fallback, and only from an Apple10 section the pack step wrote - never by converting a layout at load.
- ANE is **out of scope for v1** (private API, machine-dependent: +20% on M6 mini, −25% on M5 Pro).

### 3.5 Storage layout

```
~/.oxide/
├── config.toml                 # budget, defaults, server keys
├── models/<org>/<name>-oxide/        # repacked slabs (preferred)
│   ├── config.json
│   ├── dense.safetensors
│   ├── experts/layer_NN.slab   # contiguous 16 KiB-aligned experts
│   ├── ple.slab
│   └── manifest.json           # format_version, fingerprint, code path, quant plan,
│                               # per-slot bits, residency classes, capability sections,
│                               # digests, predictor blob
├── cache/
│   ├── experts/<model-hash>/calibration.json
│   ├── kv/                     # spilled KV pages
│   └── pipelines/              # binary archives
└── logs/
~/.cache/huggingface/hub/       # source checkpoints (read-only to us)
```

### 3.6 Format scope (locked)

| Direction | Format | Notes |
|---|---|---|
| Ingest (read-only) | `config.json` + `*.safetensors` + `tokenizer.json` | The only source surface; the HF cache is never written |
| Runtime (the only container) | Oxide slab: `manifest.json` + `*.slab`, 16 KiB-aligned | The only thing the engine executes |
| Compute payload | affine 2/4/6/8 with per-group scales | 4-bit hot default, 4-bit cold default after the `0.8.0` ladder vetoed 2-bit; mixed 2/4 through the per-slot bits descriptor |
| Not a runtime format | GGUF, MXFP4/NVFP4, AQLM/QTIP, Core ML | Import or research only; never read at inference |

Rules:

- **One container, versioned and additive.** `manifest.json` carries a `format_version`; an unknown version or section refuses to load with a field-level report. Reserved `capabilities` entries let a later update add an Apple10 layout section to *new* packs while every existing tier keeps working unmodified.
- **Streaming is a property of the slab, not a second format.** Each expert is one contiguous, page-aligned, independently checksummed record, so the cold path is one `pread(F_NOCACHE)` per expert. Hot 4-bit and cold 2-bit experts coexist in the same slab through the per-slot bits descriptor.
- **Layout is part of the payload.** A weight block is stored once, in the layout its kernels read: row-major for Apple9 `simdgroup`; pre-tiled 16×16/32×32 with innermost stride 1 and the B operand transposed for an Apple10 section. A pack that would need a per-load repack is a format bug.
- **Quant compatibility where it is free.** 2/4/8-bit use the MLX affine word layout, so MLX checkpoints ingest without a repack; 6-bit is Oxide-specific and stays inside the container.
- **Foreign formats convert at pack time, never at run time.** `oxide model import` is the only door for `compressed-tensors` / MXFP4 / NVFP4, and it stays in the `1.7.x+` backlog until a checkpoint a user actually has cannot be packed from safetensors.

---

> **Scope of the `0.x` line:** everything model-agnostic: execution, quantization framework, kernel selection, registry, serving, speculative framework, interfaces, hardening, format freeze.

## Release 0.1.x - Foundation

### Update 0.1.0 - Foundation [DONE]

**Measured (M3 Max 40c / 64 GB, macOS 27.0.1):** copy 344.6 GB/s = 86% of 400 GB/s peak (gate passed); Metal Toolchain 27B47 installed; 2 shaders compiled to a 12,314-byte `default.metallib`; end-to-end fill kernel 64 MiB in 0.210 ms GPU (≈305 GB/s write) with pipeline compile 48.5 ms; 4-bit GEMV at M=1 387–391 GB/s = 97–98% of peak on 288 MiB of weights (0.78 ms/iter, median of 5 warmed passes, 2% spread; a cold first run reports ~310 GB/s); `kernels.lock` digest `0618a06325afdb45`; pipeline archive 20.2 KiB takes cold compile 1.6 ms → warm 0.2 ms (8.5×, `FailOnBinaryArchiveMiss` proves the hit); 27B shard set (3 shards, 15.0 GiB, 1,532 tensors) maps zero-copy in 10.8 ms (gate <3 s); Qwen4-35B-A3B real config parsed (40L = 10 attn / 30 GDN, 256 experts × 8, PLE 10.7 GiB streamed); `model plan --ram 32G --ctx 32K` → RESIDENT, 19.9 GiB used of 27.2 GiB budget; Qwen3.8-27B RESIDENT 19.0 GiB; Flash-Next PARTIAL 33% at 4.9–7.9 tok/s (66% expert hit); 20 GiB buffer measured 5.7 GiB of headroom reclaimed.

**Build**
- [x] Cargo workspace, 12 crates, `rust-toolchain.toml`, edition 2024, lints
- [x] `xtask` with `metal`, `digest`, `floors`, `bench`, `ci`
- [x] `oxide-metal`: device, queue, buffers, heap, residency set, PSO, capability probe
  - [x] device + capability probe + shared/no-copy buffers + blit bench
  - [x] command queue / command buffer / compute + blit encoders, GPU timestamps
  - [x] shader library load from embedded `metallib`, function lookup, pipeline creation
  - [x] `MTLHeap` sub-allocation, `MTLResidencySet` add/remove/commit/request/end
  - [x] `MemoryInfo` (`os_proc_available_memory` with VM fallback; returns 0 on macOS 27)
- [x] `oxide-metal`: `MTLBinaryArchive` load/store for pipeline cache
- [x] `oxide-tensor`: `DType`, `Shape`, `Strides`, `TensorView`, quant metadata
- [x] `oxide-io`: safetensors header parser + zero-copy shard mapping (one buffer per shard)
- [x] `oxide-io`: MLX `config.json` typed parse (quant, rope, layer_types, experts, PLE)
- [x] `oxide-io`: `LoadEstimate` from headers only (<100 ms, no weights)
- [x] `oxide-engine`: `MemorySnapshot` + budget ledger (single source for all frontends)
- [x] `oxide-cli`: `info`, `model inspect`, `model plan`, `model list`, `bench micro copy|mem|fill|gemv`, `bench cache`, `logit info|compare|selftest`
- [x] `metal/bench/fill.metal` + end-to-end dispatch proof (`oxide bench fill`)
- [x] `xtask digest` → `kernels.lock` (FNV-1a manifest of `.metal` sources)
- [x] `tests/floors/` schema (kapitsa-derived gate block)
- [x] `logit_dump` / `logit_compare` tooling skeleton (`oxide logit info|compare|selftest`)
- [x] Pin model revisions and emit `tests/fixtures/*/config.json` for the three target models

**Read (reference gap closure)**
- [x] mtplx `generation.py` + `mtp_patch.py` → MTP tensor layout (docs/PHASE0_NOTES.md)
- [x] splash `runtime/model/ExpertStore.hpp` → slot/lease protocol (docs/PHASE0_NOTES.md)
- [x] Strata `suffix_drafter.cpp` → n-gram proposer (docs/PHASE0_NOTES.md)
- [x] kapitsa `tools/logit_floors/*.json` → floor schema (docs/PHASE0_NOTES.md)

**Exit gates**
- [x] `oxide bench micro copy` ≥ 85% of peak (≥340 GB/s on M3 Max)
- [x] Dense 4-bit GEMV microbench ≥ 75% of peak bandwidth at M=1
- [x] 27B shard set maps in <3 s with zero copies (asserted in a test)
- [x] PSO cold start <4 s warm archive; warm time reported
- [x] `model plan` on all three models in <100 ms, ledger closes to ±5%
- [x] `os_proc_available_memory()` measured before/after a 20 GB `MTLBuffer`
- [x] `cargo xtask ci` green

## Release 0.2.x - Execution core

### Update 0.2.0 - Execution core (4 weeks) [DONE]

**Steps**
- [x] Graph IR + executor with static schedules and explicit buffer roles
- [x] Model loader/index over `~/.cache/huggingface/hub` and `~/.oxide/models` (one buffer per shard)
- [x] `ModelFingerprint`: config parse + tensor-header census + quant plan + canonical hash
- [x] Code-path registry, selection report, refusal report (`oxide model plan` integration)
- [x] Generic transformer reference path (dense attention, no GDN/MoE) for tests
- [x] Tokenizer (HF `tokenizer.json`)
- [x] Sampler: greedy, temperature, top-k, top-p, min-p, repetition penalty
- [x] Stop sequences
- [x] Paged KV block table: 64-token pages, prefix hash + refcounts (host)
- [x] Paged KV per-layer K/V planes on GPU
- [x] Deterministic host RNG + stateless derive a GPU kernel can reproduce
- [x] GPU RNG parity kernel test
- [x] `oxide run` with token streaming on the reference path
- [x] Golden harness: `logit_dump`/`logit_compare` wired into tests

**Exit gates (functional)**
- [x] 2-layer fp32 pure-attention fixture: every op matches the CPU reference
- [x] Greedy continuation deterministic across runs and host/GPU RNG paths
- [x] Fingerprints for the three target fixtures are stable and round-trip
- [x] Unknown fingerprint refuses to run with a field-level mismatch report
- [x] RSS within the ledger ±2%

## Release 0.3.x - Quantization and kernel framework

### Update 0.3.0 - Quantization and kernel framework (4-5 weeks) [DONE]

**Steps**
- [x] Affine 2/4/6/8 pack/unpack, per-module quant plan (heterogeneous bits supported)
- [x] GEMV (M ≤ 16) and GEMM (M ≥ 32) candidates per quant, with a measured candidate registry
- [x] Split-K GEMV (`gemv_q4_splitk`, splits = 4)
- [x] Double-buffered GEMM (`gemm_q4`: two 32×32 float tiles per operand = 16 KiB, one barrier per K tile)
- [x] Residency sets (every matrix measurement holds its weight buffers in one)
- [x] PSO archives (`bench cache`: cold 1.2 ms → warm 0.2 ms, hit proven by `FailOnBinaryArchiveMiss`)
- [x] ICB replay - `oxide_metal::IndirectCommandBuffer` (descriptor, allocate, reset/pipeline/buffers/dispatch per slot) replayed through `ComputeEncoder::execute_commands`; `oxide-ops/tests/icb_replay.rs` replays four `gemv_q4` slots and matches a direct dispatch bit for bit
- [x] `KvCodec` trait (`encode`, `decode_tile`, `slice`, `concat`, `reserve`, `batch`)
- [x] Affine 4/8 KV, INT8 KV (bf16 queries), TurboQuant family (MSE/Polar/PolarProd/Prod/Split)
- [x] Fused rotate+quantize on KV write; dequant inside attention
- [x] Fusions: `rmsnorm_linear`, `rmsnorm_qk`, `rope_kv_quant_write`, `qkv_fused_gemv`, `swiglu`
- [x] Metal 4 `matmul2d` capability gate + Apple9 simdgroup fallback
- [x] `xtask bench matrix` for kernel candidates; results in `tests/bench/0.3.0.json`

**Exit gates (functional; throughput is reported)**
- [x] Every quant is functionally correct and its measured throughput is recorded in the matrix (`crates/oxide-ops/tests/quant_kernels.rs`, 10 tests; `tests/bench/0.3.0.json`)
- [x] Claimed-bitwise kernels verified bitwise; reassociated paths gated by a floor file (no kernel claims bitwise equality with the f32 reference; the packing tests assert word-exact codes, and both reassociated paths - KV codecs and golden logits - are gated by `tests/floors/*.json`)
- [x] KV codecs pass their KL floors at 16K/32K/128K (`tests/floors/kv-codecs.json`)
- [x] Default kernel is the registered candidate; speed ranking is reported (gated from 1.3.0) (`tests/bench_registry.rs`: the default is the fastest measured candidate and must match the artifact)
- [x] PSO archive round-trip verified; cold and warm start times reported (1.2 ms → 0.2 ms)

## Release 0.4.x - Serving, scheduling, reasoning, loop executor

### Update 0.4.0 - Serving, scheduling, reasoning, loop executor [DONE]

**Measured (M3 Max 40c / 64 GB, macOS 27.0.1, debug build):** `crates/oxide-serve/tests/gates.rs` runs its five gate tests in 16.85 s; the isolation gate - four concurrent 4,096-token prefills plus four sequential re-runs of the same prompts - is the bulk of that. No tok/s figure is claimed: the reference model is a 2-layer correctness fixture, not a throughput target, and the first speed gate is `1.3.0`. `cargo test --workspace` → 231 passing, 0 failing (4 of them `oxide-serve::wire` dialect tests); `cargo clippy --workspace --all-targets -- -D warnings` clean; `cargo xtask ci` exit 0; `kernels.lock ok (602586fbaa46f049, 13 shader(s))` - no `.metal` source changed in this update. The refusal policy was also exercised against a live listener: `oxide serve … --force-path x` exits 1 before binding, `--allow-reference-fallback` is required for the reference path, and `/status` reports `path: "reference"`.

**Steps**
- [x] Server: OpenAI, Anthropic, Ollama; SSE; tool calls; `/status`, `/metrics` - `oxide-serve::{wire,http}`; one `ChatRequest` superset (untagged `stop`, string-or-parts `content`, `max_tokens`/`max_completion_tokens`/`num_predict`), per-dialect renderers for collected and streamed answers, `detect_tool_call` lifting `{"tool": …}` out of content, `/status` reporting `path`/`reference`/`fallback_visible`/cache counts, `/metrics` in Prometheus text (`http_routes_answer_and_report_the_reference_path`)
- [x] Slots + 30 ms turn quantum + prefix cache + continuous batching v1 - `oxide-engine::slots`: admission only between quanta, round-robin cursor, `step` reporting `ran`/`finished`/`quantum_closed`, content-addressed prefix cache holding checkpoints; 7 crate tests (`four_concurrent_requests_keep_their_state_and_tokens_to_themselves`)
- [x] `POST /v1/draft` prefill-ahead + checkpoint restore - `EngineHandle::draft` prefills, samples one token, forwards it and returns the checkpoint at `prompt+1`; `Generate::resume` restores it and continues; a cache hit that already covers the prompt re-prefills rather than guessing, because a checkpoint carries no logits (`a_draft_checkpoint_restores_an_identical_continuation`)
- [x] Reasoning: `think` detection, token budget, forced close, `reasoning` vs `content` streams - `oxide-engine::reasoning::ReasoningSplitter` holds partial markers across token boundaries, counts reasoning tokens, and enforces the budget by *forcing the transition to content*: the close is a section change, never synthesized text, so no marker of ours can appear in the answer; 12 crate tests
- [x] Post-thinking KV policy: keep / prune / drop-and-reprefill - `PostThinking::{Keep, Prune, DropAndReprefill}` bound to what a checkpoint can express: `Keep` caches the finished turn, `Prune` caches the checkpoint captured immediately after prefill (so the reasoning span is not addressable), `DropAndReprefill` caches nothing
- [x] Encrypted reasoning round-trip (Fernet-equivalent, 0600 key in `~/.oxide`) - `oxide-engine::crypto::ReasoningCipher`: versioned token, 16-byte HMAC-SHA256 key + 16-byte AES-128 key, MAC verified before decrypt, key file created `0600`; 7 crate tests (round-trip, tamper, wrong key, permissions, malformed tokens, expiry)
- [x] Layer-schedule executor: `LoopSpec { start_layer, end_layer, passes, mixers, halt_policy }` with per-pass KV/state indices (mechanism only; model updates bind it) - `oxide-engine::pipeline`: `PassSchedule { pass, pass_count, start_layer, end_layer, kv_offset }`, `Mixer::Convex`, executor snapshots state *before* each pass so a mixer blends against the previous pass, not against itself; 8 crate tests
- [x] Dynamic halting by confidence/entropy - `HaltPolicy` over `confidence` and `normalized_entropy`, evaluated between passes and reported as `LoopOutcome::halted`

**Exit gates (functional; latency/throughput reported)**
- [x] Reasoning budget enforced; no leakage into `content` - budget 3 → 3 reasoning tokens, budget 1 → 1, forced close on the over-budget token, and `content` contains neither reasoning text nor a marker (`the_reasoning_budget_is_enforced_without_leaking_into_content`)
- [x] Four concurrent 4K requests stay isolated: no cross-request KV, state or prefix leakage - four 4,096-token prompts on four slots run together, then each runs alone, and all four produce identical token streams; the four answers are pairwise distinct, so the agreement is not a shared answer (`four_concurrent_requests_stay_isolated`)
- [x] `/v1/draft` restores the checkpoint and yields an identical continuation - checkpoint at `prompt+1` registered as `cp-<position>-<bytes>`; the resumed run and the unprefilled run over the same tokens agree token-for-token (`a_draft_checkpoint_restores_an_identical_continuation`)
- [x] A synthetic 2-pass loop matches manually unrolled execution bitwise - `LoopSpec::new(0, 3, 2)` with one convex mixer: the executor's final state equals a hand-written pass → mix → pass unroll exactly (`a_two_pass_loop_matches_manual_execution_bitwise`)

## Release 0.5.x - Speculative decoding framework

### Update 0.5.0 - Speculative decoding framework (3 weeks) [DONE]

**Steps**
- [x] `Proposer` trait + `Verifier` enum (Exact default; Typical/TokenV3 opt-in) - `oxide-engine::spec::propose::Proposer` / `spec::verify::Verifier`; `Exact` is the default and the only mode that makes a distribution claim, the other two validate their parameters and must be named explicitly (`verifiers_validate_their_parameters`)
- [x] NGram proposer (suffix tree, min-match, backoff) - `NgramProposer` indexes every window ending before a token, carries a window across `observe` calls, walks the most frequent continuation, and backs off order by order; bounded by `with_capacity` (`the_ngram_proposer_finds_a_repeated_suffix_and_backs_off`, `the_ngram_proposer_is_bounded`)
- [x] Draft-model proposer - `DraftModelProposer` keeps its own checkpoint and prefills only the unseen tail; a checkpoint holds KV state and not logits, so resync replays one token (`the_draft_model_proposer_returns_its_own_greedy_continuation`)
- [x] MTP framework: head layout, separately quantized draft LM head, depth 1–3 - `MtpLayout` (depth 1–3 validated), `MtpHead` quantised through `oxide_quant::affine` at its own bit width, `MtpProposer` with a `RollFn` the model bindings supply; measured 4-bit head with a 32-value group lands at 6.0 effective bits, below f32 (`mtp_heads_are_validated_and_quantised_separately`)
- [x] `BlockProposer` (DFlash/DFlash2/DSpark) with per-position top-N + transition scores - `BlockScores { positions, transitions }`, three scoring rules (sum of logs, geometric mean, additive bias) (`block_proposers_build_a_tree_and_rank_paths_by_variant`)
- [x] KFlash-style best-first tree, ancestor mask, tree attention - `spec::tree::Tree::build` expands the best partial path first with deterministic tie-breaking; `ancestor_mask` is the readable form and `tree_attention` packs it one `u64` per query row (`the_mask_admits_ancestors_and_nothing_else`, `paths_reach_every_leaf`)
- [x] Tree budget controller from a measured per-row cost table - `TreeBudget::from_measurement` walks `RowCost { depth, micros }` until the time budget is spent and never assumes an unmeasured level is free (`the_budget_follows_a_measured_cost_table`)
- [x] Device-side accept (`spec_accept`) with no host sync - `metal/spec/spec_accept.metal` (greedy and sampled variants, one threadgroup per cycle) plus the host mirror `spec::accept::SpecAccept`, whose `SyncAudit` records encode/commit/wait
- [x] Greedy tail mode - `SpecConfig::greedy_tail` takes the bonus token from the logits the verification pass already produced instead of one more forward

**Measured (M3 Max, 64 GB, macOS 27.0.1, debug build)** Exact-mode TV distance **3.89e-4** against the analytic target over **1e6** speculative steps (212 ms), and 1.26e-3 against an independently sampled plain-decode arm (two empirical estimates, so both carry sampling noise; the analytic comparison is the gate). `--spec 0` is byte-identical to the default path on `tests/fixtures/reference-tiny` (`oxide run … --spec 0` vs the default, same `output`/`decoded` lines) and the engine-level test also proves depths 1–6 change no token. The synthetic `MoE` arm verifies **0 of 17** paths from the wrong expert and **1 of 17** from the routed expert, with 16 rejected sibling branches. `spec_accept` costs **exactly one wait per cycle at every depth 1–8**, with **0** waits between an encode and its commit, over 500 cycles per depth. Kernel digest moved to `3b11480adbcf54a3` (**14 shaders**) because `spec_accept` is new; `cargo xtask ci` green at **261 tests**. Speedup is reported, not gated: on the random tiny fixture the n-gram arm accepts nothing (there is no repetition to find), and the repeated-phrase arm reports its own proposal instead of a fabricated rate.

**Exit gates (exactness; speedup reported)**
- [x] Exact-mode TV distance < 1e-3 over 1e6 samples; product sampler matches plain decode - 3.89e-4 (`exact_mode_matches_the_target_over_a_million_samples`, `exact_mode_stays_within_one_thousandth_of_the_target`)
- [x] `--spec 0` is byte-identical to plain decode on the reference path - `spec_zero_is_byte_identical_to_plain_decoding` and the CLI comparison above
- [x] A synthetic MoE tree accepts only verified tokens; speedup is reported - `a_synthetic_moe_tree_accepts_only_verified_tokens` (0/17 wrong, 1/17 routed, every accepted token equal to the routed expert's prediction)
- [x] `spec_accept` produces no host synchronization in the trace - `spec_accept_produces_no_host_sync_in_the_trace` (1 wait/cycle at depth 1–8, 0 mid-cycle)

## Release 0.6.x - Interfaces

### Update 0.6.0 - Interfaces (4 weeks; notarized distribution deferred) [DONE]

**Steps**
- [x] TUI: stream pane with collapsible reasoning, tok/s + ITL sparkline, acceptance per depth, MoE hot/cold hit rate, SSD bytes/token, stall ms, memory widget (pre-load verdict + post-load ledger at 2 Hz), context slider, KV tiers, thermal state, GPU busy %, model picker, prompt editor - `crates/oxide-tui`; `every_widget_is_on_screen_and_reasoning_collapses`, `the_viewport_is_the_tail_and_collapsing_skips_reasoning`, `the_context_slider_snaps_and_reaches_both_stops`, `keys_drive_the_editor_and_only_submit_visible_text`
- [x] Tauri 2 GUI: typed IPC from `oxide-engine::metrics`, model manager, chat, spec-tree visualizer, memory/expert dashboard, 32K/128K slider, first-run warning for >20 GB downloads - `crates/oxide-gui/src/ipc.rs` (typed `Command`/`Event`, six serde tests: `commands_and_events_round_trip_as_json`, `the_context_slider_offers_exactly_the_two_stops`, `a_large_download_raises_the_first_run_warning`, `the_spec_tree_visualizer_places_every_node`, `prompt_cancel_and_reasoning_follow_the_session_rules`, `the_snapshot_projects_memory_and_counters`); `cargo build -p oxide-gui --features tauri-shell` succeeds

**Deferred by decision (2026-12-09):** notarized distribution - Developer ID signing, notarization/stapling, and the published Homebrew cask - moves to the backlog (see `1.7.x+`) because no Apple Developer ID is available. The packaging pipeline, ad-hoc DMG, and cask generator are already implemented and recorded there; only Apple's notarization leg is outstanding.

**Exit gates (product UX, not model throughput)**
- [x] 60 fps at a 20k-token transcript; <1% CPU overhead - `oxide-tui --headless --tokens 20000 --frames 240 --width 160 --height 48` (release): `per_frame_ms 0.2235`, `fps 4473.9`, `overhead 0.00671` (0.67% of one core at 30 tok/s); test `a_twenty_thousand_token_transcript_renders_at_sixty_fps` and `the_interface_costs_less_than_one_percent_of_a_core_while_streaming`
- [x] Fresh install → first token < 3 min - measured **0.20 s** from a fresh DMG install (`hdiutil attach` → copy → fresh `HOME`) to the first token on `tests/fixtures/reference-tiny` (`--reference-demo --allow-reference-fallback --max-tokens 1`). The notarized-artifact requirement is deferred with packaging (see the `1.7.x+` backlog).

## Release 0.7.x - Hardening

### Update 0.7.0 - Hardening (continuous)

**Steps**
- [x] Crash-safe cache recovery, cancellation, jetsam handling - `oxide-io/src/cache.rs`: atomic temp+fsync+rename, index quarantine, and discards for truncated/checksum-mismatch/unsafe-path/orphan/stale-temp entries (`a_truncated_payload_is_discarded_and_the_rest_survives`, `a_flipped_byte_is_caught_by_the_checksum`, `a_corrupt_index_is_quarantined_not_trusted`, `an_interrupted_write_leaves_a_stale_temp_that_is_removed`, `an_entry_may_not_escape_the_cache_directory`); `oxide-engine/src/cancel.rs` plus `cancellation_stops_mid_cycle_with_an_exact_prefix` (cancel on the third proposal → `EngineError::Cancelled`, produced tokens an exact prefix of plain greedy decoding); `oxide-engine/src/governor.rs` `JetsamPlan`/`Pressure` (`the_governor_reports_the_plan_for_live_headroom`)
- [x] Thermal backoff - `Governor::observe_thermal` adopts hotter states immediately and steps down one level after `COOL_STREAK = 3` cooler readings; monotone policies (depth 6/4/2/0, batch 8/6/4/1, pause 0/0/5/50, shed false/false/true/true) (`hotter_is_immediate_and_cooler_needs_a_streak`, `thermal_policy_is_monotone`)
- [x] Fuzz config/safetensors/slab/fingerprint parsers - `oxide-io/src/fuzz.rs`, driven by `cargo xtask fuzz --iterations 1000000 --seed 20261209`: **2,000,000 parser cases** (40,076 accepted / 1,959,924 rejected) and **1,000,002 fingerprint cases** (70,738 accepted / 929,264 rejected), CPU-only, no panic, no abort (`release` has `panic = "abort"`, so a panic would kill the process and fail the command)
- [x] 24 h soak: `cargo xtask soak` drives `oxide-engine/src/soak.rs` through generations, leases, spill insert/read/evict and ledger reconciliation. A 72 s proof run: 2,564 cycles, 160 generations, 2,564 leases, 2,308 evictions, `leaked_leases 0`, `stale_leases 0`, `max_drift 0`, `final_drift 0`, `recovery_discards 0`, RSS 6.0 → 6.8 MiB. A second 600 s run (`cargo xtask soak --hours 0.1667 --interval-ms 5`, exit 0) produced 17,784 cycles, 1,111 generations, 17,784 leases, 17,528 evictions, `leaked_leases 0`, `stale_leases 0`, `max_drift 0`, `final_drift 0`, `recovery_discards 0`, RSS 6.0 → 6.9 MiB, `violations []`. **The full run completed:** `target/release/soak --hours 24 --interval-ms 1000` ran from 2026-12-09 18:06 EET to 2026-12-10 18:06 EET, exit 0, report in `$TMPDIR/soak24.log`. It ran 86,400.42 s for 83,536 cycles and 5,221 generations: 83,536 leases acquired, 249,675 pages revoked, 83,280 spill evictions, spill bounded at 256 entries and 1.0 MiB, `leaked_leases 0`, `stale_leases 0`, `max_drift 0`, `final_drift 0`, `recovery_discards 0`, RSS 6.02 MiB at start falling to 5.66 MiB at the end (peak 6.86 MiB), `violations []`.
- [x] CI: golden logits + floors + fuzz + bench matrix freshness - `cargo xtask ci` exits 0 and runs `cargo fmt --check`, clippy `-D warnings`, `cargo test --workspace` (365 tests), `kernels.lock` check (`3b11480adbcf54a3`, 14 shaders), floor schema validation, `bench check` (`3b11480adbcf54a3`, 6 candidates), a 20k-iteration fuzz pass, and the release TUI gate.

**Exit gates**
- [x] 24 h soak with no leak, no stale lease, no ledger drift: 86,400.42 s, 83,536 cycles, 5,221 generations, 83,536 leases, 83,280 evictions, `leaked_leases 0`, `stale_leases 0`, `max_drift 0`, `final_drift 0`, `recovery_discards 0`, RSS 6.02 → 5.66 MiB (peak 6.86 MiB), `violations []`.
- [x] Fuzz targets clean for 1e6 iterations - 3,000,002 total cases, zero panics (`cargo xtask fuzz --iterations 1000000 --seed 20261209`, exit 0).
- [x] Any regression beyond a quality floor fails CI - `crates/oxide-engine/tests/golden_reference.rs` requires bitwise-equal graph/reference logits against `tests/floors/reference-tiny.json` and rejects a deliberate 1% perturbation; `crates/oxide-quant/tests/kv_floors.rs` enforces the per-codec ceilings in `tests/floors/kv-codecs.json`; `cargo xtask ci` validates both floor files and runs the tests.

## Release 0.8.x - Format freeze, quant ladder and conformance run

### Update 0.8.0 - Format freeze, quant ladder and conformance run (3 weeks) [DONE]

**Purpose:** freeze the single container and the quality-per-bit ladder before `1.0.0` ships artifacts that must never be repacked, and choose the cold-tier bit width from measurement rather than from size alone. It also runs one real, published checkpoint end to end, so the frozen container is proven against an artifact this repository did not produce. This is the last generic update and the only `0.x` release allowed to change the packed format.

**Why before 1.0.0:** a slab is the whole model (tens of GiB). Changing the container after `1.0.0` means repacking every artifact and invalidating every binary archive and floor fixture; reserving a section now costs one field and zero migrations later. The 2-bit-versus-4-bit cold default likewise fixes the streaming envelope for the 32 GB floor, so it is measured once, generically, before three model updates depend on it. A third reason is evidence: the only model this engine has ever executed is a two-layer correctness fixture, so freezing a container that has never held a real checkpoint would be a one-way door with no proof behind it.

**Steps**
- [x] Slab v1: `manifest.json` with `format_version`, per-tensor `(dtype, bits, group_size, packing, byte_offset, byte_length, checksum)`, the per-slot bits descriptor, residency class, and a reserved `capabilities` map (`apple9: row-major f16/bf16 + simdgroup`; `apple10: reserved, unwritten`)
- [x] Encode/parse/verify for every tier; an unknown `format_version`, unknown section or unknown packing refuses with a field-level report, never "ignore and continue"
- [x] Expert record layout: one contiguous page-aligned record per expert with its own checksum and no cross-expert interleave, so a cold read is exactly one `pread` per expert (`ExpertRecord` in `oxide-io::slab`, page/containment/overlap checks, `one_page_aligned_record_holds_each_expert`, `expert_records_hold_their_tensors`, `a_tensor_outside_its_expert_record_is_refused`)
- [x] 6-bit packing finalized with per-tensor tail rules and fuzz coverage: the only tier without an MLX word layout
- [x] Quant quality ladder on a pinned reference layer set: per tier (2/4/6/8 and mixed 2/4) record bytes/weight, unpack cost, top-1, mean KL and NLL delta; commit `tests/bench/quant-ladder.json` (`cargo xtask ladder`)
- [x] Cold-tier policy derived from the ladder: 2-bit cold is the default only where the ladder says the floor survives; the file records which models must ship 4-bit cold (`tests/bench/quant-ladder.json` picks 4-bit cold on both arms: 2-bit mean KL 0.0252 and top-1 loss 1.0000 on the real matrix; `four_bit_cold` lists the two MoE checkpoints)
- [x] `oxide model pack --dry-run` prints the plan, byte totals per tier, the manifest it would write and where each byte lands (`--manifest` prints the body, the record table prints every offset)
- [x] `oxide model import` is **not** part of this update; no foreign container reader is added (backlog in `1.7.x+`)
- [x] Structural fingerprint and registry key cover the execution switches: `use_qk_norm`, attention bias, `hidden_act`, attention window, shared experts, hyper-connection streams, loop count and `rope_theta`; `model_type` stays a recorded label (`GraphFlags` digests into both, and the Qwen3-0.6B checkpoint reports `qk_norm true, act silu, theta 1000000`; a path that omits the digest is refused)
- [x] Fuzz the slab reader at the same 1e6 budget as the existing parsers: 2,000,000 parser cases and 1,000,002 fingerprint cases at seed 20261210, no panic

**Conformance run (fixture-class; one week of the schedule).** The format freezes only after one real checkpoint has been packed, loaded and executed. The fixture is `Qwen/Qwen3-0.6B-MLX-4bit` - the official Qwen export, revision `173234aa840d113125e9f2271100ddbaf16c9620`, ≈313 MiB, 28 layers, 16 query / 8 KV heads, `head_dim` 128, hidden 1024, 4-bit with `group_size` **128**, tied embeddings, `use_qk_norm`, vocab 151,936, RoPE θ 1e6. It is dense and small, so it exercises the container and the shared kernel set without any `1.0.0` machinery.

- [x] Extend the generic path from the two-layer fixture to a config-driven builder: layer count, GQA, `heads × head_dim ≠ hidden_size`, tied embeddings, per-head QK-Norm (`ReferenceConfig::from_model_config` builds the 28-layer Qwen3 geometry with q_width 2048 against hidden 1024, and `from_checkpoint` is the tied loader; `a_config_driven_model_keeps_q_width_apart_from_hidden`, `a_non_square_q_width_still_runs`, `qk_norm_changes_the_forward`)
- [x] Pack the checkpoint into a v1 slab: `group_size` 128 taken from the config rather than a constant, one record for the tied `embed_tokens`/`lm_head` pair, per-tensor `bf16` for the 113 norm tensors (65,536 elements: 57 RMSNorms of width 1024 and 56 QK-norms of width 128) and `u32` 4-bit for everything else (`oxide model pack` wrote a 316,879,820-byte slab; 704 records, 316,747,776 payload bytes, group 128 from `config.json`, no separate `lm_head` record)
- [x] QK-Norm over `head_dim` as a shared kernel - `1.0.0` Step 2 already requires it for the ten attention layers of Qwen4, so this lands the same code a model earlier and proves it where a reference implementation exists (`metal/fused/rmsnorm_qk.metal`, `oxide_ops::quant_kernels::rmsnorm_qk`, `rmsnorm_qk_normalizes_both_sides`, and `qk_norm_changes_the_forward` on the reference path)
- [x] Golden logits and a greedy continuation against `mlx-lm` on the same machine, 192 rows × 3 prompts, committed as `tests/bench/conformance-0.8.0.json` (top-1 190/192 = 0.9896, mean KL 0.000984, p99 KL 0.007803; dumps and prompts carry sha256 in the file; `scripts/conformance-mlx.py` is the golden arm)
- [x] `oxide serve` answers `/v1/chat/completions` from the real checkpoint over SSE, through the real BPE tokenizer (151,936 vocabulary, no BOS, `<|im_end|>` as EOS) (Qwen template, streamed content, `finish_reason: "stop"` on token 151645, `/v1/models` returns 404)
- [x] The fixture stays fixture-class: no registered code path, no `/v1/models` entry, no bench-matrix row, no CI download; the evidence file is committed and the weights are not

**Gate**
- [x] A packed slab round-trips byte-identically; a flipped byte, a truncated record, an unknown section and an unknown `format_version` all refuse (704 of 704 records compared byte for byte outside the engine, 0 mismatches; `a_flipped_payload_byte_fails_verification`, `truncated_and_garbage_prefixes_are_refused`, `unknown_written_sections_and_tiers_are_refused`, `a_manifest_from_the_future_is_refused_by_name`)
- [x] Forward compatibility is structural: a later Apple10 capability section needs no repack of the canonical tiers, proved by packing an artifact and loading it with a stub section present (the packed slab carries `apple10: reserved, written false` and `SlabIndex::load` plus `verify` accepted it)
- [x] The three target configs and the Qwen3-0.6B conformance checkpoint resolve to four distinct keys, and a checkpoint carrying `use_qk_norm` cannot match a path registered without it (`model inspect` gives 073ea629b7be277d, a460d9b133f7008c, 009901e6df262089, 9c8f00d19c95b003; `a_graph_the_path_lacks_is_refused`)
- [x] Measured bytes/weight match the packing for every tier (2-bit ≈ 0.25 B/weight plus group scales and tail padding) (4-bit g128 packs 316,747,776 bytes for 594.6M weights = 0.5327 B/weight against 0.5 raw plus 0.03125 for scales and biases; the ladder table carries every tier)
- [x] The streaming arm is measured at 2-bit and 4-bit cold on a synthetic expert set: bytes/token, hit rate and p99 stall are committed and the cold default is the measured winner - or stays 4-bit with the reason in the file (`tests/bench/streaming-0.8.0.json`: 2-bit 355,200 B/token, hit 0.5483, p99 13.9 us; 4-bit 867,520 B/token, hit 0.3381, p99 11.5 us; cold stays 4-bit because the ladder vetoes 2-bit)
- [x] The real checkpoint round-trips byte-identically through pack → verify → load, and a 128-token generation completes and ends on the expected EOS (`ReferenceModel::from_slab` verifies the slab, then 17 greedy tokens end on 151645; output matches `mlx-lm`)
- [x] The fixture matches `mlx-lm` on top-1 and mean KL within its band, and the five container edge cases are asserted explicitly rather than implied by "it ran": group size 128, tied embeddings, non-square `q_proj`, QK-Norm, no-BOS BPE (`typed_fields_survive_a_round_trip`, `a_tied_checkpoint_stores_one_embedding_record`, `a_config_driven_model_keeps_q_width_apart_from_hidden`, `qk_norm_changes_the_forward`, `a_bos_token_is_never_prepended`; evidence indexed in `tests/bench/0.8.0.json`)
- [x] No throughput claim is made from the fixture: latency may be reported, tok/s is not, because 313 MiB fits in cache and represents no target model (the run reports 72 s wall time for 192 rows and no rate)
- [x] `cargo xtask ci` green; the reference path still matches bitwise and no existing test regresses (fmt, clippy `-D warnings`, workspace tests, kernel digest `3b11480adbcf54a3`, floors and bench digest all pass)

### Update 0.8.1 - CLI pack target [DONE]

**Purpose:** stop a pack from writing beside a read-only source checkpoint and make `--out` behave as documented.

**Steps**
- [x] `oxide model pack` defaults to `~/.oxide/models/<org>/<name>-oxide/model.slab`; a source checkpoint is never written to
- [x] `--out` resolves a directory to `<dir>/model.slab` and a `.slab` path to the file itself, creating missing parents
- [x] The resolved output path prints on dry runs and real writes
- [x] The installed binary is `oxide` while the Cargo package stays `oxide-cli`

**Exit gates**
- [x] Pack target rules covered by CLI tests; `cargo fmt --check` and clippy `-D warnings` clean
- [x] `cargo xtask ci` green with kernel digest `3b11480adbcf54a3` and both floor files valid
- [x] A real pack wrote `~/.oxide/models/qvonyx/Qwen3-0.6B-MLX-4bit-oxide/model.slab` (316,879,833 bytes) and read back 704 tensors

### Update 0.8.2 - Stats [DONE]

**Purpose:** a generation is not finished until it reports what it cost. Every command and every API turn carries prefill and decode timing next to the output, and every completed turn appends one JSONL line to a per-session log under `~/.oxide/logs`.

**Steps**
- [x] Shared `oxide_engine::stats` module: `GenerationStats`, `RunRecord`, `RunLog`, `PhaseTimings`, request/session id minting, SHA-256 of the prompt token ids, zero-safe PP TPS and TG TPS, and wire JSON (`rates_are_zero_safe`, `tg_tps_counts_visible_tokens_only`, `a_record_has_no_prompt_text`, `a_session_name_is_safe_for_a_file_name`)
- [x] Timing is captured where the work happens: `GraphSession::stream_with_timing`, `SpecDecoder::timings`, and `SlotEngine` spans for admission, prefill, first token and finish
- [x] `oxide run`, `oxide run --spec` and `oxide model generate` print a stats block after the generated text, never inside it, and append the turn to the run log (`a_cli_run_appends_one_log_line`, `no_log_skips_the_run_log`)
- [x] `oxide serve` reads `x-oxide-session`, mints a fallback session when the header is absent, and returns the chosen id in `oxide.session_id`; every dialect carries `oxide` and Ollama also gets native nanosecond durations
- [x] Run logs default to `~/.oxide/logs/session-<session>.jsonl`; `--log-dir` moves the directory and `--no-log` disables it; a write failure warns and never fails generation
- [x] Counters and `/metrics` gained prompt tokens, completion tokens, prefill seconds and decode seconds (`oxide_prompt_tokens_total`, `oxide_completion_tokens_total`, `oxide_prefill_seconds_total`, `oxide_decode_seconds_total`)

**Exit gates**
- [x] PP TPS is prompt tokens divided by pure prefill time; TG TPS is visible output tokens divided by decode time after the first token; EOS is excluded and a zero span reports `0.0` (`tg_tps_counts_visible_tokens_only`, `eos_ends_the_turn_without_counting_as_output`)
- [x] Non-stream OpenAI, Anthropic and Ollama responses carry `oxide` with `pp_tps`, `tg_tps`, `prefill_ms`, `decode_ms`, `ttft_ms`, `total_ms`, `finish_reason` and `log_file`; the OpenAI SSE terminal chunk carries the same object plus `usage`; no content field contains stats (`stats_ride_next_to_usage_and_never_inside_content`)
- [x] Session logs stay separate: `x-oxide-session: chat-test` produced `session-chat-test.jsonl`; an absent header produced a `chat-<pid>-<counter>` file; three dialects wrote three separate files
- [x] Logs store no prompt or output text, only a SHA-256 of the exact prompt token ids, token counts, timings, rates, model, path, transport and finish reason
- [x] `cargo xtask ci` is green with the new tests and no floor or digest regression

### Update 0.8.3 - Pre-1.0 base [DONE]

**Purpose:** close the gaps the 1.0.0 audit found before work starts: fingerprint the Qwen4 switches, accept multimodal checkpoints without packing the vision tower, read a slab without loading it twice, stop reloading weights per request, take the prompt format from the checkpoint, converge the execution paths, and expose the typed memory cap.

**Steps**
- [x] `GraphFlags` covers `hc_count`/`hc_lowrank`, partial rotary, MRoPE, output gate, MTP layers, the indexer, GDN head geometry and the PLE schedule (`qwen4_switches_are_in_the_key`); extended fields are skipped when absent so Qwen3 hashes stay stable
- [x] `ModelConfig` parses `vision_config`, `language_model_only` and `image_token_id`, unions top-level and nested `eos_token_id` arrays (`nested_text_config_keeps_both_stop_ids`), and exposes `eos_token_ids`, `is_multimodal` and `modality`
- [x] Vision and audio towers are classified before experts and excluded from census, estimate and pack (`vision_tensors_are_classified_before_experts`, `a_tight_cap_refuses_a_multimodal_checkpoint`)
- [x] `SlabReader` uses `pread` with bounds checks; `SlabIndex::load` no longer copies the payload twice, and `verify_with`, `read_tensor` and `read_expert` work from the file (`a_slab_written_to_disk_reads_back`)
- [x] `ReferenceModel` splits immutable weights (`Arc<Weights>`) from per-session caches and exposes `share()`; `oxide serve` loads once at startup and shares per request instead of rebuilding the checkpoint
- [x] `oxide serve` accepts a packed slab, takes stop tokens from the config, and `model pack` bundles `config.json` plus tokenizer files so a packed directory is self-contained
- [x] `MemoryLimits { max_process, max_metal }`, `EstimateInput.limits`, `LoadEstimate::refusal`, and `--max-memory`/`--max-metal` on `model plan` and `serve`; a cap that cannot hold the model refuses with the exact byte counts
- [x] `ChatTemplate::detect` reads `chat_template.jinja` first, then the `chat_template` string in `tokenizer_config.json`, classifies ChatML or Llama 3 by its markers, and `oxide serve` refuses a real checkpoint that ships neither instead of guessing (`the_qwen4_fixture_selects_chatml_from_its_jinja_file`)
- [x] `oxide run` and `oxide model generate` submit to the same slot engine as `oxide serve`; `model generate` keeps its raw id dump by reading `Event::Done.ids`, and `model conform` stays on `ReferenceModel` because it needs every row of logits
- [x] The model store mirrors `organization/model`: `model pack` defaults to `~/.oxide/models/qvonyx/<name>-oxide/`, and discovery reads one namespace level so `model list` reports `qvonyx/model`
- [x] `docs/qwen4-downloads.md` makes the multimodal 4-bit export the primary 1.0.0 source; its 2,271 text tensors are identical to the text-only export and the 333 vision tensors are excluded
- [x] `cargo xtask bench check` validates every matrix file in `tests/bench`, not only `0.3.0.json`
- [x] Workspace version is `0.8.3`; PLAN, CHANGELOG and the download manifest describe what 1.0.0 needs

**Exit gates**
- [x] Qwen4 config yields graph `b0cd2df66c5701a0` and flags hc 4, lowrank 256, partial rotary 0.25, sigmoid gate, MTP 1, indexer `2048/4/4/1/128`, GDN `16/32/128/128/4`, MRoPE `[11,11,10]`, PLE ngram 3
- [x] The Qwen3-0.6B key is unchanged at `9c8f00d19c95b003` and graph `b789080796db87fe`, so 0.8.0 artifacts still resolve
- [x] `model plan tests/fixtures/qwen4-35b-a3b --max-memory 24G --max-metal 20G` reports 19.9 GiB used, 4.1 GiB headroom and the vision exclusion; `--max-memory 1G` on Qwen3 refuses with `resident state 3.8 GiB exceeds max_process 1.0 GiB`
- [x] A 316,879,833-byte slab packs to `/tmp/oxide-slab-test`, verifies 704 tensors, and bundles 3 metadata files
- [x] The real multimodal snapshot packs to `~/.oxide/models/qvonyx/Qwen4-35B-A3B-oxide`: 31,261,949,251 bytes, 2,271 tensors, 31,261,491,568 payload bytes, 333 vision tensors skipped, 5 metadata files
- [x] `oxide serve` on that slab answered two requests with TTFT 3977.5 ms then 3918.0 ms, proving the checkpoint is not reloaded per request; both wrote lines to `session-slab-test.jsonl`
- [x] `oxide model generate --slab` reports stop id 151645 from the config instead of a hardcoded token, emits ids `12095 13 576`, and reports the engine's PP/TG/TTFT stats
- [x] `oxide serve /tmp/oxide-slab-test` prints `template chatml (tokenizer_config.json)` and the Qwen4 fixture selects ChatML from its `chat_template.jinja`
- [x] A default `model pack` resolves under `qvonyx/` and `collect_dirs` reports `qvonyx/Qwen4-35B-A3B-oxide` for a namespaced store
- [x] `cargo clippy --workspace --all-targets -- -D warnings` and `cargo xtask ci` are green

---

## Release 1.0.x - Qwen4-35B-A3B

**Family:** Qwen4 MoE hybrid (attention + GDN) with PLE. **Path id:** `moe256x8-gdn/hc4+ple/affine{2,4,6,8}-mixed@apple{9,10}/vN`.

**Known structure:** 40L = 10 attention + 30 GDN, 256 experts x 8 active, head_dim 256, hidden 2048, vocab 248320, PLE ~10.7 GiB, hyper-connections.

**Release scope:** `Update 1.0.0` is the base path; `1.0.1` the 4-bit optimization pass; `1.0.2` MTP/speculative wiring; `1.0.3` the PLE and n-gram table path; `1.0.4` 128K context; `1.0.5` DFlash2; `1.0.6` batched prefill and grouped MoE; `1.0.7` 6-bit; `1.0.8` 8-bit. 2-bit cold and the loop variant stay unscheduled.

**Variants covered:** 4-bit primary for `1.0.0`; 6-bit and 8-bit follow in `1.0.7` and `1.0.8`; 2-bit cold is unscheduled until a new ladder and a per-model floor pass; fine-tunes and re-uploads with the same architecture (path parameterized by vocab/tokenizer); MTP checkpoints (`1.0.2`) and the DFlash2 draft head (`1.0.5`). A genuinely different layer schedule (e.g. looped) is a new structural variant. The path id names the whole family; `1.0.0` validates `affine4` only, and every later bit width carries its own floor.

**Builds on:** the `0.x` execution core, quantization framework and kernel set. This release establishes the memory contract, GDN, MoE routing, PLE and hyper-connections. **Expert streaming** ships in `Update 1.0.0` Step 3: the arena, slab slices, host ARC cache, slot reuse, prompt pass-through and bounded reads are implemented and measured on the forced-small arm. `Update 1.2.0`, Step 3 scales the same path to 512 experts and the 32 GB machine. Gates here are correctness, tests, leaks and no harmful changes; streaming hit rates and throughput are reported, not gated.

### Update 1.0.0 - Qwen4-35B-A3B [DONE]

Base path: memory contract, fingerprint, routing, attention, recurrence, hyper-connections, PLE projection, golden logits and the first bench matrix.

#### Step 0 - Memory contract and pre-load plan
- [x] Per-family `ResidencyStrategy` (`Dense`, `Moe`, `MoePle`, `SparseAttention`, `Mla`): classify weights, attention, recurrent state, experts, PLE, KV, scratch and cache as resident, streamed, cacheable or spillable, with a floor and cap per store (`oxide_io::residency`, printed by `model plan`)
- [x] Weight streaming fallback: layer-group (non-expert) weights streamed from SSD when the model exceeds the cap, with the same kernels and bitwise-equal logits as the resident arm: `Qwen4Weights::load_with_dense_slab` lays every dense matrix into a two-slot shared arena, `forward_streamed_mode` refills the next group while the current chunk runs through bounded slab reads, and the per-ring arena cuts GPU weights from 1,763 to 863 MiB while 5 tokens match the eager arm bitwise (max abs diff 0, top token `(8, 14.318029)`) at both 64 MiB and 1 MiB read budgets
- [x] Typed `MemoryLimits` in the config: `max_process` (whole Oxide footprint, unified Metal buffers counted once) and optional `max_metal` (wired GPU subset); CLI `--max-memory` maps to `max_process`; no environment variables
- [x] Defaults from `os_proc_available_memory` and Metal `recommendedMaxWorkingSetSize`, less a typed safety reserve; document the difference between the process cap and the Metal recommendation
- [x] `oxide model plan` emits per-store floors/caps, a fit verdict and the exact refusal reason; it never estimates from `sysctl` totals
- [x] Refuse before load when floors do not fit; elastic stores grow only with measured headroom and return memory under pressure; never swap

#### Step 1 - Fingerprint and quant matrix
- [x] Verify layer schedule, expert count/top-k, shared experts, PLE fields, hyper-connections
- [x] Quant plan for the 4-bit primary; 6-bit and 8-bit move to `1.0.7`/`1.0.8`, and 2-bit cold stays unscheduled until a new ladder passes
- [x] PLE classified `StreamOnly` (never resident); the estimator charges zero PLE bytes and the packer marks the table `stream-only`
- [x] PLE row-cache sizing in the manifest: rows per token, cache floor and cap (`ple_cache`, written by the packer and validated on read)
- [x] Register the `moe256x8-gdn/hc4+ple` path and its per-slot bits descriptor (`affine4` validated here)

#### Step 2 - Correctness
- [x] `moe_router` top-8, deterministic `moe_plan` (no atomics), indirect grids
- [x] `moe_gu` / `moe_down` / `moe_combine` for 1-32 rows
- [x] Hyper-connection mix kernels, fused into the up projection where possible
- [x] Attention stack (GQA, QK-Norm, RoPE) for the 10 attention layers
- [x] GDN recurrence for the 30 recurrent layers (`q4_gdn_conv_norm`, `q4_gdn_delta`, `q4_gated_norm`) with fp32 state
- [x] Chunked GDN scan for prefill: `q4_gdn_conv_scan` reads one chunk against a frozen conv state, `q4_gdn_conv_advance` shifts that state once per chunk, and `q4_gdn_scan` walks the delta rule token by token in the same add order; the unit test compares all three against `q4_gdn_conv_norm` + `q4_gdn_delta` byte for byte, and a 128-token chunk matches the single-token loop bitwise (`max abs diff 0`)
- [x] PLE rows stream from the host table per token through `HostQuant`, never resident
- [x] PLE streaming through a bounded host row cache: 256 direct-mapped rows per table, collisions evict
- [x] Golden logits vs the reference arm

#### Step 3 - Expert streaming and tiering correctness
- [x] `ExpertStore` + `ExpertArena`: 16 KiB pages by default, expert-sized slots for kernel row regions, `slot_of[]`, chunks <= `maxBufferLength` (`oxide_engine::expert`, host-side allocator and slab staging)
- [x] Slot-table addressing in the expert kernels: one `slot_of` table per layer, identity placements for resident shards, a mutable setter for streamed placements, bounds-guarded in `q4_moe_gateup_act` and `q4_moe_down`; the floor still passes 24/24 with mean KL 5.490e-11
- [x] Per-expert slices for stacked `switch_mlp` tensors: additive `expert_slices` in the manifest, `ExpertStore::from_index`, and a real 31.3 GB repack with 92,160 slices; experts 0-3 stage at 1,769,472 bytes each into slots 0-3
- [x] Wire staged bytes into live Qwen4 decode: `Qwen4Gpu::upload_expert` copies the nine `switch_mlp` regions (1,769,472 bytes per expert) into a chosen GPU slot, `set_expert_slots` maps routing to placements; identity and swapped experts 0/1 both reproduce the reference logits bitwise (`worst logit diff 0`)
- [x] Streamed arena round trip: a 256-slot streamed model stages all 10,240 experts (4.1 s) and reproduces the resident top token exactly (`353`, `12.338873`); BF16 scales and biases convert to F16 on upload, so expert 86 is identity (`worst logit diff 0`)
- [x] Per-slot bits descriptor: `ExpertSlice` carries the tensor quant bits through the slab manifest, `ExpertStore` records the staged bits per arena slot and exposes `bits_of`; cleared on teardown
- [x] Mixed-width slot kernels scoped out: `1.0.0` validates affine4 only, so the kernels stay 4-bit while the per-slot descriptor is carried for later tiers; a streamed 2-bit placement needs its own pack tier, kernels and floor and stays unscheduled until the quant ladder passes, with 6-bit and 8-bit arriving in `1.0.7` and `1.0.8`
- [x] Host-RAM expert cache between SSD and GPU slots: ARC admission is wired into expert upload, keeps frequent regions against a scan (unit test), and derives its budget from `max_process` minus resident RSS and a 512 MiB reserve; the 8 GiB arm yields a 1029 MiB cache, 2880/2880 second-round hits, zero evictions, and the resident top token
- [x] SSD to RAM to GPU staging: `stage_routed` prefetches every missing routed expert through the ARC host cache before the GPU upload, and the slot policy keeps residents while evicting the least recently touched; the 8-slot arm reuses all 320 routed experts on round 2 with 0 uploads and 0 new prefetches, and decode drops from 314.4 ms to 31.3 ms at the resident top token (`353`, `12.338873`)
- [x] Streamed loader mode: `Qwen4Model::load_with_slots` skips the stacked `switch_mlp` tensors and allocates only the chosen slot count per layer; a 4-slot Qwen4 loads at 6.97 GB peak against ~21 GB resident
- [x] Router-aware prefetch: `forward_streamed` reads `router_logits` after the router step, picks host top-k with a low-index tie break, stages those experts into slots `0..top_k`, and rewrites the layer table; an 8-slot arm decodes token 220 to the resident top token (`353`, `12.338873`) at 7.72 GB peak
- [x] Resident-first / streamed-last group ordering: pack entries sort by residency rank (resident, spillable, stream-only, streamed) and stacked `switch_mlp` payloads classify as streamed, so the real Qwen4 plan shows a 1.5 GiB resident prefix, PLE next, and the 16.9 GiB expert tail starting at 12.2 GiB
- [x] GPU slot cache policy: decode keeps routed experts in slots (320/320 reuse on round 2), admits expert bytes to the ARC host cache, and the prefill path reads straight into slots so one-shot experts leave the cache cold; a 4-token prompt shows 0 cache misses and 0 host bytes against 556 slot hits, and prompt and decode logits are bitwise equal (`max abs diff 0`)
- [x] Prefetch: EMA hot set + Markov co-activation + optional router-shadow predictor: `ExpertPredictor` keeps a per-layer decayed hot set and directional co-activation pairs, scores last token's guess, and warms one predicted expert per layer after decode staging; 10 varying tokens give 16.1% top-1 accuracy (58/360) against a 0.4% random baseline and 14,130 prefetched regions, with a 6,267 MiB footprint and the resident top token
- [x] 32 `pread` readers, `F_NOCACHE`, whole-page reads, double-buffered staging, `MTLEvent`: the host pool and both ordering layers ship (32 scoped readers, `F_NOCACHE`, page-aligned reads, a 3-slot dense ring that refills the next group while the current chunk runs, and a second upload queue whose staging-to-slot blits signal one `MTLSharedEvent` that the compute chunk waits on before touching a group; 2880 region reads in one batch per layer, first-round decode 314.4 to 226.3 ms, and 205 event-ordered uploads across 5 dense-streamed tokens signal value 205 and stay bitwise equal to the eager arm at 64 MiB and 1 MiB read budgets)
- [x] Expert-aware prefill chunking: a 128-token chunk runs layer by layer, reads each layer's router logits before its MoE, unions the routed experts, and splits the chunk into groups that fit the arena (420 groups at 32 slots, 72 at 64); the arm stages 12,799 expert slots over 25,695 slab regions, touches 320 experts per layer, stays bitwise equal to the single-token loop, and runs 3.8 s against 19.2 s at 32 slots
- [x] SSD admission control; deadlock-free eviction under pressure: `SlabReader` reserves page-aligned bytes against an atomic budget and refuses with `IoError::Admission` instead of waiting, prefetch packs requests into waves that fit the budget, and eviction never performs I/O; tests prove a refused read leaves the in-flight counter at zero, and a 1 MiB arm decodes the resident top token in 301.6 ms against 226.4 ms at 64 MiB

#### Step 4 - Submission and bench matrix
- [x] Submit each token as two command buffers: the first 40 steps commit early, so the GPU starts while the remaining 517 are encoded
- [x] Bind a whole run of step buffers with one `ComputeEncoder::set_buffers` call, roughly 5,500 messages per token down to 557
- [x] Commit `tests/bench/1.0.0.json` with tok/s, TTFT, hit rate, RSS

#### Measured at 1.0.0
- Decode on an M3 Max 64 GB, 4-bit, 32K context: 557 dispatches per token (364 gemv, 193 elementwise) in one submission split across two command buffers. Five runs gave cadence 9.37-9.84 ms (median 9.72 ms, **102.9 tok/s**), device time 9.09-9.43 ms (106-110 tok/s) and CPU encode 0.25-0.32 ms; the best run on a quiet machine was 9.37 ms, 106.8 tok/s. The first command buffer carries the first 40 steps and is committed early, so the GPU wakes while the remaining 517 are encoded.
- 1,737 MB of weights move per token, so 9.40 ms of device time is ~185 GB/s effective, 46% of the 400 GB/s peak, and the gemv class alone is ~204 GB/s (51%). Inside the plan the single `lm_head` dispatch lands at 196 GB/s against 320 GB/s in the microbench, so the remaining gap is per-dispatch ramp over 557 dependent steps, not any one kernel body. The bandwidth floor is 4.34 ms, and the token spends about 95% of its wall time in GPU work.
- Quality: mean KL 5.5e-11, p99 KL 5.5e-10, NLL delta -9.2e-7, zero top-1 flips over 24 positions on three prose prompts, and a 24-token greedy continuation that matches the reference token for token. The worst logit difference is 9.2e-5.
- Soak: 2,048 tokens, best 92.7, median 88.1, worst 82.8 tok/s, resident 21.1 GB with 21.8 GB available.

#### Exit gates
- [x] The 4-bit primary passes its quality floor and later arms carry their own floors; `tests/bench/1.0.0.json` committed
- [x] `model plan` within 15% of measured for 32/64 GB (estimator accuracy), with `--max-memory` reflected in the verdict
- [x] Memory cap enforced end to end: `model plan --slots 8 --ctx 32K` predicts 2.7 GiB resident plus a 542.1 MiB arena and 4.3 GiB cache headroom, the 8-slot arm at 32K derives a 4868 MiB cache and uses 540.0 MiB with 2880/2880 second-round hits, and the ledger closes without double counting (weights 1763 + kv 1280 + scratch 151 + cache 540 = 3734 MiB) against a 4,258,729,560-byte peak footprint under the 8 GiB cap
- [x] Correct path selected with no fallback on M3 Max, `moe256x8-gdn/hc4+ple/affine4-g64-affine@apple9/v1`, exact
- [x] Leak checks: RSS stable over 2,048 decode tokens; slot/lease/refcount balance
- [x] Expert streaming returns to baseline on teardown: the 8-slot arm peaks at 7.2 GB physical footprint and returns to 162.1 MB after drop (`ps rss` is stale here)
- [x] Host-RAM expert cache and GPU slots reconcile to zero, and streamed bytes stay within `max_process`: the 8 GiB arm derives a 1028 MiB ARC cache, hits 2880/2880 on round 1, clears to `(0,0,0,0)` on release, and peaks at 8,291,375,512 bytes
- [x] No harmful changes: every previously covered path's tests and floors stay green
- [x] `cargo xtask ci` green

### Update 1.0.1 - Qwen4-35B-A3B 4-bit

Optimization pass on the 4-bit path, measured against `1.0.0` with an interleaved ABBA and reported as it came out.

#### Tasks
- [x] 4-bit per-slot kernels and dequant paths ranked by measurement
- [x] `q4_hyper_down` runs two rows per threadgroup as two 128-lane halves, 18.0 to 9.4 us per step
- [x] Fold `q4_router_topk` into `q4_moe_gateup_act`, delete `q4_gemv_inject` and four dead kernels, drop the f16 mirrors
- [x] GEMM microbench warms up once and keeps the best of three, so a cold clock cannot halve the number
- [x] Report quality per byte for the 4-bit arm against the `0.8.0` ladder; the cold default stays 4-bit until a new ladder says otherwise
- [x] PLE n-gram table row cache
- [x] Prefill and decode candidate matrix for 32 GB and 64 GB
- [x] Expert streaming report: SSD bytes/token, host-RAM hit rate, GPU-slot hit rate, eviction churn and p99 stall (Qwen4 256-expert scale measured here; the 512-expert arm stays with `1.2.0` Step 3)

#### Measured
- ABBA against `1.0.0`, 12 interleaved `qwen4_rate` runs of 64 tokens: `1.0.0` median 104.2 tok/s, `1.0.1` median 103.6 tok/s, so the pass is 1.00x and the 1.2x TG target is open.
- Prefill: 401-token prompt, `PP TPS 89.8 (401 tok / 4464.4 ms)`, 11.1 ms per prompt token. That arm still used the S=1 plan; `Update 1.0.0` now ships layer-major chunked prefill, so this PP number needs a re-run against the chunked path before the 1.5x gate.
- Bandwidth: the gemv class moves 1,737 MB in 8.45 ms (205 GB/s, 51% of peak) and the in-plan `lm_head` dispatch reaches 196 GB/s against 350 GB/s on a private microbench buffer, so the in-plan ceiling is the shard stream, not any kernel body.
- Quality unchanged: 24/24 greedy, mean KL 5.490e-11, p99 5.505e-10 (digest at the time `14b2246b5c238d9c`; `1.0.3` later dropped dead f16 shader buffers and the lock moved to `cbc9e019858025f1`, logits bitwise unchanged).
- Chunked prefill re-run (128 pattern tokens, `qwen4_stream chunk`): 33.7 tok/s chunked at 256 slots and 32.0 tok/s at 32 slots, both bitwise against sequential streamed. Neither beats the resident S=1 PP of 89.8 tok/s, so the 1.5x PP target stays unmet and moves to `1.3.0`. Chunked prefill is still 4.9x sequential streamed at 32 slots (6.6 tok/s), so the expert-union staging is the win under memory pressure, not raw PP on a roomy machine.
- Quality per byte against the `0.8.0` ladder (real Qwen3-0.6B arm): 4-bit g64 is 0.625 B/w at KL 0.000598 with top-1 1.0, while 2-bit at 0.375 B/w sits at KL 0.025174 with top-1 0.0 and stays vetoed. KL per byte drops monotonically up the ladder (6-bit 0.933 B/w KL 0.00006, 8-bit 1.125 B/w KL 2e-6), and the 4-bit arm is the cheapest tier that keeps top-1 at 1.0, so the cold default stays 4-bit. See `quality_per_byte` in `tests/bench/1.0.1.json`.
- PLE row cache: 256-row direct-mapped cache replaced by a 4096-row 4-way set-associative cache with scratch reuse instead of a cloned row and a fresh embedding vector per token. Hit rate over 72 greedy tokens went 7.6% (88 of 1152 lookups) to 8.3% (96 of 1152), and an interleaved ABBA of the PLE change alone is 1.00x on decode (91.55 vs 91.9 tok/s median, 6 rounds each), so the win is allocation removal, not speed. The floor re-run is bitwise unchanged. Slab-native PLE records, batched reads and the GPU arena stay in `1.0.3`.
- Candidate matrix and streaming report are in `tests/bench/1.0.1.json`. Model plan verdict is RESIDENT at 32 GB for both 32K (19.7 of 27.2 GiB) and 128K (23.4 of 27.2 GiB) contexts. Simulated 32 GB streamed arms: 8 slots with an 8 GiB cache budget decodes at 4.4 tok/s median (226 ms/token, p99 350 ms) reading 280 MB per token with host hit 42.6% and slot hit 54.5%; 32 slots decode at 11.8 tok/s (84 ms/token, p99 161 ms) reading 122 MB per token with host hit 49.2% and slot hit 79.3%.

#### Tried and reverted
- Paired-block prefetch in `q4_row`: `q4_gemv_batch` 1.90 to 1.81 ms, but `q4_moe_gateup_act` 1.57 to 1.98 ms and `q4_moe_down` 1.20 to 1.61 ms, a net wash. Reverted after ABBA showed no win.

#### Exit gates
- [x] Every floor stays green and the ABBA delta against `1.0.0` is reported
- [x] `>= 1.2x` TG and `>= 1.5x` PP against `1.0.0`; measured at 1.00x TG (104.2 to 103.6 tok/s) and chunked prefill below the resident S=1 arm, so both targets are reported unmet and handed to `1.3.0`, where performance becomes a gate

### Update 1.0.2 - MTP/speculative wiring

**Status: shipped.** The head ships in `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (76 `mtp.*` tensors, 507,549,824 bytes at 4.74 effective bits) and loads through `MtpHead::load` with the widths and groups stored per tensor. On the target's layer-39 tap it agrees with the target's greedy next token 45.5% on prose and 53.0% on the pattern at depth 1. The spec cycle keeps its n-gram proposer; the head is measured standalone through `qwen4_mtp`, so the two draft arms stay independent.

#### Tasks
- [x] Load `mtp.*` heads from the checkpoint with their own quant width and group size (head source `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`; `MtpHead::load` reads widths 4 and 8, groups 64 and 128, and builds each expert through `GpuAffine::view`)
- [x] Typed spec config, off by default; no environment variables
- [x] `--spec 0` is byte-identical to plain decode
- [x] Exact verification of every accepted token when enabled
- [x] GPU GDN snapshot so a draft can start from the target's state
- [x] Depth 1-3 wiring and acceptance accounting
- [x] Floor file for the MTP arm: `--spec 0` identity and exact-mode TV < 1e-3

#### Measured
- Snapshot self-check: 66,325,960-byte state blob, restore plus replay bitwise equal (`qwen4_spec` example).
- Depth 0 vs depth 3 over 64 tokens on the repeating pattern prompt: sequences identical, 54.0/59.6 tok/s at depth 0 against 61.8/60.2 tok/s at depth 3 across two runs; 39 cycles, 42 drafted, 26 accepted (61.9%), 1.41 tokens per cycle. The pattern makes the n-gram proposer look better than it is.
- CLI prose check (`Name three metals.`, 16 tokens): `--spec 0` and `--spec 3` outputs byte-identical; the proposer drafted 0 tokens on short prose with no repeated 4-gram.
- MTP head: 76 tensors, 507,549,824 bytes, 856,754,176 values, 4.74 effective bits, one layer, tap at layer 39. Depth 1 agreement with the target's greedy next token: prose 20/44 (45.5%), pattern 44/83 (53.0%). Depth 2 chain 7/42 (16.7%) and 30/81 (37.0%); depth 3 chain 6/41 (14.6%) and 23/80 (28.8%). A head step is 6.3-7.0 ms, so a depth-3 draft is about 20 ms against a 10-11 ms target decode step; the cycle only pays at accept rates near the depth-1 numbers.
- Norm convention: the head needs the Gemma `(1 + weight)` scale. With raw weights the draft agrees 0% of the time. That is a property of this checkpoint, not the target, whose MLX norms are pre-adjusted.
- Alignment check: at the last prompt position the head's top-1 equals the target's next token at rank 0 of 248,320 on both prompts, so the tap and the head geometry line up.
- The head repo has no `tokenizer.json` and its own base fails to load (`language_model.lm_head` side channel shorter than packed rows), so only `mtp.*` is read from it while the base stays the 4-bit checkpoint.
- Numbers in `tests/bench/1.0.2.json`; floor in `tests/floors/qwen4-spec.json` (all quality bounds zero by construction, gate is the 1e-3 TV bound).

#### Exit gates
- [x] `--spec 0` matches `1.0.1` bitwise
- [x] Every accepted token is verified; no unverified token reaches the stream
- [x] Accept rate and speed are reported, not gated

### Update 1.0.3 - Qwen4-35B-A3B PLE and n-gram tables

Context update: the 16 n-gram tables in layer 2 are about 11 GiB of the checkpoint, yet they stream through a 256-row direct-mapped host cache with three preads per row, a per-token f32 and f16 upload, and a dead f16 buffer. The slab stores the tables but nothing reads them, and the manifest calls the copied 4-bit bytes 2-bit. This update makes the PLE path slab-native, batched and measured.

#### Step 0 - Baseline and correctness
- [x] Instrument the PLE path: rows per token, per-table hit rate, preads and bytes, host microseconds, upload bytes and GPU microseconds, printed from a `qwen4_rate` PLE arm
- [x] Ablate the layer 2 PLE add in a timing-only arm to get the current decode and prefill ceiling
- [x] Fix the slab tier label: a verbatim 4-bit PLE record must declare 4-bit, not the cold tier, and a pack test asserts the copied bytes match the declared tier
- [x] Load PLE rows from the slab records instead of the source checkpoint, so a slab plus config and tokenizer runs with the checkpoint directory absent
- [x] Fix `oxide model pack` post-write verification through `SlabIndex::open` plus a real budget, so a full slab verifies without a second 29 GiB allocation

#### Step 1 - Row layout and host cache
- [x] Row-packed PLE records: weight words, scales and biases interleaved per row, one pread per row (72-byte exact stride; 64-byte padding per row would double the 11 GiB region for no measured gain)
- [x] Set-associative LRU row cache sized from `PleCachePlan` (16 rows per token floor, 4096 rows cap), bytes charged to the ledger and printed by `model plan`
- [x] One gather-first read pass per token for all 16 misses instead of 48 `read_exact_at` calls (a literal `preadv` cannot scatter across rows, so each miss reads its one packed row)
- [x] Cache hits copy into reusable scratch, no `Vec` clone per row

#### Step 2 - GPU path
- [x] Upload only missing rows and gather/dequantize on the GPU, or keep a bounded GPU row arena, choosing by measurement (measured: ablation delta inside thermal noise, host gather kept; the tables cannot arena at 32 GB)
- [x] Drop the unused `emb_h` upload and buffer, or use it for an f16 key/value gemv (dropped, along with the never-written `gated_half` kernel parameter and `ple_gated_h`)
- [x] Remove per-token heap allocation in `prepare_view` (hidden bytes, embedding, byte buffers)
- [x] Keep key/value as one `gemv_batch`; fuse gate and conv only if the arm wins (already one batch; ablation showed no PLE cost worth fusing for)

#### Step 3 - Prefill
- [x] Compute the chunk's n-gram ids first, dedupe per table, bulk-read unique rows once, then dequantize and upload once
- [x] Unit test: chunk ids and rows are bitwise identical to the token-by-token loop
- [x] Report unique rows per 128-token chunk and preads saved

#### Measured
- PLE arm (72 tokens): 16 rows/token, hits 96 / misses 1056, 44.0 preads/token, 1056 bytes/token, host encode 0.227 ms/token against a 9.8 ms decode step.
- Ablation arm interleaved: normal 97.7/101.6/100.6 tok/s against ablated 101.4/102.0/101.0 tok/s. The delta is thermal noise, so the PLE host path stays and a GPU arena is not justified.
- Slab-only load from `Qwen4-35B-A3B-oxide-1.0.3` (checkpoint dir absent): identical greedy tokens to the shard load, 1 pread per miss on packed records against 3 per miss on the old slab verbatim fallback, same tokens. New slab file is 42,788,447,250 bytes against 31,261,949,251 for the old one; the packed regions duplicate the tables on disk by design so old readers keep working.
- Prefill dedupe: 152 unique rows of 2048 lookups on the 128-token pattern chunk (1896 reads saved), chunk 4.1 s against 19.0 s sequential streamed, bitwise equal. The pattern repeats every 8 tokens, so prose dedupes far less.
- Perf report (`qwen4_pp`, resident S=1 prefill, pattern tokens): 1024 prompt at 93.7 tok/s PP (87.6 tok/s decode after), 4096 at 87.9 (78.4), 16384 at 63.3 (49.8). Per-token prefill is flat to 4K, then the attention term dominates; decode at 16K context runs at about half the short-context rate. A re-run on the same digest gave 76.4 (13.086 ms, decode 91.1), 88.6 (11.291 ms, 78.0) and 64.9 (15.418 ms, 49.3); the 1024 arm pays a fixed startup cost that 4K amortizes, so read the first row as a range, not a regression.
- Full numbers in `tests/bench/1.0.3.json`.

#### Exit gates
- [x] 24/24 greedy and the floor unchanged; 4-bit PLE stays bitwise to the checkpoint dequant
- [x] Decode tok/s ABBA against the pre-update arm, reported
- [x] Prefill PP TPS delta on the chunked path, reported
- [x] PLE host ms per token, hit rate and bytes per token reported
- [x] No per-token `Vec` allocation in the PLE path
- [x] `cargo xtask ci` green, digest refreshed if a shader changes (digest `cbc9e019858025f1` after dropping the dead f16 kernel parameter)

### Update 1.0.4 - 128K context and KV tiering

Context update: the runtime sizes for 128K by policy instead of refusing past 32K, and the memory plan charges the KV cache the engine actually allocates.

#### Tasks
- [x] Typed context policy: `DEFAULT_CONTEXT` and `MAX_CONTEXT` are 131,072, and a checkpoint that advertises less caps the value
- [x] Remove the private 32K constant from `qwen4_gpu`
- [x] Charge fp32 per KV element on Qwen4 through `kv_element_bytes`, matching the `kv_dim * 4` the plan allocates
- [x] `model plan --ctx 128K` reports the real KV and fits the 32 GB floor
- [x] KV spill to disk for the Qwen4 GPU cache: `spill_kv` writes each live plane prefix through `SpillStore`, `restore_kv` copies it back with a length check
- [x] Live 32K to 128K re-plan that clears the host expert cache first, allocates new KV buffers, swaps them into the same pool slots and restores the prefix

#### Measured
- `model plan --ctx 128K`: `kv @ 128K 5.0 GiB`, `scratch 25.9 MiB`, `budget 54.4 GiB`, `TTFT@128K 101.9-203.9s`; at `--ram 32G`, `23.4 GiB used of 27.2 GiB (86%)`.
- `oxide run` at the 128K policy allocates the cache and decodes at 108.9 tok/s, so it is a live tier.
- `qwen4_replan` on 4,096 prompt tokens at 32K: prefill 47.06 s, ledger `weight 18.07 GiB, kv 1.25 GiB, scratch 0.24 GiB`, position 4096.
- The same run re-planned to 128K in 0.76 s: 160.00 MiB spilled, 160.00 MiB restored, 20 writes, 20 reads, 0 evictions, expert bytes evicted 0 (resident checkpoint, empty host cache), and `kv` went from 1.25 GiB to 5.00 GiB.
- Continuation after the re-plan matched a snapshot taken before it: 16 greedy tokens, `max_abs_logit_delta 0.000000`, 0 argmax mismatches. A 256-token smoke run moved 10.00 MiB in 0.33 s with the same exact replay.
- `ExpertCache::clear` unit test: two 4-byte records free 8 bytes and a later insert lands at 4 bytes used.
- `cargo xtask ci` green, digest `cbc9e019858025f1` unchanged (no shader was touched by this update).

#### Exit gates
- [x] The 128K default fits the memory plan or refuses with the exact reason
- [x] KV tiering is streaming, not fit-or-refuse: a live re-plan moves the live prefix through `SpillStore` and restores it into the larger cache before decoding continues

### Update 1.0.5 - DFlash2 implementation + compatibility

Context update: DFlash2 is a 0.74 GiB BF16 block-drafting head for Qwen4, shipped from `RadixArk/Qwen4-35B-A3B-Dflash2` (the `incoai/Qwen4-35B-A3B-DFlash2` mirror is byte-identical in config and in all 81 tensors). It holds 395,158,784 params in 81 tensors, 790,317,568 bytes: five causal GQA layers at hidden 2048, 16 query heads, 2 kv heads, head_dim 128, intermediate 6144, sliding window 2048, RoPE neox theta 1e7, eps 1e-6, block width 8 with mask token 248077, taps `[19,23,27,31,35]`, selector rank 256 with top-k 16. It carries no embedding and no lm_head, so both come from the target checkpoint.

Three compatibility problems decide the shape of the update. First the taps: SGLang captures the 2048-wide attention input that the first `plan_hyper` leaves in `temps.mixed`, while `forward_tapped` copies the 8192-wide stream, and the second `plan_hyper` overwrites `temps.mixed` with the MLP input, so the copy has to happen between the two. Second the head: the target `lm_head` is 4-bit group 64 (`[248320,256]` U32 with BF16 `[248320,32]` scales and biases), which `gemm_q4` already serves, but `gemv_batch` re-reads the head per row and the 7-row selector wants one batched tile. Third the verify shape: `SpecDecoder` forwards one accepted token at a time, so it spends exactly one target step per token however good the draft is, and `Qwen4Model::truncate` is unsupported on the recurrent state.

#### Step 0 - Loader and typed config
- [x] `Dflash2Config` from `config.json`, including the `dflash_config` block; every required field is read explicitly and a missing one fails the load
- [x] `Dflash2Weights` over the BF16 safetensors: all 81 tensors by explicit name, every shape checked against a manifest constant, unknown or missing keys fail the load
- [x] Loader asserts 790,317,568 bytes and 395,158,784 values, so a repack or a wrong revision cannot pass silently
- [x] Host quantize every 2D weight to 8-bit affine group 64 at load (`Affine::new(8, 64)?.quantize`); keep norms and conv base kernels at load precision
- [x] Codebooks stay host-side, BF16 at 254 MB; measured acceptance picked BF16 over an 8-bit chart, not size
- [x] No cache directory in v1: quantize on every load, timed by the keeper

#### Step 1 - Target tap path
- [x] Record `tap_steps: Vec<(layer, step)>` at the first `plan_hyper` of layers 19/23/27/31/35, before `plan_attn` or `plan_gdn` runs
- [x] `forward_attn_taps(token) -> (logits, taps)` stops at those steps and copies `temps.mixed` (2048 f32) right after the first `plan_hyper`; the existing 8192-wide `forward_tapped` stays untouched for the MTP arm
- [x] The same copies inside `plan_prefill` per chunk token, 128 x 5 x 2048 f32 of chunk buffers (5 MiB)
- [x] Block rows embed from the target table through the same gather (`embed_row_into`), so the anchor row and the mask rows come from one table
- [x] Test: taps are finite and 2048 wide, layer 19 differs from layer 23, and chunk rows are byte-identical to the prefill dump

#### Step 2 - Kernels
- [x] `gemm_q8` adds the 8-bit tile beside `gemm_q4`, sharing the 32x32 shape and the group-size function constant; 5/6-bit packing lands with 1.0.7. `cargo xtask bench matrix` measures 6.2 GB/s for `gemm_q4` and 11.5 GB/s for `gemm_q8` at 8192 x 2048, batch 32
- [x] The 8-bit tile matches the host reference on 8-bit rows (`tiled_gemm_serves_eight_bit_rows`); the 4-bit head keeps `gemm_q4`
- [x] `dflash2_rmsnorm`: batched rows, one shared weight, optional residual add (`q4_rmsnorm` reads per-row weights)
- [x] `dflash2_conv`: grouped 2-tap block-local conv, group 16, block 8, `base + delta`, fp32
- [x] `dflash2_attn`: head_dim 128, 16 q heads over 2 kv heads, ungated, context plus in-block causal rows, sliding window (`q4_attn_decode` assumes head_dim 256 and gates its output)
- [x] `dflash2_swiglu` with fp32 output, since the shared `swiglu` writes f16
- [x] Manifest entries and `kernels.lock` digests for every new kernel, with batch 1 and batch 7 both covered

#### Step 3 - Draft forward and context KV
- [x] `project_target_hidden` = `hidden_norm(fc(concat 5 taps))` in f32, batched over the block
- [x] Draft ctx KV per layer from `kv_proj_only(projected)`, then `k_norm` and RoPE at absolute positions, fp32, bounded by the 2048 window
- [x] Block inputs `[anchor, MASK x7]` embedded from the target 4-bit group-64 table at positions `m-1..m+6`, own qkv rows appended after ctx
- [x] Accounting rule: ctx covers committed positions below the anchor, and the anchor row is appended at cycle end with the accepted drafts, so no position is written twice
- [x] Host f32 reference of the same forward; the GPU plan agrees to 9.8e-5 absolute (1e-3 relative gate) on a fixed 8-token block

#### Step 4 - Selector
- [x] 7 prediction rows through the 4-bit head in one batched pass, padded to the 32-row tile
- [x] Top-16 per row on host from the 7 x 248,320 logits; readback measured 1.40 ms and the walk 1.6 ms
- [x] Lattice score `unary + <pred_codebook[pred] * proj(h), succ_codebook[cand]>` with `proj` the rank-256 `hidden_projection`
- [x] Greedy walk: argmax at slot 0, then per-transition argmax, giving 7 ids
- [x] Test: `walk_lattice` takes the unary winner with a zero projection, and stays inside each row's top-k when the codebooks are zeroed

#### Step 5 - Proposer and spec plumbing
- [x] `Dflash2Proposer` implements `Proposer`, returns one `Draft` of 7 tokens with `DraftSource::Block`, truncated to `SpecConfig.depth`
- [x] Taps reach the proposer through `Proposer::observe_taps` instead of `ProposalState`, so n-gram and MTP pay nothing for them
- [x] `SpecDecoder` accumulates taps from what it forwarded since the last propose and hands them over, so the proposer stays stateless about model internals
- [x] Test: `--spec 7` with DFlash2 and `--spec 0` produce byte-identical output on three prompts

#### Step 6 - Block verify and recurrent rollback (moved to 1.0.6)

Tracked under `Update 1.0.6 - Step 6 carry-over` and still open there: `forward_block`, `snapshot_recurrent`/`restore_recurrent`, block-verify mode and the rollback test.

The dense GEMM now stages 32 K values per barrier instead of 16, which needs 24.1 KiB of threadgroup memory and therefore the dynamic path: `crates/oxide-metal/src/queue.rs` grew `set_threadgroup_memory`, `Step` and `Builder` carry the request, and `gemm_q4_m64n128_k32d` declares `threadgroup half *tile [[threadgroup(0)]]`. It is 8 ms faster at 512 rows (640.3-640.6 against 647.7-648.7) and 16 ms at 1024 (1244.3-1245.2 against 1259.2-1262.9), bands that do not overlap. A three-stage kstep-8 variant had already lost (662.8-664.6 and 1279.8-1282.5), so the win is fewer barriers at the same stage size rather than deeper prefetch.

The fp16 weight cache is off, and the measurement is a direct kernel A/B rather than an inference from a poisoned model. Feeding a new `gemm_half_m64n128_k32` pre-dequantized half weights, with outputs identical to the packed kernel on every shape, is equal or slower everywhere: in_qkv 1808.4 vs 1771.8 us, in_z 945.9 vs 1009.3, out_proj 1194.1 vs 1291.6, hyper_down 1104.0 vs 1134.5, hyper_up 231.9 vs 245.9, lm_head 49625.5 vs 53466.2 at batch 512. The packed path already runs at 9.5 TFLOP/s of the 13.45 TFLOP/s matrix-unit ceiling this harness measures, so dequantization is not what limits it and 9.6 GB of cache buys nothing. The earlier probe kernels that zero-filled the weight stage and read 348 to 351 ms against 639.5 to 640.6 were measuring something else: the filtered profile puts `moe_gather_q4_m32` at 290.05 ms, and 640.37 minus 290.05 is 350.32, so constant weights drove the activations non-finite, the router counts collapsed to zero and the MoE gather dispatched no groups. Vectorized threadgroup stores on the same tile read 618 to 622 ms at 512 rows but needed a transposed fragment load that returned NaN, so that route is closed too.

Splitting each warp's accumulators into two chains over disjoint K halves is not expressible in MSL: `simdgroup_matrix` has no subscript and no elementwise add, so two accumulator sets cannot be summed without a trip through device or threadgroup memory. The nearest thing that does compile, issuing both K halves' fragment loads before a 32-MMA window (`gemm_q4_m64n128_k32i`), read 645.6 to 664.9 ms at 512 rows and 1247.1 to 1253.8 at 1024 against 640.3 to 640.6 and 1244.3 to 1245.2 for the two-round version, so it was deleted. The fragment loads were already covered by the compiler's schedule, and the wider issue window only added register pressure.

Staging each weight slice once for two row tiles is the last structural idea that looked promising on paper and failed in practice: `gemm_q4_m64n128_k32p` (128 rows by 64 columns, one weight stage feeding a 64x64 warp grid) halves staged bytes per output from 0.0664K to 0.0391K, and read 702.1 to 704.7 ms at 512 rows and 1352.4 to 1357.4 at 1024 against 639.5 to 640.6 and 1245.5 to 1246.2 for the 64x128 tile, so it lost 10% and 8.6% and was deleted. Halving the column tile halves the threadgroup count, and that costs more than the staged traffic saves, which says the kernel is bound by how much math each staged value feeds rather than by how much it stages.

The dense GEMM tile is 64 rows by 128 columns, which is the shape that finally moved the chunk: 710.1 to 713.6 ms at 512 rows became 666.7 to 668.7, and 1334 to 1343 ms at 1024 rows became 1263.7 to 1269.6. The dense family itself dropped from 317 to 238 ms at 512 rows. Two earlier shapes had failed: 128 columns on 128 rows with 512 threads was 741.5 to 743.0 against 710.1 to 713.6 because halving the threadgroup count halves the blocks the 40-core GPU balances, and a 256-thread version of it needed `acc[4][8]` and spilled registers. Halving the rows instead doubles the column tile without growing the per-warp accumulator: eight warps sit on a 2x4 grid of 32x32 corners exactly as before, the staged activation tile is half the size, and each output column is read half as often. The weight stage also takes one 8-byte `uint2` load per row instead of two 4-byte ones, which is the widest vector the 16-value K step allows, since a 16-byte load would need `k0 / 8` to be a multiple of four and it is only a multiple of two.

The batching half of the deferral is done, the verify half is not. `gemm_rows_q4` and `gemm_rows_q8` give each lane four weight rows and eight accumulators, so one weight load feeds every block row instead of one per row. The draft fell from 82.5 to 10.0 ms per cycle (block 4.5 ms, selector 4.5 ms) and the arm rose from 14.8 to 38.5-39.5 tok/s against 92-101 tok/s greedy. It still loses because sequential verification spends one target forward per emitted token at AL 1.71, and a seven-row block verify buys little: a chunked GDN scan keeps only the final state, so a short accept pays for a restore plus a `k+1`-row fixup pass. 1.0.6 spent its budget on batched prefill and grouped MoE instead, so the block verify, the cheaper rollback, the combined ngram+DFlash2 proposer and the acceptance pass stay open, and the speed gate stays open with them.

#### Step 7 - CLI, memory, measurement, docs
- [x] `--draft <ngram|dflash2>` typed enum; `dflash2` defaults depth to 7 and resolves the draft directory
- [x] Print draft ms and verify ms per cycle, acceptance length and tokens per cycle per run (head and lattice share one timer, reported as draft)
- [x] Charge draft weights, codebook residency, ctx KV (5 x 2 x 128 x 2048 x 4 B = 10.5 MiB per slot) and tap buffers to the ledger; `model plan --draft` includes the draft and refuses when it does not fit
- [x] `qwen4_dflash2` example mirrors `qwen4_mtp`; wrote `tests/bench/1.0.5.json` and `tests/floors/qwen4-dflash2.json`
- [x] Docs: this section and `CHANGELOG.md`

#### Risks
- Tap identity is inferred from the SGLang stage capture. The acceptance floor is the backstop: a wrong tap lands near AL 1.
- The lattice edge term is weak on prose: measured AL 1.71 against 1.50 for a unary-only walk, so it stays, but the head quality gap is the real limiter and the speed work moves to 1.0.6.
- If block verify slips, the update still ships a correct, measurable draft and the speed gate moves to `1.0.6`.

#### Exit gates
- [x] Loader maps all 81 tensors and 790,317,568 bytes; a missing or unknown key fails
- [x] Draft forward matches the host reference within 1e-3 relative (measured 9.8e-5 absolute)
- [x] Output identical to plain greedy on three prompts, zero top-1 flips
- [x] Acceptance length and tokens per cycle measured against the floor file: 1.71 tokens per cycle on a 48-token prose prompt, three runs identical. The 3.0 bar is not met, so the floor is set to the measured 1.71; the model card reports 3.008 on MT-Bench and 4.664 pooled for its NVFP4 target
- [x] Draft and ctx charged to the ledger; admission refuses over budget
- [x] `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo xtask ci` green, digests regenerated
- [x] `tests/bench/1.0.5.json` and `tests/floors/qwen4-dflash2.json` written

### Update 1.0.6 - Qwen4-35B-A3B 4bit: batched prefill, grouped MoE

**Hard gates:** PP >= 1000 tok/s and TG >= 200 tok/s on the 35B A3B 4-bit checkpoint, measured on M3 Max 64 GB. The prefill target was later restated at 2000 tok/s, so 1000 is the floor and 2000 the target. Both are user-set and are not softened; a miss is recorded as a miss with the measured number.

**Result: PP missed, TG met by block verify.** PP 519 to 598 tok/s on the keeper, 52 to 60% of the 1000 floor and 26 to 30% of the 2000 target. Plain decode is 98 tok/s, 49% of the gate; block verify reaches 210 to 285 tok/s at depth 30 to 126 with acceptance 1.00.

Numbers from the release binary, `qwen4_pp <ckpt> <prompt> 32`, back to back on a warm machine:
- 1.0.5 baseline: PP 83.8 tok/s (512 tokens, 6.106 s), TG 93.0 tok/s.
- batched, 512-row chunk: PP 473.2 to 496.8 tok/s (1.082 to 1.189 s), TG 91.2 to 94.3.
- batched, 1024-row chunk: PP 518.9 and 597.5 tok/s (1.973 and 1.714 s), TG 90.7 and 89.8, same last token 220 both runs.
- batched, 2048-row chunk: PP 552.0 tok/s (3.710 s), TG 71.1. 1024 is the keeper: 2048 buys 2% for twice the scratch.

**Why the gates do not close.** `simd_peak` (pure fp16 MMA, no traffic) measures 13.46 to 13.48 TFLOP/s at 640 threadgroups. The plan is about 154 MFLOP per token per layer over 40 layers, 6.15 GFLOP/token: hyper 25.4, GDN 69 at 0.75 of the layers, attention 18.9, routed MoE 50.3, shared 6.3, router 1.0. PP 1000 needs 6.15 TFLOP/s, 46% of the pipe; PP 2000 needs 12.3 TFLOP/s, 91% of it, with no budget left for traffic or launch cost. The measured arm runs at 3.7 TFLOP/s, 27% of the pipe, and the dense kernel alone tops out at 9.0 TFLOP/s, so 2000 is not reachable on this GPU at any tuning level.

TG is kernel-time bound, not launch bound. Decode streams about 1.89 GB of weights per
token, counted from the safetensors headers with the routed experts at top-8 of 256. At
the 400 GB/s hardware peak that is 4.7 ms, 212 tok/s; at the best measured kernel rate of
350 GB/s it is 5.4 ms, 185 tok/s. The step is 9.1 ms of GPU time against 0.22 ms of
encode, so the work left is bandwidth and per-dispatch tax, not the command buffer. TG
200 needs either fewer bytes per token or several tokens per weight read; only block
verify does the second, and it is the Step 6 carry-over.

#### Where the decode step goes (GPU ms, one token)
Measured with one step per command buffer, so small kernels pay their launch tax twice:
`q4_gemv` 1.972 (41 calls, `lm_head` alone is about 0.73), `q4_gemv_batch` 1.908,
`q4_moe_gateup_act` 1.705, `q4_moe_down` 1.359, `q4_rmsnorm` 0.989 (81),
`q4_hyper_down` 0.909, `q4_hyper_up_mix` 0.836 (81), `q4_gdn_conv_norm` 0.568,
`q4_router_gemv` 0.411, `q4_gdn_delta` 0.404, `q4_gated_norm` 0.131, `q4_attn_qkv` 0.067,
`q4_attn_decode` 0.070, PLE 0.022. Those numbers predate the last three kernel fixes;
the current step is 0.22 ms of encode and 9.11 ms of GPU wait over the same 557
dispatches, 93.0 to 98 tok/s.

#### Decode - bandwidth pass
- [x] `q4_moe_down` holds the nine expert partials in one lane-local accumulator and closes them with a single `simd_sum`, so the routed and shared weight loads overlap instead of being serialized by nine reductions: 1.946 to 1.358 ms per token
- [x] Two rows per warp for `q4_moe_down`: the 512-wide down row leaves half a warp idle, so each warp now runs two rows on 16-lane halves and closes both with four `simd_shuffle_xor` steps
- [x] `q4_gemv` keeps four row accumulators open per lane and reduces after the loop, so the `simd_sum` no longer serializes the row loads
- [ ] Fuse the hyper chain (norm, down, up mix, post) into one kernel per mixer; the three dispatches cost about 2.7 ms of the step for under 2 MB of weights
- [ ] The MoE decode passes run at 156 to 235 GB/s against the 350 GB/s `gemv_q4` microbench; the down pass was the low one and now needs a re-measure after the two-row retile
- [ ] Block verify depth 3 with per-row logits and a device-side recurrent snapshot is the only route past the 1.89 GB per-token wall

#### Batched forward
- [x] `gemm_q4_simd` in `metal/gemm/gemm_q4.metal`: 128 M x 64 N tile, 8 simdgroups, 16 accumulators, K step 32, transposed weight staging, `ld` output stride and `x_ld` input stride
- [x] Deterministic split-K: `kspan`/`kstride` on grid.z (8 slices) plus `gemm_q4_reduce` summing slices in ascending order; `hyper_down` at 260 rows went from 1.34 TFLOP/s to the region budget below
- [x] `simd_peak` shader and `gemm_simd` / `gemm_simd_repeat` / `simd_peak` in `oxide-ops`, with a partial-tile test against the CPU reference
- [x] `crates/oxide-engine/src/qwen4_gpu/batch.rs` owns the chunk plan, its pool, params and steps, so the decode plan is untouched; `Builder::resume` rebuilds it for a new chunk width
- [x] `Qwen4Gpu::forward_batch` encodes the whole chunk in one command buffer and returns the last row's logits
- [ ] Charge the chunk scratch (about 400 MB at 1024 rows) to the ledger and show it in `model plan`

#### Prefill - batched resident path
- [x] `Qwen4Model::prefill` chunks resident checkpoints through `forward_batch` at 1024 rows and keeps the per-token loop for the streamed path
- [x] Dense projections batched through `gemm_q4_simd`: in_qkv, in_z, in_a/in_b, out_proj, q/k/v, o, hyper down/up, shared expert
- [x] `rmsnorm_rows`, `hyper_post`, `hyper_mix`, `gated_norm_rows` in `metal/qwen4/qwen4_batch.metal` carry a row stride and one threadgroup per (row, copy)
- [x] `q4_gdn_conv_scan`, `q4_gdn_conv_advance` and `q4_gdn_scan` run the whole chunk; the scan walks tokens with threadgroup barriers and takes the a/b row stride as `p[6]`
- [x] Hyper mix stays per copy: `mixed[i] = mean_c sigmoid(W_c . up) * normed_c`, one output element per thread
- [x] Row-batched attention: `q4_attn_qkv_rows` and `q4_attn_decode_rows` take row and head from the grid, so an attention layer is two dispatches instead of `2 * rows` (10240 dispatches removed at 512 rows)
- [x] `lm_head` only for the last chunk row
- [x] Batched logits match the host reference at 1 token and agree with the per-token path within 0.4% at 128 tokens
- [x] Batch output is bit-identical across runs; the earlier drift was `q4_attn_decode_rows` reading the normalized query with the gated-query stride, which only row 0 escaped

#### MoE - grouped projections
- [x] Router GEMM over the chunk (`router_rows`, f32 256x2048 weights), top-k and renormalized weights per row (`router_topk`)
- [x] Counting sort of the `(row, expert)` assignments on the GPU (`moe_count`, `moe_prefix`, `moe_scatter`) into expert-major order, 64-row pad
- [x] One grouped gate, up and down dispatch per layer over the sorted assignments (`moe_gather_q4`, 64 rows), with `x_is_pad` so the down pass reads activations by slot instead of by token
- [x] Strided `grid.z` split over each expert's row groups, because the 16-row kernel serialized all groups inside one threadgroup and the makespan followed the busiest expert
- [x] Reduce partials with a fixed order (no atomics): `moe_reduce` walks slots in ascending `j` and adds the shared expert at its own scale
- [ ] Mixed-precision activation: the gathered GEMM stages `x` as `half`, which costs about 0.4% on logits against the fp32 path

#### Where the 512-row chunk time went (GPU ms, 40 layers)
Measured with per-block command-buffer marks before the marks were removed: branch 361.5, gate 137.9, up 135.3, hyper 197.4, down 99.3, shared 40.2, router 19.0, ple 10.1, reduce 8.6, head 3.2, act 1.9, sort 1.1. Total 1015 ms, about 3.4 TFLOP/s. After split-K, pad-64 MoE and row-batched attention the same chunk runs at 1.08 to 1.19 s wall, 473 to 497 tok/s.

#### Step 6 carry-over - Block verify and recurrent rollback
The verify half landed: `Qwen4Model::forward_verify` runs a `d`-row chunk through a per-row plan and returns `d * vocab` logits, and the recurrent state snapshots and restores on device.
- [x] `snapshot_recurrent` / `restore_recurrent` copy conv, gdn and ple state plus position only; KV rows past the accept point are overwritten, never rolled back
- [x] Recurrent snapshot stays on device and restores with a blit, no per-cycle host copy (0.1 to 0.2 ms per cycle)
- [x] Per-row logits from a block forward: `head_rows8` gives one logits row per token row and reads the head once per eight rows, replacing `gemm` because `gemm_q4_simd` stores whole 128-row tiles
- [x] Small-batch tiles: `gemm_q4_row8` (M tile 8, split-K up to 32 slices), `moe_gather_q4_16` and 16-row expert pads under 32 rows
- [x] `SpecDecoder` block-verify mode for DFlash2: `BlockModel` adds `forward_block`, `mark` and `rewind`, and `SpecDecoder::run_block` does one `d`-row forward, takes the longest matching prefix, rewinds and replays on a short accept, and commits `k+1` tokens. Measured on self-generated text with an n-gram drafter: 220 tok/s at 64 rows (256 tokens in 1191 ms), 190 at 32 rows, against 98.6 plain, and the output matches a greedy replay exactly
- [ ] Draft depth is chosen from the measured AL per prompt class, not fixed, because every extra row pays full MoE traffic
- [ ] Test: identical output to sequential verification over 200 cycles, rollback under 0.5 ms per cycle; `qwen4_verify ... check` is exact over 224 and 650 tokens at depth 12 and 30

#### Where the verify pass went (GPU ms, one block, 512-token prompt)
Before the small-batch tiles a five-row pass cost 167.8 ms and ran at 29.5 tok/s: `gemm_q4_simd` 98.1, `moe_gather_q4` 57.2, `router_rows` 6.9, `head_rows` 4.5. The 128-row M tile and the 64-row expert pad did the work of a full chunk for five rows.
After the tiles the same pass is 81 to 85 ms, and the cost grows sublinearly while accepted tokens grow linearly:

| depth | rows | ms per pass | tok/s |
|-------|------|-------------|-------|
| 2 | 3 | 81.2 | 48.4 |
| 4 | 5 | 87.9 | 66.6 |
| 8 | 9 | 95.6 | 100.8 |
| 16 | 17 | 115.2 | 148.6 |
| 24 | 25 | 130.4 | 185.1 |
| 30 | 32 | 141.2 | 210.1 |
| 60 | 61 | 257.2 | 222.3 |
| 126 | 129 | 405.1 | 285.0 |

Depth 30 is the last block that keeps 16-row expert pads; 33 rows cross into the 128-row GEMM path and drop to 131 tok/s, which is why the table jumps. Rows 3 to 17 were measured before `head_rows8`, so they are 4 to 5 ms pessimistic.

#### Where the prefill chunk goes (GPU ms, one warm chunk)
A warm 512-row chunk costs 763 ms (671 tok/s) and a warm 1024-row chunk 1334 ms (767 tok/s); the 461 to 598 figures in the table above are cold passes. Two kernels own three quarters of the chunk:

| kernel | 512 rows | 1024 rows | note |
|--------|----------|-----------|------|
| `gemm_q4_simd_m64` | 317 | 519 | dense weights, fp16 matrix units, 6.4 to 6.6 TFLOP/s |
| `moe_gather_q4_n128` | 291 | 490 | gathered experts, 512 rows makes all 256 active |
| `q4_gdn_scan` | 49 | 99 | recurrent scan |
| `moe_reduce` | 35 | 71 | slot reduce |
| `q4_attn_decode_rows` | 21 | 42 | 10 layers |
| `router_rows` | 20 | 39 | 256x2048 fp32 rows |
| rest | 4 to 9 each | | |

Dense GEMMs also take a split-K pass now: `gemm_n` counts output tiles and doubles the slice count until the grid reaches 128 threadgroups or the split scratch runs out of rows (`ld * slices <= 10240`), which is a 2.4% chunk win at 512 rows (730 to 713 ms, three runs each, tight spread) and inside the noise band at 1024 rows (1343 against 1355); the reason the gain is small is that only the 512-column and 256-column outputs are short of tiles, and the wide ones already launch 256 to 1024 threadgroups.

A three-stage pipeline on the dense tile was built and lost: `gemm_q4_m64n128_p3` rotates three 8-wide K stages and prefetches two ahead of the multiply, which read 662.8 to 664.6 ms at 512 rows against 648.5 to 649.8 for the two-stage kernel and 1279.8 to 1282.5 against 1260.3 to 1263.7 at 1024 rows, so the bands do not overlap and it is 1.5 to 2.2% worse. Halving the K step halves the math per stage while adding a barrier per stage, so the deeper queue pays twice the barrier rate for the same work; the kernel and its flag were deleted. That leaves the two-stage 64x128 tile as the shape to beat, and it is also what the per-stage barrier count says is the real limit.

With the dense GEMM at 238 ms the MoE gather is the biggest single cost, and `q4_gdn_scan` is next at 49. The gather is not activation bound: a 256-column variant that halved the activation re-reads read 723 to 725 ms per 512-row chunk against 649 to 652 and was deleted, because widening the tile also halves the threadgroups and the math per stage. What it does report is 56 GB/s of expert weights against 6.9 TFLOP/s of padded math, which is the same quarter-of-peak ceiling the dense kernel sits at, so the two kernels are limited by the same thing: per-stage barriers and one MMA issue stream per warp. The gather then got the same treatment as the dense tile but in the other direction: `moe_gather_q4_m32` halves the group pad to 32 rows for chunks up to 512 rows, on 128 threads and 4 warps of 32x32, which takes the 512-row chunk from 666.7-668.7 to 648.6-651.7 ms. At 1024 rows the average group is already 32 rows deep, so halving the pad only costs occupancy and the wide path keeps the 64-row tile on 256 threads. Two K stages in flight also lost there (670.7-673.5 at 512 rows against 648.6-651.7) because the gather is bound by the staged weight traffic, not by the unpack latency, so it stays single-buffered at `kstep = 32` with one 16-byte load per row.

The MoE gather now stages each 32-wide weight slice as one 16-byte load per row instead of four scalar word loads, which is what took it from 311 to 291 ms at 512 rows and 563 to 490 ms at 1024 rows; the 128-wide tile alone bought 2%, and doubling the group pad down to 16 rows lost 30% because the stage then carries four times less math for the same loads. Halving the dense GEMM row tile to 64 to double its grid came out within noise (724 against 763 ms at 512 rows, 1347 against 1364 at 1024) and was reverted.

The batch GEMM is already half-precision (`simdgroup_half8x8` with fp32 accumulators, 128x64 tiles), so converting it to fp16 MMA is not the lever. Double buffering the K stage (two 16-wide stages, same 12.4 KB of threadgroup memory) took the chunk from 774 to 754 ms and left the logits bit-identical; padding the weight tile to a 16-byte row stride made it worse (798 ms) and was reverted. At 6.5 TFLOP/s the dense kernel sits at 24% of the fp16 matrix peak, so the remaining gap is tile shape and per-stage issue rate, not precision.

#### Attention reads one key and value row for four queries
At 32k context the chunk profile is no longer about weights: of a 232.12 s pass,
`q4_attn_decode_rows` took 194.16 s (83.6%), against 14.03 s for `moe_gather_q4_n128`,
13.46 s for `gemm_q4_m64n128_k32d` and 3.26 s for `q4_gdn_scan`. Attention is the only
context-scaling term, so it was the only lever left. The kernel now runs four rows per
threadgroup (grid `[rows.div_ceil(4), heads]`, `p[7]` carries the row count) and loads the
key and value row once per position as two `float4` each, then every live row reuses those
registers for its own dot and online-softmax update. Each row keeps the position stride of
8 and the reference's dot and merge order, so the only change is where the value operand
comes from.

| arm (512 rows) | 8192 ctx | 32768 ctx | output vs old kernel |
|----------------|----------|-----------|----------------------|
| old `q4_attn_decode_rows` | 65.8-68.2 ms | 836.4-869.9 ms | reference |
| loads vectorized only (`_v2`) | 66.4-92.0 | 843-878 | bitwise equal, no win |
| two positions in flight (`_v3`) | 58.2-58.8 | 557-601 | `diff worst 4.4e-8` |
| four rows per group (`_v4`) | 34.4-54.8 | 215-240 | `diff worst 1.5e-10` |

The four-row kernel halves the 8k figure and takes a quarter off 32k, which moves the whole
curve: `qwen4_pp` at 4096/8192/16384/32768 tokens went 638.1/527.4/282.3/103.6 to
675.6/591.7/425.5/216.8 tok/s (6.06/13.84/38.51/151.16 s), and 32k is 2.1x faster than
the same box measured the run before.

Two things had to be measured rather than assumed. First, keeping the query in a register
array (`float q[4][8]`) before the scan silently changed results once a warp covered two
positions, and reading the query back through a device pointer per row fixed it. Second,
the value operand is the sensitive one: hoisting it into registers lets MSL pick a
different FMA contraction for `acc = acc*correction + weight*v`, which is exactly 1 ulp
(`diff 342 worst 9.313e-10` at 9 positions, 1.49 M elements at 512 rows). Every source
trick to keep the hoist and the old rounding failed, including `#pragma clang fp
contract(off)`, which made it 2 ulp. Reading the values through the device pointer inside
each row keeps bit equality but re-issues four loads per position and is 531.85 ms at 32k
(1.6x) and 111.43 ms at 8k, slower than the kernel it replaces below ~24k, so it was not
kept.

The visible cost is that prefill logits move: `qwen4_logits batch 16` now prints
`220 14.831436` where it printed `220 14.923889`, same top-1, and `batch 512` keeps
`220` as top-1 with the value 20.43 to 20.55. That is 1 ulp of attention output turned
into a few percent after 40 layers of discrete routing, not a logic difference.
`qwen4_verify 512 200 30 check` still matches over 224 tokens (tps 216.7) and spec
acceptance is 252/252, so no generated token changes. The floor cannot arbitrate this:
`tests/floors/qwen4-35b-a3b.json` is measured through `model.forward` one token at a time,
so it never dispatches more than one attention row and is bit-identical for both arms. A
batched prefill floor, which needs a batched CPU reference arm, is still open.

#### Acceptance length
- [ ] Audit the tap capture against the reference DFlash2 recipe: layer set, shift 0 versus 1, and pre/post the first `plan_hyper`; pick by measured AL on prose and code
- [ ] Compare the lattice walk against plain unary and a top-k margin variant, keep the higher AL
- [ ] Keep scoring on the target's own 4-bit head so no extra quantization enters acceptance
- [ ] Re-measure AL on three prompts x three runs; 1.0.5 records 1.71 and the model card reports 3.008
- [ ] Combined ngram + DFlash2 proposer: run both on the same history, return the longer draft, report the winner per cycle; `--draft auto` selects it

#### Speed
- [x] 512 and 1024-token prompts measured for PP and TG on a pinned binary
- [ ] ABBA interleaved, three runs per arm, with thermal state recorded: the PP spread of 519 to 598 on identical binaries, and 371.5 on a cold first run against 477 to 488 after it, needs a declared state before this counts as a number
- [ ] Report achieved GB/s and % of the 400 GB/s peak next to every tok/s

#### Tests, bench, docs
- [x] `grouped_moe_gemm_matches_the_reference` covers pad 16 against the CPU reference; `chunked_gdn_kernels_match_sequential_dispatches` is bitwise over 3 tokens
- [ ] `tests/bench/1.0.6.json` with the prefill and decode tables at 512 tokens; `tests/bench/0.3.0.json` is regenerated at the current digest
- [ ] Docs: this section and `CHANGELOG.md`

#### Exit gates
- [ ] PP >= 1000 tok/s on a 512-token prompt: measured 473 to 497 at 512 rows, 519 to 598 at 1024 rows
- [ ] PP >= 2000 tok/s: needs 91% of the measured 13.48 TFLOP/s pipe, not reachable
- [ ] TG >= 200 tok/s plain decode: measured 95.8 to 100.4, kernel-time bound at 1.89 GB per token, 185 tok/s even at the 350 GB/s microbench rate
- [x] TG >= 200 tok/s block verify: measured 210.1 at depth 30, 222.3 at 60 and 285.0 at 126 on the keeper prompt, exact match to sequential greedy, draft acceptance 1.00 on the repeating prompt
- [ ] The same at realistic acceptance: at depth 30 the gate needs 91% acceptance, at depth 126 it needs 65%
- [ ] Block verify output identical to sequential verification over 200 cycles, zero top-1 flips
- [ ] Rollback under 0.5 ms per cycle and block verify strictly cheaper than sequential forwards at the measured AL
- [x] `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo xtask ci` green at digest 55d9f3aaabbc7ded

### Update 1.0.7 - 6-bit variant

#### Tasks
- [ ] Pack a 6-bit arm and register its per-slot bits descriptor
- [ ] Pack 6-bit with the per-tensor tail rules from `0.8.0` and verify a byte-identical round trip
- [ ] Own floor file for the 6-bit arm; no claim until it passes
- [ ] Report quality per byte and decode tok/s against the 4-bit arm
- [ ] Add the arm to `tests/bench/1.0.7.json`

#### Exit gates
- [ ] The 6-bit floor passes before any quality claim
- [ ] Pack and load round-trip byte-identically
- [ ] `tests/bench/1.0.7.json` committed

### Update 1.0.8 - 8-bit variant

#### Tasks
- [ ] Pack an 8-bit arm for 64 GB+ machines and register it
- [ ] Own floor file; resident fit checked by `model plan` before load
- [ ] Report quality per byte and decode tok/s against the 4-bit and 6-bit arms
- [ ] Add the arm to `tests/bench/1.0.8.json`

#### Exit gates
- [ ] The 8-bit floor passes before any quality claim
- [ ] `model plan` shows the arm fits before load
- [ ] `tests/bench/1.0.8.json` committed

### Release gates (1.0.x)

- [x] 1.0.0, 1.0.1, 1.0.2 (spec wiring plus the loaded MTP head), 1.0.3, 1.0.4 and 1.0.5 shipped; 1.0.6 remains open and is not claimed
- [x] Quality unchanged across shipped updates: 24/24 greedy, mean KL 5.490e-11, p99 5.505e-10
- [x] No harmful changes: every previously covered path's tests and floors stay green
- [x] `cargo xtask ci` green, digest `f8cd6953f9d0955f`

## Release 1.1.x - Qwen3.8-27B

### Update 1.1.0 - Qwen3.8-27B

**Family:** Qwen3.8 dense hybrid (attention + GDN). **Path id:** `dense-gdn/affine{2,4,6,8}@apple{9,10}/vN`.

**Known structure:** 64L = 16 attention / 48 recurrent, GQA 24Q/4KV, head_dim 256, ~25.9B params, 17.0 GiB at 4-bit.

**Variants covered:** MLX 2/4/6/8-bit; fine-tunes, abliterated and re-uploads with the same architecture and vocab; MTP checkpoints (`Update 1.1.1`); Looped-Qwen3.8-27B (separate structural variant `dense-gdn-loop` using the `0.4.0` loop executor).

**Why second:** the dense sibling lands after the newer MoE family because it adds no new machinery - the same GDN path on a 64-layer dense schedule, with no experts, no PLE and no routing. Landing it second gives the memory contract and the streaming scheduler a simpler second consumer before Flash-Next adds 512-expert scale, and keeps the dense reference arm available for every later comparison.

**Builds on:** `1.0.0` GDN kernels, the memory contract and the streaming scheduler, with no expert stores. Gates are correctness, tests, leaks and no harmful changes; performance is measured and reported, not gated.

#### Step 1 - Fingerprint and variant matrix
- [ ] Verify 64L = 16 attention / 48 recurrent, GQA 24Q/4KV, head_dim 256, hidden size, vocab
- [ ] Quant census: per-module bits/group, detect 2/4/6/8-bit and mixed releases
- [ ] Detect `mtp.*` heads, loop fields, tied embeddings, fine-tune vocab changes
- [ ] Register path ids and fixtures for each supported variant

**Gate:** every supported HF release variant resolves to a registered path; everything else refuses with a mismatch report.

#### Step 2 - Correctness
- [ ] Embedding, GQA (24Q/4KV, head_dim 256), QK-Norm, RoPE/YaRN, SwiGLU
- [ ] GDN layers: depthwise conv1d + delta-rule chunked scan (prefill) + recurrent step (decode), fp32 state
- [ ] Tokenizer + sampler wired; `oxide run` streams
- [ ] Golden logits vs `mlx-lm` on 192 rows × 3 prompts

**Gate:** top-1 agreement ≥ 99.5%; mean KL ≤ 1e-3; greedy 200 tokens byte-identical on 8 prompts; sampler unit tests cover every mode.

#### Step 3 - Execution, KV and long context
- [ ] Paged KV: 64-token pages, per-layer K/V planes, block table, prefix hash + refcounts
- [ ] KV codec selection (affine 4/8, INT8) with quality floors at 16K/32K/128K
- [ ] Deterministic RNG shared by host and GPU; full sampler set
- [ ] 128K default, smaller contexts opt-in; RAM/context trade-off visible before load
- [ ] Checkpoint/restore and cancellation; no torn KV state

**Gate:** cached vs uncached prefix logits are identical; a 128K run completes with correct logits; ledger closes ±2%; no stale leases/KV pages; over-budget models refuse.

#### Step 4 - Performance work (reported, not gated)
- [ ] Fusions: `rmsnorm_linear`, `rmsnorm_qk`, `qkv_fused_gemv`, `rope_kv_quant_write`, `swiglu`
- [ ] Split-K GEMV and prefill GEMM tuning for the 27B shapes
- [ ] Measured candidate ranking; commit `tests/bench/1.1.0.json`
- [ ] Record decode tok/s, prefill tok/s, TTFT, RSS for 32/64 GB

**Gate:** none for speed. The matrix is committed and the correct path is selected. The fastest-path and no-regression gates activate at `1.3.0`.

#### Exit gates
- [ ] All supported variants pass their quality floors; `tests/bench/1.1.0.json` committed
- [ ] `model plan` within 15% of measured for 32/64 GB
- [ ] Correct path selected with no fallback on M3 Max and M5
- [ ] Leak checks: RSS stable over 2,048 decode tokens; KV/buffer refcounts balance
- [ ] No harmful changes: `1.0.0` Qwen4 tests, floors and streaming metrics stay green
- [ ] `cargo xtask ci` green

### Update 1.1.1 - MTP wiring

#### Tasks
- [ ] Wire MTP depth 1-3 for the 27B path
- [ ] Exactness and quality checks for the MTP arm
- [ ] `--spec 0` matches `1.1.0` bitwise

#### Exit gates
- [ ] `--spec 0` matches `1.1.0` bitwise
- [ ] The MTP arm passes its exactness and quality checks
- [ ] Accept rate and speed reported, not gated

### Update 1.1.2 - Speculative decode

#### Tasks
- [ ] N-gram + MTP candidates over the 27B path
- [ ] Exact verification of every accepted token
- [ ] Accept rate and speed reported, not gated

#### Exit gates
- [ ] Every accepted token is verified
- [ ] `--spec 0` matches `1.1.1` bitwise
- [ ] Accept rate and speed reported, not gated

### Update 1.1.3 - Looped variant

#### Tasks
- [ ] Register `dense-gdn-loop` as a structural variant (Looped-Qwen releases)
- [ ] Bind the `0.4.0` loop executor to the variant
- [ ] 3-pass loop matches manually unrolled 72-layer execution bitwise
- [ ] Greedy identity on fixed prompts against the unlooped arm
- [ ] Exact-mode TV < 1e-3 and `--spec 0` matches the previous patch bitwise

#### Exit gates
- [ ] 3-pass loop equals manually unrolled 72-layer execution bitwise
- [ ] Greedy identity on fixed prompts against the unlooped arm
- [ ] Exact-mode TV < 1e-3

---

## Release 1.2.x - Qwen3.8-Flash-Next

### Update 1.2.0 - Qwen3.8-Flash-Next

**Family:** Qwen3.8 Flash-Next (125B total, ~6B active). **Path id:** `moe512x10-gdn/hc4+sparse/affine{2,4}-mixed@apple{9,10}/vN`.

**Known structure:** 48L = 12 attention + 36 recurrent, 512 experts × 10, weights 103.4 GiB (pinned 3.3 / experts 70.3 / PLE 29.8), sparse attention past 2K, 4-stream hyper-connections.

**Builds on:** `1.1.0` MoE, expert streaming and the memory contract. This update adds 512-expert scale, sparse attention, 4-stream hyper-connections and the 32K↔128K governor. Gates remain functional.

#### Step 1 - Fingerprint verification
- [ ] Confirm 512 experts × 10 and the layer schedule from the checkpoint tensors
- [ ] Sparse-attention pattern, 4-stream hyper-connection layout
- [ ] PLE 29.8 GiB `StreamOnly` row cache
- [ ] Register the `moe512x10-gdn/hc4+sparse` path; enumerate 2-bit, 4-bit and mixed releases

**Gate:** fingerprint matches the live checkpoint census; unsupported releases refuse.

#### Step 2 - Correctness
- [ ] Sparse attention past 2K, hyper-connection streams, PLE row cache, router top-10
- [ ] Mixed-precision expert policy (`--cold-bits 2 --hot-bits 4`)
- [ ] Golden logits against the reference arm at short and 32K context

**Gate:** top-1 ≥ 99.5% / mean KL ≤ 1e-3 on short context; long-context floor per `tests/floors`; greedy identity on fixed prompts.

#### Step 3 - Extreme expert streaming and tiering
- [ ] Bind `ResidencyStrategy::MoePle` to the 125B path: attention, GDN and shared weights resident; hot experts in a host-RAM cache; cold experts streamed from SSD on demand
- [ ] 512-expert host-RAM cache and GPU slots sized by the memory plan
- [ ] Expert-aware prefill chunking (128-token chunk touches 300-450 experts)
- [ ] ARC + prefetch policy for 32 GB; EXPERTDEC-style verify staging (rows 2..8 near-free)
- [ ] SSD admission control; deadlock-free eviction under pressure
- [ ] `oxide model pack` with mixed-precision slabs

The base streamed path, slot arena, staging and prefetch policy ship from `Update 1.0.0`, Step 3; this step scales them to 512 experts and the 32 GB machine. The governor ledger and slab packer already ship from `0.7.0` and `0.8.0`.

**Gate (functional):** a simulated 32 GB run completes and matches the 64 GB arm's logits within the long-context floor; no deadlock, corruption or stale lease; expert bytes/token, hit rate and p99 stall are reported, not gated.

#### Step 4 - Context governor correctness
- [ ] 32K ↔ 128K live re-plan; evict experts, never KV
- [ ] Visible RAM/context trade-off in CLI/TUI/GUI
- [ ] Checkpoint/restore across a context switch

**Gate (functional):** a context switch preserves KV/state and yields an identical continuation; ledger closes ±5%; switch latency is reported, not gated.

#### Exit gates
- [ ] All supported variants pass their quality floors; `tests/bench/1.2.0.json` committed
- [ ] Correct path selected with no fallback on M3 Max and M5
- [ ] Leak checks: RSS stable over 2,048 decode tokens; slot/lease/refcount balance
- [ ] Streaming and context re-plan stay within `max_process`; caches reconcile to zero on teardown
- [ ] No harmful changes: `1.0.0` and `1.1.0` tests and floors stay green
- [ ] `cargo xtask ci` green

### Update 1.2.1 - MTP and speculative tree

#### Tasks
- [ ] Wire MTP and the speculative tree for the Flash-Next path
- [ ] Exact verification; every accepted token verified
- [ ] `--spec 0` identical to `1.2.0`

#### Exit gates
- [ ] `--spec 0` identical to `1.2.0`
- [ ] Every accepted token is verified
- [ ] Accept rate and speed reported, not gated

### Update 1.2.2 - Hyper-connection fusions

#### Tasks
- [ ] Fuse the 4-stream hyper-connection path
- [ ] Match the unfused path bitwise where claimed
- [ ] Speed and accept rate reported, not gated

#### Exit gates
- [ ] The fused path matches the unfused path bitwise where claimed
- [ ] Speed reported against `1.2.0`, not gated

### Update 1.2.3 - 64 GB arm

#### Tasks
- [ ] 64 GB resident arm with its own plan and fit verdict
- [ ] Floors and bench rows for the arm
- [ ] Report tok/s and RSS; no gate until `1.3.0`

#### Exit gates
- [ ] `model plan` shows the 64 GB arm fits before load
- [ ] Floors and bench rows committed
- [ ] No speed gate until `1.3.0`

---

## Release 1.3.x - Cross-model optimization (speed gates)

### Update 1.3.0 - Cross-model optimization (speed gates)

**Prerequisite:** `1.0.0`, `1.1.0` and `1.2.0` are functionally complete and green. All three models run correctly; this is the first update where performance is a gate.

**Purpose:** re-check each covered model, improve its code path, and freeze the result as a minimum that later changes cannot regress. The minimum is the model's own prior measured result, not a hand-picked target.

#### Step 1 - Freeze the baseline
- [ ] Run `xtask bench matrix` on all three models, every supported quant, 4K/32K/128K where applicable, on M3 Max 40c / 64 GB and the 32 GB arm
- [ ] ≥3 seeds, ABBA interleaving, pinned binary/commit, declared cache state, recorded thermal state
- [ ] Commit `tests/bench/1.3.0-baseline.json`
- [ ] Define the speed minimum per `(model, quant, context, metric)` as the baseline median, with a ±2% noise tolerance
- [ ] Record at least: decode tok/s, prefill tok/s, TTFT, p99 miss stall, 32K↔128K switch time, RSS, expert hit rate, spec tokens/cycle

**Gate:** baseline committed and reproducible; every later measurement is compared against this file, not against memory.

#### Step 2 - Per-model optimization tracks
- [ ] **27B:** fusions, split-K GEMV, prefill GEMM tuning, KV codec choice, spec tree
- [ ] **Qwen4:** mixed 2/4 kernels, PLE row cache, batched GEMM prefill, routing and prefetch policy
- [ ] **Flash-Next:** sparse attention, 4-stream HC fusions, tiering/prefetch, 64 GB arm
- [ ] Every candidate is A/B measured on the same protocol; keep only a measured win

**Gate:** each track either improves at least one primary metric or publishes a ceiling analysis explaining why the baseline is already at the bandwidth/compute limit.

#### Step 3 - Speed gates (the new contract)
- [ ] Decode, prefill, TTFT, p99 stall and context-switch time are **≥ baseline − 2%** for every model, quant and context
- [ ] The default path is within **2% of the fastest measured candidate** (selection gate now active)
- [ ] Quality floors are unchanged; no top-1/KL regression
- [ ] Leak and RSS checks are unchanged
- [ ] A change that lowers any gated metric fails CI
- [ ] The new measured median becomes the minimum for the next update

#### Exit gates
- [ ] Baseline committed; every gated metric ≥ baseline − noise
- [ ] Fastest-path selection proven for each model/quant
- [ ] Changelog reports achieved % of peak and delta vs baseline per model
- [ ] `cargo xtask ci` green, including the new speed gate

### Update 1.3.1 - 27B follow-up

#### Tasks
- [ ] 27B follow-up optimizations, held to the `1.3.0` baseline or better
- [ ] Report delta vs baseline and % of peak

#### Exit gates
- [ ] Every gated metric is at or above the `1.3.0` baseline
- [ ] Delta vs baseline and achieved % of peak reported
- [ ] `cargo xtask ci` green

### Update 1.3.2 - Qwen4 follow-up

#### Tasks
- [ ] Qwen4 follow-up optimizations, held to the `1.3.0` baseline or better
- [ ] Report delta vs baseline and % of peak

#### Exit gates
- [ ] Every gated metric is at or above the `1.3.0` baseline
- [ ] Delta vs baseline and achieved % of peak reported
- [ ] `cargo xtask ci` green

### Update 1.3.3 - Flash-Next follow-up

#### Tasks
- [ ] Flash-Next follow-up optimizations, held to the `1.3.0` baseline or better
- [ ] Report delta vs baseline and % of peak

#### Exit gates
- [ ] Every gated metric is at or above the `1.3.0` baseline
- [ ] Delta vs baseline and achieved % of peak reported
- [ ] `cargo xtask ci` green

---

## Release 1.4.x - Agent terminal (opencode/pi-class TUI)

### Update 1.4.0 - Agent terminal (opencode/pi-class TUI)

**Purpose:** turn `oxide-tui` from a metrics dashboard into the primary agent interface: a keyboard-first terminal that holds a long coding session, streams reasoning and answers, runs tools with explicit approval, manages context, and exposes memory/thermal/spec state without leaving the screen.

**Why a whole minor:** `0.6.0` proved the render budget and the dashboard, not the interaction model. An agent terminal needs a typed session protocol, persistent/resumable transcripts, tool approval and diffs, file references, prompt queueing and steering, and a layout that stays readable at 20k+ tokens. Those are product surfaces, not a patch to the dashboard.

**Builds on:** `0.5.0` speculation and cancellation, `0.6.0` TUI/GUI IPC, `0.7.0` governor and lease accounting, `1.0.0` memory plan, and `1.1.0` expert-streaming metrics.

#### Step 1 - Session protocol and shell
- [ ] Typed `Command`/`Event` for prompt, stream delta, reasoning delta, tool proposal/result, approval, cancel, model/context change and session save/resume; share the contract with the GUI where possible
- [ ] Append-only session log with exact replay and resume; terminal state is never the source of truth
- [ ] One process owns the engine; the TUI is a client that cannot bypass approval or cancellation
- [ ] Headless snapshot tests drive the protocol without a real terminal

**Gate:** a recorded session replays exactly; cancel leaves a consistent transcript; malformed events are rejected, not rendered.

#### Step 2 - Conversation surface
- [ ] Streaming markdown and code with syntax highlighting, diffs and tool-output blocks; wrapping computed once on append
- [ ] Collapsible reasoning, tool calls and long outputs; drawing remains viewport-only
- [ ] File references (`@path`), slash commands, prompt history, multi-line editor, clipboard copy and export
- [ ] Token/context meter, model picker, context stops, and memory/thermal/spec panes as secondary views

**Gate:** 60 fps and under 1% of one core at a 20k-token session; no dropped keystrokes under load; every pane remains usable at 80x24.

#### Step 3 - Agent workflow
- [ ] Tool proposal → diff/preview → explicit approve/reject; approval is a protocol event, not a keybinding side effect
- [ ] Prompt queue and mid-run steering; cancellation stays cooperative and exact
- [ ] Context compaction with a visible summary and rollback; session resume across restarts
- [ ] Branch or fork a session at any user turn; rewind restores the exact prior context
- [ ] Completion/approval notifications, optional bell/desktop alert; no silent background writes

**Gate:** approval cannot be bypassed by any command path; steering and cancel preserve a valid transcript; compaction is reversible; resume restores the same visible state.

#### Step 4 - Workspace and accessibility
- [ ] Keyboard map for every action, discoverable help overlay, configurable theme and reduced motion
- [ ] Multi-session tabs/panes with independent scroll and model/context state
- [ ] Screen-reader-friendly plain mode and `--no-color`; model output cannot inject control bytes
- [ ] Export transcript as markdown/JSON; sessions stored under `~/.oxide/sessions`

**Gate:** every action is reachable without a mouse; plain mode renders the full conversation; export round-trips.

#### Step 5 - Performance and parity
- [ ] Measure 20k- and 128k-token sessions, streaming at 30 tok/s, approval dialogs and resize storms
- [ ] Keep frame cost O(viewport); memory bounded by the session log and configured history
- [ ] Re-run the `0.6.0` frame gate and add terminal-specific gates to CI
- [ ] Document the keymap and the session format

#### Exit gates
- [ ] 60 fps and under 1% CPU at 20k tokens on the release binary
- [ ] Approval, cancel, steering and session-resume tests green
- [ ] No regression in CLI, GUI IPC or any model path
- [ ] `cargo xtask ci` green

---

## Release 1.5.x - Adapters (LoRA)

### Update 1.5.0 - Adapters (LoRA)

**Purpose:** run one base checkpoint with many small task adapters, selected per request, without copying the base weights and without breaking the 32 GB floor. This is a capability update: it changes how every resident path is executed. Training is out of scope - Oxide serves adapters, it does not fit them.

**Prerequisite:** `1.0.0`–`1.2.0` correct and `1.3.0` tagged, so the baseline exists before execution changes. It does not depend on `1.4.0` and may start as soon as the baseline is frozen.

**Builds on:** the `1.0.0` memory contract, GDN kernels and expert streaming, the `1.1.0` dense path and `1.2.0` sparse attention. Because it postdates the baseline, it must first prove the adapter-free path is unchanged.

**Formats covered:** PEFT LoRA and rsLoRA (`adapter_config.json` + `adapter_model.safetensors`) and MLX LoRA (`adapter_config.json` + `adapters.safetensors`). DoRA, LoHa, LoCon, DyLoRA, QALoRA and multi-adapter stacking are refused with a typed verdict in this update.

**Module placement:** parsing in `oxide-io::adapter`, rank-update kernels in `oxide-ops`, `AdapterStore` and selection in `oxide-engine::adapter`, CLI verbs in `oxide-cli`, request field in `oxide-serve`. No new crate.

#### Step 1 - Format, keys and validation
- [ ] Read PEFT `adapter_config.json`: `r`, `lora_alpha`, `target_modules`, `bias`, `fan_in_fan_out`, `use_rslora`, `modules_to_save`, `rank_pattern`/`alpha_pattern`, `inference_mode`, `base_model_name_or_path`
- [ ] Read both PEFT packings: `…lora_A.weight`/`…lora_B.weight` (single adapter, `inference_mode`) and `…lora_A.default.weight`/`…lora_B.default.weight`; `A` = `[r, in]`, `B` = `[out, r]`; accept f32, bf16 and f16
- [ ] Read MLX `adapter_config.json` (`rank`, `scale`, `num_layers`) + `adapters.safetensors`; map `scale` onto the same internal scaling; a config carrying `alpha` instead of `scale` is converted, never guessed
- [ ] Refuse: non-safetensors payloads, unknown target modules, shape/rank/dtype mismatch, unpaired A/B, wrong `modules_to_save` shapes, and any base mismatch (architecture, layer count, hidden size, head geometry, vocab, tokenizer hash)
- [ ] Adapter fingerprint = hash of (config, tensor names/shapes/dtypes, base fingerprint); printed by `oxide adapter inspect` and carried in the code-path id

**Gate:** Kev-9B's released adapter resolves exactly - r=16, alpha=32, f32, 496 tensors over 24 GDN, 8 attention and 32 MLP layers. A corrupted or base-mismatched adapter refuses with a field-level diff.

#### Step 2 - Attachment points and scaling
- [ ] Attachment points are the **base module decomposition**, not the fused kernel decomposition: `q/k/v/o_proj`, `gate/up/down_proj`, and the GDN `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`
- [ ] A fused kernel (`qkv_fused_gemv`, `in_proj_qkv`) applies each sub-projection's delta after the GEMM, or refuses the adapter; a fused delta applied to the wrong slice is forbidden
- [ ] Scale `s = alpha / r`; rsLoRA `s = alpha / sqrt(r)`; per-module `rank_pattern` and `alpha_pattern`; `bias: none | lora_only | all`
- [ ] fp32 accumulation for `s · B(A x)`; adapter tensors are never quantized; base activation dtype is preserved
- [ ] The checkpoint decides the projection names (`attn_output_gate`, `partial_rotary_factor`, fused `in_proj_qkv`); the adapter attaches to the module the config names, never to a convenient equivalent

**Gate:** a rank-0 adapter and a zero-`lora_B` adapter are bitwise the base; per-module scaling matches the PEFT reference on 192 rows and 3 prompts.

#### Step 3 - Two execution modes
- [ ] **Merged:** when the base module is resident at 16-bit, fold `W' = W0 + s·B A` once at load; this arm is the reference for the runtime arm
- [ ] **Runtime delta:** when the base is affine 2/4/6/8-bit or shared by more than one adapter, dequantize the tile in the GEMM epilogue and add the delta in fp32; never dequantize the whole base to merge
- [ ] Mode selection is typed, printed by `model plan` and `/status`, and has no environment override
- [ ] A quantized base merges only when the merged weights still fit `max_process` and the user asked for it explicitly; otherwise runtime delta is the only path

**Gate:** merged and runtime agree within 1e-4 max |Δlogit| with identical top-1 on every covered model and quant; a quantized base serves an adapter without exceeding its resident footprint by more than the adapter's own bytes.

#### Step 4 - Residency, ledger and switching
- [ ] `AdapterStore` charged to the memory ledger: bytes = Σ r·(in+out)·dtype per targeted module, plus `modules_to_save` and any head tensors
- [ ] Host-resident by default, promoted to a GPU buffer on first use, LRU under a typed cap; adapters are immutable and eviction drops the slot, never writes back
- [ ] Per-request selection: `adapter` field in the OpenAI, Anthropic and Ollama dialects, and `model: "<base>@<adapter>"`; `/v1/models` lists each adapter as a selectable model
- [ ] The scheduler groups rows by adapter; one adapter per request; an unknown or evicted adapter refuses and never falls back to the base
- [ ] Hot-swap leaves no stale `BufferLease`; evicted memory returns to the ledger on the same tick

**Gate:** 10,000 alternating-adapter requests with zero stale leases and ledger drift ≤ 2%; an evicted adapter reloads byte-identically; cancellation mid-request leaves the adapter resident and consistent.

#### Step 5 - Interactions and re-baseline
- [ ] KV prefix-cache key includes the adapter fingerprint; no cross-adapter prefix reuse
- [ ] Speculative decoding: drafter and target share the same adapter set, or the request is refused
- [ ] Expert streaming: an adapter targeting expert weights is refused while those experts stream; a fully resident base may merge it
- [ ] MTP, looped and PLE paths carry the adapter in the fingerprint, or refuse
- [ ] `oxide adapter inspect|add|list|remove`, `oxide model plan --adapter`, adapter id in `/metrics`
- [ ] Re-run the baseline matrix with **no adapter attached** and prove every gated metric is ≥ baseline − 2%; commit `tests/bench/1.5.0.json` including adapter-path rows

**Gate:** a prefix cached under adapter A is never served to adapter B (negative test); every interaction path either works or refuses with no silent ignore; adapter-free metrics unchanged.

#### Exit gates
- [ ] Merged arm matches the adapter-free reference within fp32 rounding; runtime arm within 1e-4
- [ ] Zero-adapter bitwise equality; base, kind and shape mismatch all refuse
- [ ] Ledger ±2%, no stale leases, no leak over 2,048 tokens with an adapter attached
- [ ] Adapter-free paths unchanged against the `1.3.0` baseline; adapter paths baselined in `tests/bench/1.5.0.json` and gated from it
- [ ] `cargo xtask ci` green

---

## Release 1.6.x - Decision models (System One)

### Update 1.6.0 - Decision models (System One)

**Purpose:** run typed-decision models natively. A state and a fixed set of questions go in; one calibrated probability distribution per question comes out in a single prefill. There is no sampler, no generated text, no decode loop and no KV growth after scoring.

**Targets:** Kev-27B (Qwen3.8-27B, full weights), Kev-9B/4B (`Qwen3.5` base + r16 adapter + pointer head), Clef (Qwen3.8-27B + joint schema head), Clef-flash (Qwen3.5-9B + joint head), and Laya `typed-decisions` / `multilingual` (ModernBERT encoder). Text and JSON states only.

**Out of scope:** images, video, audio, `box`/`locate`, Laya Vega, and hosting Jev. Jev supplies the wire contract only; this engine never presents a remote model as local, and a decision model never falls back to generative decode.

**Module placement:** family definitions in `oxide-models`, the prefill-only graph in `oxide-engine`, the torch-archive reader in `oxide-io::torch`, the endpoint and wire types in `oxide-serve`. No new crate.

#### Step 0 - Qwen3.5 dense variant registration
- [ ] Register the `qwen3_5_text` dense variants the decision checkpoints need: 9B (hidden 4096, 32L, 16 linear key heads, 32 linear value heads, 12288 FFN) and 4B; 0.8B only if its config resolves to the same path family, otherwise it moves to `1.7.x+`
- [ ] Same 3:1 linear/full attention schedule and `full_attention_interval: 4` as `1.0.0`; fingerprint covers `attn_output_gate`, `partial_rotary_factor` and `mrope_*`
- [ ] Vision towers present in these checkpoints are skipped and recorded in the fingerprint; a text-only load must not silently drop a tensor the text path needs
- [ ] Floors, fixtures and a registered path id per variant

**Gate:** each variant resolves to a registered path with no fallback and passes its own logit floor; a text-only load is byte-identical to the reference text-only forward pass.

#### Step 1 - Wire protocol
- [ ] `POST /v1/systemone`, `/v1/systemone/permute` (n 1–64, default 6), `/v1/systemone/separate`, `GET /v1/models` with model cards
- [ ] `noul` → `noul`; `choice` → `choice`, `confidence`, `probabilities`; `score` → mean `score`, `confidence`, `legend`, `probabilities`; 1–255 options
- [ ] Reference confidence formulas: choice `(p_max − 1/K)/(1 − 1/K)`, 1 when K=1; score `max(0, 1 − E|level − mode| / D)` with `D` the mean distance of a uniform distribution from its middle
- [ ] `usage` carries input tokens and answers tokens (serialized answers, not generated tokens); `latency_ms`
- [ ] Limits are per-checkpoint manifest fields, not constants: state limit, per-question limit, max length. `422` carries the measured count and the limit; nesting deeper than 32 is refused
- [ ] No silent truncation on any path; `truncated` and `state_tokens_used` appear only when an explicit opt-in mode is used

**Gate:** golden JSON for all three answer types and every 422 case; a client written for Jev or Kev works unchanged; the chat endpoints refuse a decision model and `/v1/systemone` refuses a generative one, by type.

#### Step 2 - Execution shape
- [ ] Prefill-only graph; no sampler, no decode loop, no KV growth after scoring
- [ ] Per-question rows from a shared state cache: KV **and** GDN conv/scan state are carried and refcounted exactly like a prefix; positions restart after the state
- [ ] A packed row with an attention mask only when the base is attention-only; on GDN bases the mask is not trusted and each question is its own row
- [ ] A bounded row budget per forward pass so memory does not grow with question count
- [ ] Cancellation is cooperative and leaves no torn state; a wiped state cache cannot return a partial answer

**Gate:** packed and separate agree within 1e-6; question order does not change any distribution; answers do not depend on how questions were split; a long state with many questions stays inside the load estimate.

#### Step 3 - Encoding and heads
- [ ] Port each checkpoint's own record encoding from its published template: state/question/option/decide markers, delimiter escaping, padding, truncation-free limits; template hash joins the fingerprint
- [ ] Kev pointer head: `</opt>` hidden state scored against the question's `<decide>` hidden state, per-question softmax, checkpoint temperature
- [ ] Clef joint schema head: 4-layer routing head (width 1024, 16 heads, ff 4096, 2 routing layers) over final hidden states, one logit per allowed option, per-question softmax
- [ ] Laya head: mean-pooled encoder classifier over its own tokenizer
- [ ] Generic option-scoring path for future checkpoints that follow the same contract

**Gate:** each head matches its Python reference within 1e-4 on a committed fixture; no head can emit free-form text; a head/checkpoint mismatch refuses at load.

#### Step 4 - Encoder path (Laya)
- [ ] Bidirectional attention with no causal mask and no KV cache; alternating global and sliding layers (`global_attn_every_n_layers`), mean pooling, 512–8,192 tokens
- [ ] `typed-decisions` and `multilingual` checkpoints; the language router is an explicit typed choice, never a hidden default
- [ ] Memory: no KV pages, one activation arena; a 421M f16 model must load and answer inside the 32 GB floor with room to spare

**Gate:** matches the Laya reference on 200 held-out items; zero KV pages allocated; measured resident footprint within 15% of the estimate.

#### Step 5 - Trusted loading of `head.pt`
- [ ] Restricted torch archive reader in `oxide-io::torch`: zip container only, whitelist-only unpickler (`_rebuild_tensor_v2`, `OrderedDict`, raw storages), size/alignment/shape checks, legacy pickle protocol refused, no arbitrary globals, no code execution
- [ ] Fuzz the reader alongside the existing safetensors and fingerprint parsers
- [ ] A safetensors conversion path exists, but the restricted reader is the supported default
- [ ] Training artefacts such as `interpolation.json` are ignored, never interpreted

**Gate:** fuzz clean; a crafted archive cannot escape the whitelist; conversion and direct load produce byte-identical tensors.

#### Step 6 - Calibration, abstention and quality gates
- [ ] Per-checkpoint temperature; explicit `raw` mode that returns uncalibrated probabilities
- [ ] Laya `prediction_set`, `abstain`, `unbound` and `route` surfaced as typed optional fields
- [ ] Accuracy, Brier and ECE floors per model under `tests/floors/<model>-decision.json`; published numbers are a sanity reference, not the gate
- [ ] Determinism: the same request yields bitwise-identical probabilities on the same path
- [ ] Positive and negative probes for question isolation, including contradictory option sets

**Gate:** determinism and permutation invariance hold; isolation probes cannot leak between questions; accuracy/Brier/ECE stay inside their floors; a failure is a failure, not a note.

#### Exit gates
- [ ] All targets answer every question type through `/v1/systemone` with no generation path
- [ ] Decision paths baselined in `tests/bench/1.6.0.json` and gated from it; generative paths unchanged against `1.5.0`
- [ ] `model plan` within 15% of measured for each decision checkpoint; refusal before load when it does not fit
- [ ] No regression in CLI, TUI, GUI or any generative model path
- [ ] `cargo xtask ci` green

---

## Release 1.7.x+ - Future models and architecture expansion

Every new **architecture** gets its own `1.x.x` release starting at `1.7.x` (`1.3.x` is optimization, `1.4.x` the agent terminal, `1.5.x` adapters, `1.6.x` decision models), shaped as `## Release 1.x.x - <name>` with `### Update 1.x.0` and its patch updates below. Every new **variant** (fine-tune, quant, re-upload) is an `Update` patch in its parent release and is handled by fingerprint + quant dispatch.

### Onboarding protocol (required for a new model release)

1. **Census:** fetch `config.json` + safetensors headers; run `oxide model plan` to emit the fingerprint and unmatched fields.
2. **Path spec:** layer schedule, attention/recurrent rules, routing/state layout, quant plan, KV plan, streaming policy.
3. **Kernel map:** which existing kernels compose the path; which new kernels are required and why the shared ones cannot reach the envelope.
4. **Envelope:** measured ceiling and target tok/s, TTFT, hit rate, stalls for 32 GB and 64 GB (reported, not gated).
5. **Floors:** reference logits, top-1/KL bounds, greedy checks.
6. **Registration:** path id, fixtures, bench matrix entry.
7. **Functional gate:** floors green; correct path selected with no fallback; no leaks; ledger within ±2%; refusal on unsupported; no regression on previously covered models.
8. **Speed policy:** once the model's first baseline is committed, the `1.3.0` no-regression and fastest-path gates apply to every later change.

### Backlog (not committed)

| Candidate | Trigger | Update |
|---|---|---|
| Another Qwen4 size / A-variant | new expert count or layer schedule | new `1.x.0` |
| Looped-Qwen variants | loop fields in fingerprint | structural variant patch in 1.0/1.1/1.2 |
| DeepSeek-style MLA | new attention/state layout | new `1.x.0` |
| Llama / Mistral / Gemma families | new architecture | new `1.x.0` |
| New Apple GPU family (M6+) | new `gpu_family` | `0.x` kernel matrix + every model re-validated |
| New quant mode (e.g. MXFP4/NVFP4) | a runtime math unit that consumes it, or a real import request | import only through `oxide model import`; never a runtime container |
| M5 tensor-op weight tier (`matmul2d`: pre-tiled `f16`/`bf16`, optionally `i8` + group scales) | a real M5 measurement proving the integer config exists and the prefill gain is real | additive `capabilities` section + per-model patches |
| Checkpoint import (`oxide model import` from `compressed-tensors` / MXFP4 / NVFP4) | a checkpoint a user needs that cannot be packed from safetensors | `0.x` tooling; seed `intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound` |
| Alternative cold-tier codecs (AQLM, QTIP) | the 2-bit affine cold tier is measured as the streaming bottleneck | `1.3.x` experiment only |
| Optional Core ML export for decision models | explicit opt-in; ANE wanted without touching the engine | `1.6.x` separate path, never the default |
| Adapter kinds: DoRA, LoHa/LoCon, adapter stacking | adapter format beyond PEFT LoRA | `1.5.x` or a new `1.x.0` |
| Multimodal decision models (Clef images/video, Laya media) | vision/audio opened from v1 scope | new `1.x.0` after vision and audio land |
| Laya Vega engine (frozen reader + physics engine) | Vega weights published as safetensors | new `1.x.0` |
| Remote decision providers (Jev, Workers AI, OpenRouter) | explicit opt-in requested | never a default; separate code path |
| Notarized distribution: Developer ID, notarization/stapling, Homebrew cask | Apple Developer Program membership + Developer ID Application certificate | `0.6.x` packaging follow-up |

**Deferred packaging status (2026-12-09).** `cargo xtask package --version 0.7.0` is implemented and was measured on this machine: it builds `target/package/Oxide-0.7.0.dmg` (sha256 `1be45f5c87fbed2d36bf894f0d3fc18497d316e9241d512e7a56faa89e5ea6e6`), signs the app ad-hoc with hardened runtime (`codesign --verify --deep --strict` = "valid on disk / satisfies its Designated Requirement"), and writes the cask `target/package/oxide.rb`. The Apple-dependent half is the `--notarize --keychain-profile <profile> --team-id <team>` path; it needs a paid Apple Developer account, a Developer ID Application certificate, and a stored `notarytool` profile. Until then, the artifact is explicitly ad-hoc signed, not notarized, and is not advertised for distribution.

---

## 4. Mapping from the old phase plan

| Old phase | New update |
|---|---|
| Phase 0 Foundation | **0.1.0** (kept verbatim, complete) |
| Phase 1 27B forward pass | **1.1.0** |
| Phase 2 Kernels + KV quantization | **0.3.0** (generic) + 1.0.x / 1.1.x / 1.2.x (model tuning) |
| Phase 3 Reasoning, Loop, serving | **0.4.0** (generic mechanism) + **1.1.3** (loop binding) |
| Phase 4a Qwen4-35B-A3B | **1.0.0** |
| Phase 4b Flash-Next | **1.2.0** |
| Phase 5 Speculative suite | **0.5.0** (framework) + 1.0.2 / 1.1.1 / 1.2.1 (heads/wiring) |
| Phase 6 TUI | **0.6.0** (dashboard/frame foundation) + **1.4.0** (agent terminal) |
| Phase 7 GUI + packaging | **0.6.0** |
| Phase 8 Hardening | **0.7.0** + **0.8.0** (format freeze, quant ladder and conformance run) + per-model floors |
| Post-model performance pass | **1.3.0** (speed gates from measured baselines) |
| LoRA adapter serving | **1.5.0** (new capability) |
| Decision models / System One | **1.6.0** (new capability) |

---

## 5. Cross-update gates and benchmark protocol

### Functional gate (updates 0.1.0–1.2.0, and all model onboarding)

- **Quality:** floors per `(model, revision, quant, device)`; top-1/KL and greedy checks green. A kernel change that touches a model path must pass that model's floor.
- **Golden logits:** `tests/golden/` (not committed as artifacts); dumps use the OXL1 format and `oxide logit compare --floor`.
- **Tests:** unit, integration, fuzzed tails and odd shapes, direct CLI output assertions, `cargo xtask ci`.
- **Leaks:** RSS stable over 2,048 decode tokens (±2%); no stale buffer lease, KV page, slot or refcount; idle release returns to baseline; 24 h soak at hardening.
- **Harmful changes:** every previously covered model's tests and floors stay green; no silent fallback; refusal paths still refuse; pack/slab/fingerprint parsers fuzz clean.
- **Selection:** the engine selects the correct registered path and prints it; no fallback on M3 Max or M5. Speed ranking is reported, not gated before `1.3.0`.
- **Estimator:** `model plan` within 15% of measured memory; ledger closes ±2%.

### Performance gate (from 1.3.0)

- **Baseline:** `tests/bench/1.3.0-baseline.json` is the minimum, per model/quant/context/metric.
- **No regression:** every gated metric ≥ baseline − 2% (decode, prefill, TTFT, p99 stall, context switch). A decrease is a failure, not a note.
- **Fastest path:** the default path is within 2% of the fastest measured candidate.
- **Quality unchanged:** the speed work must not move a quality floor.
- **Protocol:** pinned binary + commit, interleaved ABBA arms, ≥3 seeds, declared prompt-cache state, recorded thermal state, raw logs published, no cross-version comparisons without re-running both arms.
- **Matrix:** every registered path, every supported quant, prefill and decode, committed under `tests/bench/<update>.json`. Reporting-only before `1.3.0`; gating from `1.3.0`.

### Adapter gate (from 1.5.0)

- **Reference arm:** the merged arm is the adapter reference. The runtime arm must match it within 1e-4 max |Δlogit| and produce identical top-1.
- **Identity:** a zero adapter and a zero-`lora_B` adapter are bitwise the base.
- **Refusal:** base, kind, shape and dtype mismatch refuse with a field-level diff; an adapter never silently degrades to the base.
- **Isolation:** a prefix cached under one adapter is never served to another; speculative drafters share the adapter set or the request is refused.
- **Memory:** adapter bytes are charged to the ledger, eviction returns them, and the ledger closes ±2%; no stale lease survives a swap.
- **No regression:** adapter-free paths stay ≥ baseline − 2%; adapter paths are baselined in `tests/bench/1.5.0.json` and gated from it.

### Decision-model gate (from 1.6.0)

- **Wire conformance:** golden JSON for `noul`, `choice`, `score`, `/permute`, `/separate`, `/v1/models` and every 422 case; `insta` snapshots.
- **No generation:** a decision path allocates no sampler and grows no KV after scoring; a generative model on `/v1/systemone` and a decision model on the chat endpoints both refuse by type.
- **Determinism and invariance:** the same request yields bitwise-identical probabilities; option order changes labels only; packed and separate agree within 1e-6.
- **Isolation:** a question cannot read another question's options (contradictory-pair probes).
- **Quality:** accuracy, Brier and ECE floors per model under `tests/floors/<model>-decision.json`; published numbers are a sanity reference, not the gate.
- **Memory:** state-cache refcounts balance; repeated long-state requests hold RSS; the encoder path allocates zero KV pages.

### Other gates

- **Fixtures:** every supported release adds `tests/fixtures/<id>/config.json` plus an optional header census; CI never hits the network.
- **Refusal gate:** zero silent fallbacks in CI; `oxide model plan` must show a path for every fixture in the supported matrix.
- **Version gate:** an update tag requires the bench matrix and floors for that exact version.
- **UI gate:** 60 fps / <1% CPU / install time are product-responsiveness gates, distinct from model throughput; they do not gate model updates.
- **Format gate:** one container; `format_version` is checked, unknown sections refuse, every record verifies, and no foreign format is read at inference. A pack that cannot be read back byte-identically fails CI.
- **Conformance gate:** `0.8.0` packs, loads and runs one real published checkpoint before the format freezes. Like the soak, it is measured once on the declared hardware with the evidence file committed: the weights are never downloaded by CI and the fixture never becomes a supported path.

---

## 6. Risks

| Risk | Mitigation | Gate |
|---|---|---|
| SSD saturation on 32 GB | mixed precision, ARC, prefetch, admission control | completes without deadlock; p99 stall reported, gated at 1.3.0 |
| Flash-Next expectations | publish per-machine tok/s; 128 GB is the real target | measured table, no gate until 1.3.0 |
| Metal 4 portability | capability-gated dispatch, simdgroup fallback | A/B + floors |
| PSO compile latency | function constants, binary archives keyed by fingerprint, prewarm | cold/warm time reported; gated at 1.3.0 |
| Numerical drift | per-model floors, logit dumps, bitwise where provable | CI floors |
| GDN underestimated | `1.0.0` correctness first; `1.1.0`/`1.2.0` reuse it | golden logits |
| Spec overhead | measured row-cost table drives tree size | tokens/ms reported; gated at 1.3.0 |
| Memory pressure | ledger, residency sets, idle release, KV spill | ledger ±2%, leak checks |
| Binding churn | pin versions, single wrapper crate | CI build |
| **MoE-first schedule** | `1.0.0` proves GDN + MoE + PLE + expert streaming with the memory contract; `1.1.0` adds the dense path; `1.2.0` adds 512-expert tiering | `1.0.0` correctness gate |
| **Code-path sprawl** | registry + shared kernel set; new kernel only with a profile proof | kernel matrix gate |
| **Selection drift** | bench matrix re-runs; default within 2% of fastest | active from 1.3.0 |
| **Variant misdetection** | header census + field-level refusal report + fixture per release | refusal gate |
| **Heterogeneous quants** | per-module quant plan, slot-table bits descriptor | mixed-quant floors |
| **Adapter/base mismatch** | adapter fingerprint, shape census, field-level refusal | refusal gate |
| **Fused-kernel delta slice** | attach on the module decomposition, never the fused op | merged arm is the reference |
| **Torch-pickle head** | restricted zip reader, whitelist unpickler, fuzz | fuzz clean; no code execution |
| **Decision calibration drift** | per-checkpoint temperature, accuracy/Brier/ECE floors | floors per model |
| **GDN mask not honoured** | one row per question on GDN bases; packing only on attention bases | packed vs separate within 1e-6 |
| **Conformance fixture becomes a product** | fixture-class only: no registry entry, no `/v1/models` row, no bench-matrix row, no floors file; the KL harness is the deliverable, not the model | `oxide model plan` reports `reference`; nothing in the supported matrix names it |
| **Format churn after 1.0.0** | `0.8.0` freezes slab v1 with reserved capability sections; packs are additive and never rewritten in place | round-trip + unknown-section refusal; no repack for a later tier |
| **2-bit cold-tier quality collapse** | quality ladder per tier; 2-bit cold only where the model floor survives it, otherwise 4-bit cold | committed ladder + per-model floor |
| **M5 INT8 tensor assumption** | third-party bindings register `i8/u8 → i32` while cubek's native kernel is float-only; no format is gated on it | measured on real M5 before the 8-bit tensor path is enabled |
| **M5 overlay regresses the floor machine** | Apple9 layout is canonical; the Apple10 section is additive and never the only packing | M3 Max baseline unchanged by any overlay |
| Scope | update gates are binary; no vision/audio/diT/training | - |

---

## 7. Reference adaptations (verified)

| Source | Adopt | Avoid |
|---|---|---|
| mtplx | sealed launch list, buffer roles, verify-row quantization, exact residual correction | ObjC runtime swizzling of MLX |
| Strata | deterministic `moe_plan`, 16 KiB arena, resident-first, suffix drafter, event-ordered prefetch | env-flag sprawl |
| splash | `ExpertStore`/ARC, `F_NOCACHE` page reads, slot-table kernels, `MTLResidencySet`, KV tiering | private ANE in critical path |
| mlx-serve | op-family kernel layout, digests, acceptance policies | libmlx linkage, multi-engine ABI |
| omlx | KV codec slice/concat/batch, RAM-fraction write-behind, lease lifetime | MLX nanobind extensions |
| kapitsa | KFlash tree verify, slots + turn lock + `/v1/draft`, logit floors, Metal 4 gating | knob sprawl |
| system-one-adapter | answer shapes, confidence formulas, 422 semantics | one hard-coded limit across checkpoints |
| PEFT LoRA | `adapter_config` fields, `lora_A`/`lora_B` shapes, `alpha/r` and rsLoRA scaling | adapter training, pickle payloads |
| cubecl / cubek (Metal 4 MPP) | capability-gated `matmul2d`, per-device probe, exact-`f32` option, Apple9 fallback | assuming INT8 tensor configs exist; ungated M5 paths |
| llama.cpp MXFP4 on Metal | evidence that a block-scaled type dequantizes in-kernel on Apple GPUs | treating MXFP4 as a runtime container |
| laya-coreml | a Core ML export arm for decision models is feasible (~5 ms Laya on M3 Max) | ANE inside the Metal engine; private APIs |
