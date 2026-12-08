# Oxide — Update Plan

A native Rust + Metal LLM inference engine for Apple Silicon (M3/M4/M5), designed to run
large models on machines that cannot hold them.

**Status legend:** `[ ]` todo · `[~]` in progress · `[x]` done · `[!]` blocked
**Golden rule:** an update is done only when its *exit gates* are measured, not when the code compiles.

> The plan is organized as **semver updates**. Generic, model-agnostic work ships in the `0.x`
> line. Each target model gets its own minor release in the `1.x` line and ships a registered
> code path that the engine selects automatically. After the three target models run correctly,
> `1.3.0` is the cross-model optimization update where speed becomes a gate. Future models
> continue at `1.4.0+`. Fine-tunes, revisions and quant variants are patch releases of the model
> that owns them.

**Gate policy (locked by this plan):**

- Updates `0.1.0` through `1.2.0` gate **correctness, tests, leaks, and no harmful changes**.
  Performance is measured, committed and reported, but is **not** an exit gate.
- `1.3.0` is the first update with **speed gates**. Its speed minimum is the model's own prior
  measured result, never a hand-picked target. A change that lowers a gated metric fails.
- Every update after `1.3.0` inherits the no-regression speed policy.
- The hard goal is unchanged: the engine must select the most efficient code path for the exact
  model variant. Selection is verified functionally from `1.0.0`; its speed proof is enforced
  from `1.3.0`.

---

## 0. How updates and versions work

### 0.1 Semver policy

| Version | Meaning | Examples |
|---|---|---|
| `0.x.0` | Generic engine update. No model-specific tuning. | `0.2.0` execution core, `0.3.0` kernels |
| `0.x.y` | Fix or tooling patch inside the generic line. | `0.3.1` kernel bugfix |
| `1.x.0` | A new model code path **or** the cross-model optimization update. | `1.0.0` Qwen3.8-27B, `1.3.0` optimization |
| `1.x.y` | Revision, fine-tune, quant variant or performance patch for that model/update. | `1.0.1` 27B MTP, `1.3.1` 27B optimization |
| `2.0.0` | Engine generation change (breaking internal ABI, Metal baseline shift). | reserved |

Rules:

- An update is tagged only after its gates are measured and its bench matrix is committed.
- A model's **minor** version changes only when a new architecture is added. A new fine-tune,
  re-upload, tokenizer or quant does **not** bump the minor; it is a patch.
- The three target models occupy `1.0.0`, `1.1.0`, `1.2.0`; `1.3.0` is the one non-model minor in
  the `1.x` line (the optimization update). Future models start at `1.4.0`.
- Pre-release tags (`1.0.0-rc.1`) are allowed while gates are open. The final tag requires all
  gates green.
- The engine prints both the binary version and the selected code-path version at startup.

### 0.2 Update sequence

```
0.1.0 Foundation [DONE]
  └─► 0.2.0 Execution core
        └─► 0.3.0 Quantization & kernels
              ├─► 1.0.0 Qwen3.8-27B ─► 1.1.0 Qwen4-35B-A3B ─► 1.2.0 Qwen3.8-Flash-Next
              │                                                        └─► 1.3.0 Optimization
              │                                                              └─► 1.4.0+ future
              ├─► 0.4.0 Serving & scheduling ─────────────────────────────────────┘  (parallel after 0.2.0)
              ├─► 0.5.0 Speculative framework ───────────────────────────────────┘  (parallel after 0.2.0)
              └─► 0.6.0 Interfaces / 0.7.0 Hardening ────────────────────────────┘  (parallel, continuous)
```

`0.4.0`, `0.5.0`, `0.6.0` and `0.7.0` may run in parallel with the model updates once `0.2.0`
lands; they do not block model correctness.

### 0.3 Release checklist (every update)

- [ ] Scope complete; every step checked
- [ ] Exit gates measured on the declared hardware
- [ ] Bench matrix committed under `tests/bench/<version>.json`
  (reporting only before `1.3.0`; gating from `1.3.0`)
- [ ] Floors updated for every touched model path
- [ ] Default code path is the **correct registered path** (fastest-path gate activates at `1.3.0`)
- [ ] `cargo xtask ci` green
- [ ] Changelog entry: version, code paths added/changed, measured numbers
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
| 6 | Default context **32K**, 128K opt-in with a visible memory trade-off | 128K costs a large share of the expert budget |
| 7 | Pure Rust host; `objc2-metal` for Metal; no MLX/C++/Python runtime | Profilability and deployability |
| 8 | Model sources in `~/.cache/huggingface/hub`, repacked in `~/.oxide/models` | Reuse HF cache without mutating it |
| 9 | All state under `~/.oxide` | One directory to inspect, size, and delete |
| 10 | **Code path is selected by content fingerprint, never by repo name** | Fine-tunes and re-uploads reuse the same architecture; names are unreliable |
| 11 | **No silent fallback.** An unknown fingerprint or unsupported quant refuses to load | A slow generic path silently violates the efficiency goal; the user must see the verdict |
| 12 | **Correctness first, efficiency proven by measurement.** The selected path is the registered path; the fastest measured candidate is enforced from `1.3.0` | A speed gate before the models run correctly would optimize noise; the `1.3.0` baseline makes the gate meaningful |

### Reported performance envelope (not a gate until 1.3.0)

These are planning targets. The measured value at `1.3.0` becomes the speed minimum; the target
itself is never the gate.

| Update | Workload | Resident bytes/token | Ceiling | Plan target |
|---|---|---|---|---|
| 1.0.0 | Qwen3.8-27B 4-bit, plain | ~20.2 GB | 19.8 tok/s | 15–17 initially, ≥24 after 0.3.0 |
| 1.0.0 | Qwen3.8-27B 4-bit + MTP d3 | — | — | 35–45 |
| 1.1.0 | Qwen4-35B-A3B 4-bit, resident (32/64 GB) | ~2.0 GB | ~200 tok/s | 90–130 |
| 1.1.0 | Qwen4-35B-A3B tiering-stress arm (budget forced below weights) | — | — | ≥4 tok/s @32K |
| 1.2.0 | Flash-Next 125B, 64 GB, 2-bit experts | ~2.5 GB @ ~100% hit | ~150 | **45–60** |
| 1.2.0 | Flash-Next 125B, 32 GB, 32K ctx | ~2.5 GB @ 80% hit | — | **4–7** |
| 1.2.0 | Flash-Next 125B, 32 GB, 128K ctx | — @ ~72% hit | — | **3–5** |
| 1.3.0 | All three models, measured baseline | — | — | gate = prior median |

Prefill is the real wall on 32 GB: one 128-token chunk touches 300–450 distinct experts.

---

## 2. Code-path contract (the hard goal)

> When the engine runs a model it **MUST** use the most efficient and performant code path
> available for that exact model variant on that exact device.

Enforced by four mechanisms: fingerprinting, a registry, measured ranking, and a refusal policy.
The ranking is *reported* during the correctness updates and *gated* from `1.3.0`.

### 2.1 Fingerprint

`ModelFingerprint` is derived from content, not metadata strings:

- **Config keys:** `architectures`, `model_type`, `text_config`, `layer_types`/`layer_type`,
  head counts, `head_dim`, `hidden_size`, `rope_scaling`/`rope_parameters`, sliding-window or
  sparse-attention fields, recurrent/conv/state fields, expert counts and top-k, shared experts,
  PLE/n-gram table fields, hyper-connection streams, loop fields, MTP fields, vocab size and
  tied-embedding flag.
- **Header census:** safetensors tensor names and dtypes disambiguate what config omits:
  presence of `mtp.*`, `ple.*`, `conv1d`, `A_log`, `dt_bias`, `router`, `shared_expert`,
  `hyper_connection`, `loop`, per-module `scales`/`biases` and their shapes.
- **Quant plan:** per module — bits, group size, packing mode, dtype and whether scales/biases
  exist. Built from the actual header, not only `quantization_config`, because uploaded
  checkpoints mix formats.
- **Identity:** `sha256(canonical fingerprint JSON)`; the checkpoint revision is stored beside it
  for floors but is **not** part of code-path selection.

A fingerprint that contains fields the registry does not understand is **novel** and refuses to
run (see 2.5).

### 2.2 Registry and selection

```
registry key = (arch_family, structural_variant, quant_plan_digest,
                gpu_family, metal_version, os_build_major)
registry value = ordered code paths, each with measured results and:
                 introduced_in: <update version>, last_validated_in: <update version>
```

Selection order:

1. Exact architecture + structural variant (e.g. dense-GDN vs looped-GDN).
2. Exact quant plan, including heterogeneous per-module bits. A mixed 2/4 path matches natively;
   it is not "nearest 4-bit".
3. Device feature set: `Apple9`/`Apple10`, Metal version, tensor-op availability.
4. **Fastest measured candidate** for this key in the bench matrix (prefill and decode ranked
   separately; the winner must satisfy both, otherwise the path exposes two kernels).
5. Highest registered version only when performance is within noise.

The engine records and prints the decision:

```
binary       0.3.0
code path    qwen3.8-27b/dense-gdn/affine4@apple9/v1
introduced   1.0.0 · validated 1.0.0
reason       exact fingerprint · 4-bit affine · registered path
             (performance reported; speed gate from 1.3.0)
fallback     none
```

`oxide model plan` shows the same block before loading. `oxide run` refuses if the block would
say `fallback` or `unknown`.

### 2.3 Efficiency proof (reported first, gated from 1.3.0)

- `cargo xtask bench matrix --update <version>` runs **every registered path** for every supported
  quant on the target device: prefill and decode, 4K/32K/128K where applicable.
- Each result is committed under `tests/bench/<update>.json` with binary hash, device, OS,
  thermal state, seeds ≥3, ABBA interleaving and cache state.
- **Updates `0.1.0`–`1.2.0`:** the matrix is report-only. The gate is the correct registered path
  and a green correctness/leak suite.
- **From `1.3.0`:** the default path must be within 2% of the fastest measured candidate and must
  not regress below the model's prior measured median (noise tolerance ±2%). A faster candidate
  that is not the default fails CI.
- Kernel-level microbenches follow the same rule: a new 2/4/6/8-bit kernel is correct and its
  throughput is reported before `1.3.0`; from `1.3.0` it must beat the incumbent on the same
  shape/device table to become the default.

### 2.4 Quantization → kernel mapping

| Bits | Packing (uint32 word) | Decode GEMV candidate | Prefill GEMM candidate | Notes |
|---|---|---|---|---|
| 2 | 16 values/word | wide `uint4` loads, 8 independent accumulators, inline unpack | dequant to fp16/bf16 threadgroup tiles, then `simdgroup_float8x8` | cold-expert tier; memory-bound, minimize unpack ALU |
| 4 | 8 values/word | `uint4` loads + 4 accumulators (measured 97–98% peak) | same dequant + MMA; fusions | default hot-expert tier |
| 6 | 5 values/word + per-tensor tail packing | `uint2`/`ulong` loads + funnel shifts, 6–8 accumulators | dequant once per tile, then MMA | ALU-heavy; never scalar per-value loads |
| 8 | 4 values/word | `uchar4` → `half4` conversion | fp16/bf16 MMA; Metal 4 `matmul2d` candidate on M5 | no exposed integer dot-product; do not assume INT8 tensor cores |
| mixed 2/4 | per-slot descriptor | one slot-table kernel set keyed by slot bits | per-row dequant | eviction tiers share one dispatch surface |

Rules:

- Kernel choice is registered per `(bits, M range, gpu_family)` and ranked by measurement.
- `M ≤ 16` is GEMV (bandwidth-bound); `M ≥ 32` is GEMM (compute-bound). The boundary is measured,
  not fixed.
- KV codecs are selected separately from weight quant: affine 4/8, INT8, TurboQuant family,
  chosen by context length and quality floors.
- Metal 4 tensor ops are capability-gated (`Apple10` + macOS 26.2+); Apple9 always has a
  simdgroup fallback.
- Function constants carry `bits`, `group_size`, `head_dim`, `rope_kind`, `gate_kind`, `dtype`.
  Binary-archive keys include the fingerprint hash so a path change cannot reuse stale code.
- **No per-model duplicate kernels.** Model updates compose shared kernels and add a new kernel
  only when the profile proves the generic one cannot reach the envelope.

### 2.5 Refusal and fallback policy

- Unknown architecture or quant: `model plan` prints the closest paths and the exact unmatched
  fields; `oxide run` exits non-zero.
- Diagnostics-only override: `--force-path <id>` prints a warning and is not available in serve
  mode.
- A generic reference path exists for `0.x` tests and newly onboarded models, but it is marked
  `reference`; selecting it requires `--allow-reference-fallback` and is reported in `/status`.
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

Dependency flow is acyclic: `metal → tensor → kernels → ops → models → engine → {serve,cli,tui,gui}`,
with `io` beside `metal` and `quant` beside `ops`.

New modules:

- `oxide-io::fingerprint` — config + header census → `ModelFingerprint`.
- `oxide-engine::codepath` — registry lookup, selection, measurement records, refusal reports.
- `oxide-models::registry` — code-path registration and per-family graph builders (selection
  resolves to a static graph; no trait objects on the hot path).
- `tests/bench/` — committed matrix results per update.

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

One `Engine` actor per model owns all GPU state and is the sole encoder. A `Scheduler` actor
owns queues and slots. Blocking SSD I/O runs on a bounded pool, never on tokio. HTTP talks to
the engine over bounded `flume` channels. One command queue plus one prefetch queue ordered by
`MTLEvent`.

### 3.4 Metal strategy

- Build-time `metal → .air → .metallib`, embedded via `include_bytes!`; dev mode compiles from source.
- Function constants for `head_dim`, `group_size`, `bits`, `rope_kind`, `gate_kind`, `dtype`.
- `MTLBinaryArchive` keyed by `(os_build, gpu_family, metallib_digest, fingerprint_hash,
  constants_digest)`.
- All PSOs prewarmed at load on background threads; warm time printed.
- Launch list validated against a checked-in signature manifest (no runtime reflection).
- ICB for the 20–40 static-shape tiny kernels; normal encoding for dynamic shapes.
- Fusion order: `rmsnorm_linear`, `rmsnorm_qk`, `rope_kv_quant_write`, `qkv_fused_gemv`,
  `swiglu`, `gdn_conv_scan`, `moe_plan`, `moe_gu/down/combine`, `spec_accept`, `sample_*`.
- GEMV (M ≤ 16) is bandwidth-bound: K-split across 2–4 simdgroups, inline dequant, target ≥80% peak.
- GEMM (M ≥ 32): `simdgroup_float8x8`, 64×64 / 128×64 tiles, K-step 32, double-buffered.
- **Static threadgroup memory ≤ 16 KiB** (validation layer double-counts to the 32 KiB cap);
  dynamic threadgroup memory for large scratch.
- Metal 4 tensor ops (`matmul2d`) only on M5 + macOS 26.2+, capability-gated with fallback.
- ANE is **out of scope for v1** (private API, machine-dependent: +20% on M6 mini, −25% on M5 Pro).

### 3.5 Storage layout

```
~/.oxide/
├── config.toml                 # budget, defaults, server keys
├── models/<name>-oxide/        # repacked slabs (preferred)
│   ├── config.json
│   ├── dense.safetensors
│   ├── experts/layer_NN.slab   # contiguous 16 KiB-aligned experts
│   ├── ple.slab
│   └── manifest.json           # fingerprint, code path, quant plan, residency classes,
│                               # digests, predictor blob
├── cache/
│   ├── experts/<model-hash>/calibration.json
│   ├── kv/                     # spilled KV pages
│   └── pipelines/              # binary archives
└── logs/
~/.cache/huggingface/hub/       # source checkpoints (read-only to us)
```

---

## 4. Update line 0.x — Generic engine

**Scope:** everything model-agnostic: execution, quantization framework, kernel selection,
registry, serving, speculative framework, interfaces, hardening.

### Update 0.1.0 — Foundation [DONE]

**Measured (M3 Max 40c / 64 GB, macOS 27.0.1):** copy 344.6 GB/s = 86% of 400 GB/s peak (gate
passed); Metal Toolchain 27B47 installed; 2 shaders compiled to a 12,314-byte
`default.metallib`; end-to-end fill kernel 64 MiB in 0.210 ms GPU (≈305 GB/s write) with
pipeline compile 48.5 ms; 4-bit GEMV at M=1 387–391 GB/s = 97–98% of peak on 288 MiB of weights
(0.78 ms/iter, median of 5 warmed passes, 2% spread; a cold first run reports ~310 GB/s);
`kernels.lock` digest `0618a06325afdb45`; pipeline archive 20.2 KiB takes cold compile 1.6 ms →
warm 0.2 ms (8.5×, `FailOnBinaryArchiveMiss` proves the hit); 27B shard set (3 shards, 15.0 GiB,
1,532 tensors) maps zero-copy in 10.8 ms (gate <3 s); Qwen4-35B-A3B real config parsed
(40L = 10 attn / 30 GDN, 256 experts × 8, PLE 10.7 GiB streamed); `model plan --ram 32G --ctx
32K` → RESIDENT, 19.9 GiB used of 27.2 GiB budget; Qwen3.8-27B RESIDENT 19.0 GiB; Flash-Next
PARTIAL 33% at 4.9–7.9 tok/s (66% expert hit); 20 GiB buffer measured 5.7 GiB of headroom
reclaimed.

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
- [x] `oxide-cli`: `info`, `model inspect`, `model plan`, `model list`, `bench micro
  copy|mem|fill|gemv`, `bench cache`, `logit info|compare|selftest`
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

### Update 0.2.0 — Execution core (4 weeks)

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
- [ ] Paged KV per-layer K/V planes on GPU
- [x] Deterministic host RNG + stateless derive a GPU kernel can reproduce
- [ ] GPU RNG parity kernel test
- [x] `oxide run` with token streaming on the reference path
- [ ] Golden harness: `logit_dump`/`logit_compare` wired into tests

**Exit gates (functional)**
- [x] 2-layer fp32 pure-attention fixture: every op matches the CPU reference
- [ ] Greedy continuation deterministic across runs and host/GPU RNG paths
- [x] Fingerprints for the three target fixtures are stable and round-trip
- [x] Unknown fingerprint refuses to run with a field-level mismatch report
- [ ] RSS within the ledger ±2%

### Update 0.3.0 — Quantization and kernel framework (4–5 weeks)

**Steps**
- [ ] Affine 2/4/6/8 pack/unpack, per-module quant plan (heterogeneous bits supported)
- [ ] GEMV (M ≤ 16) and GEMM (M ≥ 32) candidates per quant, with a measured candidate registry
- [ ] Split-K GEMV, double-buffered GEMM, ICB replay, residency sets, PSO archives
- [ ] `KvCodec` trait (`encode`, `decode_tile`, `slice`, `concat`, `reserve`, `batch`)
- [ ] Affine 4/8 KV, INT8 KV (bf16 queries), TurboQuant family (MSE/Polar/PolarProd/Prod/Split)
- [ ] Fused rotate+quantize on KV write; dequant inside attention
- [ ] Fusions: `rmsnorm_linear`, `rmsnorm_qk`, `rope_kv_quant_write`, `qkv_fused_gemv`, `swiglu`
- [ ] Metal 4 `matmul2d` capability gate + Apple9 simdgroup fallback
- [ ] `xtask bench matrix` for kernel candidates; results in `tests/bench/0.3.0.json`

**Exit gates (functional; throughput is reported)**
- [ ] Every quant is functionally correct and its measured throughput is recorded in the matrix
- [ ] Claimed-bitwise kernels verified bitwise; reassociated paths gated by a floor file
- [ ] KV codecs pass their KL floors at 16K/32K/128K
- [ ] Default kernel is the registered candidate; speed ranking is reported (gated from 1.3.0)
- [ ] PSO archive round-trip verified; cold and warm start times reported

### Update 0.4.0 — Serving, scheduling, reasoning, loop executor (4 weeks)

**Steps**
- [ ] Server: OpenAI, Anthropic, Ollama; SSE; tool calls; `/status`, `/metrics`
- [ ] Slots + 30 ms turn quantum + prefix cache + continuous batching v1
- [ ] `POST /v1/draft` prefill-ahead + checkpoint restore
- [ ] Reasoning: `think` detection, token budget, forced close, `reasoning` vs `content` streams
- [ ] Post-thinking KV policy: keep / prune / drop-and-reprefill
- [ ] Encrypted reasoning round-trip (Fernet-equivalent, 0600 key in `~/.oxide`)
- [ ] Layer-schedule executor: `LoopSpec { start_layer, end_layer, passes, mixers, halt_policy }`
      with per-pass KV/state indices (mechanism only; model updates bind it)
- [ ] Dynamic halting by confidence/entropy

**Exit gates (functional; latency/throughput reported)**
- [ ] Reasoning budget enforced; no leakage into `content`
- [ ] Four concurrent 4K requests stay isolated: no cross-request KV, state or prefix leakage
- [ ] `/v1/draft` restores the checkpoint and yields an identical continuation
- [ ] A synthetic 2-pass loop matches manually unrolled execution bitwise

### Update 0.5.0 — Speculative decoding framework (3 weeks)

**Steps**
- [ ] `Proposer` trait + `Verifier` enum (Exact default; Typical/TokenV3 opt-in)
- [ ] NGram proposer (suffix tree, min-match, backoff)
- [ ] Draft-model proposer
- [ ] MTP framework: head layout, separately quantized draft LM head, depth 1–3
- [ ] `BlockProposer` (DFlash/DFlash2/DSpark) with per-position top-N + transition scores
- [ ] KFlash-style best-first tree, ancestor mask, tree attention
- [ ] Tree budget controller from a measured per-row cost table
- [ ] Device-side accept (`spec_accept`) with no host sync
- [ ] Greedy tail mode

**Exit gates (exactness; speedup reported)**
- [ ] Exact-mode TV distance < 1e-3 over 1e6 samples; product sampler matches plain decode
- [ ] `--spec 0` is byte-identical to plain decode on the reference path
- [ ] A synthetic MoE tree accepts only verified tokens; speedup is reported
- [ ] `spec_accept` produces no host synchronization in the trace

### Update 0.6.0 — Interfaces and packaging (4 weeks)

**Steps**
- [ ] TUI: stream pane with collapsible reasoning, tok/s + ITL sparkline, acceptance per depth,
      MoE hot/cold hit rate, SSD bytes/token, stall ms, memory widget, context slider, KV tiers,
      thermal state, GPU busy %, model picker, prompt editor
- [ ] Tauri 2 GUI: typed IPC from `oxide-engine::metrics`, model manager, chat, spec-tree
      visualizer, memory/expert dashboard, 32K/128K slider, first-run warning for >20 GB downloads
- [ ] `aarch64-apple-darwin` only; codesign, hardened runtime, notarize, DMG, Homebrew cask

**Exit gates (product UX, not model throughput)**
- [ ] 60 fps at a 20k-token transcript; <1% CPU overhead
- [ ] Fresh install → first token < 3 min; notarized

### Update 0.7.0 — Hardening (continuous)

**Steps**
- [ ] Crash-safe cache recovery, cancellation, jetsam handling
- [ ] Thermal backoff
- [ ] Fuzz config/safetensors/slab/fingerprint parsers
- [ ] 24 h soak
- [ ] CI: golden logits + floors + fuzz + bench matrix freshness
      (speed regression budgets activate at `1.3.0`)

**Exit gates**
- [ ] 24 h soak with no leak, no stale lease, no ledger drift
- [ ] Fuzz targets clean for 1e6 iterations
- [ ] Any regression beyond a quality floor fails CI

---

## 5. Update 1.0.0 — Qwen3.8-27B

**Family:** Qwen3.8 dense hybrid (attention + GDN). **Path id:**
`qwen3.8-27b/dense-gdn/affine{2,4,6,8}@apple{9,10}/vN`.

**Known structure:** 64L = 16 attention / 48 recurrent, GQA 24Q/4KV, head_dim 256, ~25.9B
params, 17.0 GiB at 4-bit.

**Variants covered:** MLX 2/4/6/8-bit; fine-tunes, abliterated and re-uploads with the same
architecture and vocab; MTP checkpoints (patch); Looped-Qwen3.8-27B (separate structural variant
`dense-gdn-loop` using the `0.4.0` loop executor).

**Why first:** the simplest target. It establishes GDN and the dense execution path before
Qwen4 adds MoE + PLE and Flash-Next adds 512-expert tiering. Gates are correctness, tests, leaks
and no harmful changes; performance is measured and reported, not gated.

### Step 1 — Fingerprint and variant matrix
- [ ] Verify 64L = 16 attention / 48 recurrent, GQA 24Q/4KV, head_dim 256, hidden size, vocab
- [ ] Quant census: per-module bits/group, detect 2/4/6/8-bit and mixed releases
- [ ] Detect `mtp.*` heads, loop fields, tied embeddings, fine-tune vocab changes
- [ ] Register path ids and fixtures for each supported variant

**Gate:** every supported HF release variant resolves to a registered path; everything else
refuses with a mismatch report.

### Step 2 — Correctness
- [ ] Embedding, GQA (24Q/4KV, head_dim 256), QK-Norm, RoPE/YaRN, SwiGLU
- [ ] GDN layers: depthwise conv1d + delta-rule chunked scan (prefill) + recurrent step
      (decode), fp32 state
- [ ] Tokenizer + sampler wired; `oxide run` streams
- [ ] Golden logits vs `mlx-lm` on 192 rows × 3 prompts

**Gate:** top-1 agreement ≥ 99.5%; mean KL ≤ 1e-3; greedy 200 tokens byte-identical on 8
prompts; sampler unit tests cover every mode.

### Step 3 — Execution, KV and long context
- [ ] Paged KV: 64-token pages, per-layer K/V planes, block table, prefix hash + refcounts
- [ ] KV codec selection (affine 4/8, INT8) with quality floors at 16K/32K/128K
- [ ] Deterministic RNG shared by host and GPU; full sampler set
- [ ] 32K default, 128K opt-in; RAM/context trade-off visible before load
- [ ] Checkpoint/restore and cancellation; no torn KV state

**Gate:** cached vs uncached prefix logits are identical; a 128K run completes with correct
logits; ledger closes ±2%; no stale leases/KV pages; over-budget models refuse.

### Step 4 — Performance work (reported, not gated)
- [ ] Fusions: `rmsnorm_linear`, `rmsnorm_qk`, `qkv_fused_gemv`, `rope_kv_quant_write`, `swiglu`
- [ ] Split-K GEMV and prefill GEMM tuning for the 27B shapes
- [ ] Measured candidate ranking; commit `tests/bench/1.0.0.json`
- [ ] Record decode tok/s, prefill tok/s, TTFT, RSS for 32/64 GB

**Gate:** none for speed. The matrix is committed and the correct path is selected. The
fastest-path and no-regression gates activate at `1.3.0`.

### Step 5 — Advanced (patch releases 1.0.x)
- [ ] `1.0.1` — MTP d1–3 wiring; exactness and quality checks
- [ ] `1.0.2` — speculative decode: n-gram + MTP candidates; exact verification
- [ ] `1.0.3` — `dense-gdn-loop` structural variant (Looped-Qwen releases)
- [ ] Optional loop variant binds the `0.4.0` loop executor

**Gates (correctness/exactness only):** 3-pass loop == manually unrolled 72-layer execution
bitwise; `--spec 0` matches the previous patch bitwise; exact-mode TV < 1e-3. Accept rate and
speed are reported, not gated.

### Update gate (functional)
- [ ] All supported variants pass their quality floors; `tests/bench/1.0.0.json` committed
- [ ] `model plan` within 15% of measured for 32/64 GB (estimator accuracy)
- [ ] Correct path selected with no fallback on M3 Max and M5
- [ ] Leak checks: RSS stable over 2,048 decode tokens; KV/buffer refcounts balance
- [ ] No harmful changes: every previously covered path's tests and floors stay green
- [ ] `cargo xtask ci` green

---

## 6. Update 1.1.0 — Qwen4-35B-A3B

**Family:** Qwen4 MoE hybrid (attention + GDN) with PLE. **Path id:**
`qwen4-35b-a3b/moe-256x8-gdn/affine{2,4,6,8}-mixed@apple{9,10}/vN`.

**Known structure:** 40L = 10 attention + 30 GDN, 256 experts × 8 active, head_dim 256,
hidden 2048, vocab 248320, PLE ~10.7 GiB, hyper-connections.

**Variants covered:** 4-bit; 6/8-bit; mixed 2-bit cold / 4-bit hot; fine-tunes and re-uploads
with the same architecture (path parameterized by vocab/tokenizer); MTP checkpoints (patch
release). A genuinely different layer schedule (e.g. looped) is a new structural variant.

**Builds on:** `1.0.0` GDN and the dense execution path. This update adds MoE routing, PLE
streaming, hyper-connections and expert tiering. Gates are correctness, tests, leaks and no
harmful changes; tiering hit rate and throughput are reported, not gated.

### Step 1 — Fingerprint and quant matrix
- [ ] Verify layer schedule, expert count/top-k, shared experts, PLE fields, hyper-connections
- [ ] Quant plan for 4-bit, 6/8-bit and mixed 2-bit cold / 4-bit hot releases
- [ ] PLE classified `StreamOnly` (never resident); row-cache sizing in the manifest
- [ ] Register `moe-256x8-gdn` path and mixed-precision variant

**Gate:** all supported releases resolve; PLE footprint and row-cache policy reported pre-load.

### Step 2 — Correctness
- [ ] `moe_router` top-8, deterministic `moe_plan` (no atomics), indirect grids
- [ ] `moe_gu` / `moe_down` / `moe_combine` for 1–32 rows
- [ ] Hyper-connection mix kernels, fused into the up projection where possible
- [ ] GDN reused from `1.0.0`: conv1d + chunked scan + recurrent step, fp32 state
- [ ] Attention stack (GQA, QK-Norm, RoPE) for the 10 attention layers
- [ ] PLE streaming through a host row cache
- [ ] Golden logits vs the reference arm

**Gate:** top-1 ≥ 99.5%; mean KL ≤ 1e-3 on 192 rows × 3 prompts at 4-bit.

### Step 3 — Residency and tiering correctness
- [ ] `ExpertStore` + `ExpertArena`: 16 KiB slots, `slot_of[]`, chunks ≤ `maxBufferLength`
- [ ] One kernel set for resident + streamed experts (slot-table addressing, per-slot bits)
- [ ] Resident-first / streamed-last group ordering
- [ ] ARC cache (protected decode segment, pass-through prompt segment)
- [ ] Prefetch: EMA hot set + Markov co-activation + optional router-shadow predictor
- [ ] 32 `pread` readers, `F_NOCACHE`, whole-page reads, double-buffered staging, `MTLEvent`
- [ ] Governor: budget ledger + admission control; refuse rather than swap
- [ ] `oxide model pack` → slab format + `manifest.json`

**Gate (functional):** a forced-small-budget run (budget below weights) completes without
deadlock; streamed and resident arms produce the same top-1/KL where comparable; eviction only
drops slots, never writes back; no stale leases or orphaned slots; expert hit rate and p99 stall
are reported, not gated.

### Step 4 — Performance work (reported, not gated)
- [ ] Mixed 2/4-bit per-slot kernels and dequant paths ranked by measurement
- [ ] PLE n-gram table row cache; expert-aware prefill chunking
- [ ] Prefill and decode candidate matrix for 32 GB and 64 GB
- [ ] Memory widget: pre-load verdict + post-load ledger, 2 Hz, CLI/TUI/Tauri
- [ ] Commit `tests/bench/1.1.0.json` with tok/s, TTFT, hit rate, RSS

**Gate:** none for speed. The matrix is committed and the correct path is selected.

### Step 5 — Advanced (patch releases 1.1.x)
- [ ] `1.1.1` — 6-bit and 8-bit variants, mixed 2/4 tuning
- [ ] `1.1.2` — MTP/speculative wiring; exact verification and quality checks
- [ ] `1.1.3` — 128K context policy and KV tiering
- [ ] Optional loop variant if a Qwen4 looped release appears (bind the `0.4.0` loop executor)

**Gate (functional):** exact-mode TV < 1e-3; `--spec 0` identity; loop bitwise where claimed;
MoE spec arm verifies every accepted token. Speed and accept rate are reported, not gated.

### Update gate (functional)
- [ ] All supported variants pass their quality floors; `tests/bench/1.1.0.json` committed
- [ ] `model plan` within 15% of measured for 32/64 GB
- [ ] Correct path selected with no fallback on M3 Max and M5
- [ ] Leak checks: RSS stable over 2,048 decode tokens; slot/lease/refcount balance
- [ ] No harmful changes: `1.0.0` 27B tests and floors stay green
- [ ] `cargo xtask ci` green

---

## 7. Update 1.2.0 — Qwen3.8-Flash-Next

**Family:** Qwen3.8 Flash-Next (125B total, ~6B active). **Path id:**
`qwen3.8-flash-next/moe-512x10-hc4-sparse/affine{2,4}-mixed@apple{9,10}/vN`.

**Known structure:** 48L = 12 attention + 36 recurrent, 512 experts × 10, weights 103.4 GiB
(pinned 3.3 / experts 70.3 / PLE 29.8), sparse attention past 2K, 4-stream hyper-connections.

**Builds on:** `1.1.0` MoE/tiering. This update adds 512-expert scale, sparse attention, 4-stream
hyper-connections and the 32K↔128K governor. Gates remain functional.

### Step 1 — Fingerprint verification
- [ ] Confirm 512 experts × 10 and the layer schedule from the checkpoint tensors
- [ ] Sparse-attention pattern, 4-stream hyper-connection layout
- [ ] PLE 29.8 GiB `StreamOnly` row cache
- [ ] Register `moe-512x10-hc4-sparse`; enumerate 2-bit, 4-bit and mixed releases

**Gate:** fingerprint matches the live checkpoint census; unsupported releases refuse.

### Step 2 — Correctness
- [ ] Sparse attention past 2K, hyper-connection streams, PLE row cache, router top-10
- [ ] Mixed-precision expert policy (`--cold-bits 2 --hot-bits 4`)
- [ ] Golden logits against the reference arm at short and 32K context

**Gate:** top-1 ≥ 99.5% / mean KL ≤ 1e-3 on short context; long-context floor per
`tests/floors`; greedy identity on fixed prompts.

### Step 3 — Extreme tiering correctness
- [ ] Expert-aware prefill chunking (128-token chunk touches 300–450 experts)
- [ ] ARC + prefetch policy for 32 GB; EXPERTDEC-style verify staging (rows 2..8 near-free)
- [ ] SSD admission control; deadlock-free eviction under pressure
- [ ] `oxide model pack` with mixed-precision slabs

**Gate (functional):** a simulated 32 GB run completes and matches the 64 GB arm's logits within
the long-context floor; no deadlock, corruption or stale lease; expert bytes/token, hit rate and
p99 stall are reported, not gated.

### Step 4 — Context governor correctness
- [ ] 32K ↔ 128K live re-plan; evict experts, never KV
- [ ] Visible RAM/context trade-off in CLI/TUI/GUI
- [ ] Checkpoint/restore across a context switch

**Gate (functional):** a context switch preserves KV/state and yields an identical continuation;
ledger closes ±5%; switch latency is reported, not gated.

### Step 5 — Advanced (patch releases 1.2.x)
- [ ] `1.2.1` — MTP/speculative tree; exact verification
- [ ] `1.2.2` — 4-stream hyper-connection fusions
- [ ] `1.2.3` — 64 GB arm

**Gate (functional):** speculative tree verifies every accepted token and `--spec 0` is
identical; HC fusions match the unfused path bitwise where claimed. Speed and accept rate are
reported, not gated.

### Update gate (functional)
- [ ] All supported variants pass their quality floors; `tests/bench/1.2.0.json` committed
- [ ] Correct path selected with no fallback on M3 Max and M5
- [ ] Leak checks: RSS stable over 2,048 decode tokens; slot/lease/refcount balance
- [ ] No harmful changes: `1.0.0` and `1.1.0` tests and floors stay green
- [ ] `cargo xtask ci` green

---

## 8. Update 1.3.0 — Cross-model optimization (speed gates)

**Prerequisite:** `1.0.0`, `1.1.0` and `1.2.0` are functionally complete and green. All three
models run correctly; this is the first update where performance is a gate.

**Purpose:** re-check each covered model, improve its code path, and freeze the result as a
minimum that later changes cannot regress. The minimum is the model's own prior measured result,
not a hand-picked target.

### Step 1 — Freeze the baseline
- [ ] Run `xtask bench matrix` on all three models, every supported quant, 4K/32K/128K where
      applicable, on M3 Max 40c / 64 GB and the 32 GB arm
- [ ] ≥3 seeds, ABBA interleaving, pinned binary/commit, declared cache state, recorded thermal
      state
- [ ] Commit `tests/bench/1.3.0-baseline.json`
- [ ] Define the speed minimum per `(model, quant, context, metric)` as the baseline median,
      with a ±2% noise tolerance
- [ ] Record at least: decode tok/s, prefill tok/s, TTFT, p99 miss stall, 32K↔128K switch time,
      RSS, expert hit rate, spec tokens/cycle

**Gate:** baseline committed and reproducible; every later measurement is compared against this
file, not against memory.

### Step 2 — Per-model optimization tracks
- [ ] **27B:** fusions, split-K GEMV, prefill GEMM tuning, KV codec choice, spec tree
- [ ] **Qwen4:** mixed 2/4 kernels, PLE row cache, expert-aware prefill chunking, routing and
      prefetch policy
- [ ] **Flash-Next:** sparse attention, 4-stream HC fusions, tiering/prefetch, 64 GB arm
- [ ] Every candidate is A/B measured on the same protocol; keep only a measured win

**Gate:** each track either improves at least one primary metric or publishes a ceiling analysis
explaining why the baseline is already at the bandwidth/compute limit.

### Step 3 — Speed gates (the new contract)
- [ ] Decode, prefill, TTFT, p99 stall and context-switch time are **≥ baseline − 2%** for every
      model, quant and context
- [ ] The default path is within **2% of the fastest measured candidate** (selection gate now
      active)
- [ ] Quality floors are unchanged; no top-1/KL regression
- [ ] Leak and RSS checks are unchanged
- [ ] A change that lowers any gated metric fails CI
- [ ] The new measured median becomes the minimum for the next update

### Step 4 — Patch releases 1.3.x
- [ ] `1.3.1` — 27B follow-up optimizations
- [ ] `1.3.2` — Qwen4 follow-up optimizations
- [ ] `1.3.3` — Flash-Next follow-up optimizations
- [ ] Each patch is held to the same baseline or better

### Update gate
- [ ] Baseline committed; every gated metric ≥ baseline − noise
- [ ] Fastest-path selection proven for each model/quant
- [ ] Changelog reports achieved % of peak and delta vs baseline per model
- [ ] `cargo xtask ci` green, including the new speed gate

---

## 9. Update 1.4.0+ — Future models and architecture expansion

Every new **architecture** gets its own `1.x.0` minor update, starting at `1.4.0` (the `1.3.0`
slot is the optimization update). Every new **variant** (fine-tune, quant, re-upload) is a patch
release in its parent update and is handled by fingerprint + quant dispatch.

### Onboarding protocol (required for a new model update)

1. **Census:** fetch `config.json` + safetensors headers; run `oxide model plan` to emit the
   fingerprint and unmatched fields.
2. **Path spec:** layer schedule, attention/recurrent rules, routing/state layout, quant plan,
   KV plan, streaming policy.
3. **Kernel map:** which existing kernels compose the path; which new kernels are required and
   why the shared ones cannot reach the envelope.
4. **Envelope:** measured ceiling and target tok/s, TTFT, hit rate, stalls for 32 GB and 64 GB
   (reported, not gated).
5. **Floors:** reference logits, top-1/KL bounds, greedy checks.
6. **Registration:** path id, fixtures, bench matrix entry.
7. **Functional gate:** floors green; correct path selected with no fallback; no leaks; ledger
   within ±2%; refusal on unsupported; no regression on previously covered models.
8. **Speed policy:** once the model's first baseline is committed, the `1.3.0` no-regression and
   fastest-path gates apply to every later change.

### Backlog (not committed)

| Candidate | Trigger | Update |
|---|---|---|
| Another Qwen4 size / A-variant | new expert count or layer schedule | new `1.x.0` |
| Looped-Qwen variants | loop fields in fingerprint | structural variant patch in 1.0/1.1/1.2 |
| DeepSeek-style MLA | new attention/state layout | new `1.x.0` |
| Llama / Mistral / Gemma families | new architecture | new `1.x.0` |
| New Apple GPU family (M6+) | new `gpu_family` | `0.x` kernel matrix + every model re-validated |
| New quant mode (e.g. MXFP4) | new packing/dtype | `0.3.x` quant framework + model patches |

---

## 10. Mapping from the old phase plan

| Old phase | New update |
|---|---|
| Phase 0 Foundation | **0.1.0** (kept verbatim, complete) |
| Phase 1 27B forward pass | **1.0.0** |
| Phase 2 Kernels + KV quantization | **0.3.0** (generic) + 1.0.x / 1.1.x / 1.2.x (model tuning) |
| Phase 3 Reasoning, Loop, serving | **0.4.0** (generic mechanism) + 1.0.3 / 1.1.3 / 1.2.1 (binding) |
| Phase 4a Qwen4-35B-A3B | **1.1.0** |
| Phase 4b Flash-Next | **1.2.0** |
| Phase 5 Speculative suite | **0.5.0** (framework) + 1.0.2 / 1.1.2 / 1.2.1 (heads/wiring) |
| Phase 6 TUI | **0.6.0** |
| Phase 7 GUI + packaging | **0.6.0** |
| Phase 8 Hardening | **0.7.0** + per-model floors |
| Post-model performance pass | **1.3.0** (speed gates from measured baselines) |

---

## 11. Cross-update gates and benchmark protocol

### Functional gate (updates 0.1.0–1.2.0, and all model onboarding)

- **Quality:** floors per `(model, revision, quant, device)`; top-1/KL and greedy checks green.
  A kernel change that touches a model path must pass that model's floor.
- **Golden logits:** `tests/golden/` (not committed as artifacts); dumps use the OXL1 format and
  `oxide logit compare --floor`.
- **Tests:** unit, integration, `proptest` tails/odd shapes, `insta` CLI snapshots, `cargo miri`
  on safe crates, `cargo xtask ci`.
- **Leaks:** RSS stable over 2,048 decode tokens (±2%); no stale buffer lease, KV page, slot or
  refcount; idle release returns to baseline; 24 h soak at hardening.
- **Harmful changes:** every previously covered model's tests and floors stay green; no silent
  fallback; refusal paths still refuse; pack/slab/fingerprint parsers fuzz clean.
- **Selection:** the engine selects the correct registered path and prints it; no fallback on
  M3 Max or M5. Speed ranking is reported, not gated before `1.3.0`.
- **Estimator:** `model plan` within 15% of measured memory; ledger closes ±2%.

### Performance gate (from 1.3.0)

- **Baseline:** `tests/bench/1.3.0-baseline.json` is the minimum, per model/quant/context/metric.
- **No regression:** every gated metric ≥ baseline − 2% (decode, prefill, TTFT, p99 stall,
  context switch). A decrease is a failure, not a note.
- **Fastest path:** the default path is within 2% of the fastest measured candidate.
- **Quality unchanged:** the speed work must not move a quality floor.
- **Protocol:** pinned binary + commit, interleaved ABBA arms, ≥3 seeds, declared prompt-cache
  state, recorded thermal state, raw logs published, no cross-version comparisons without
  re-running both arms.
- **Matrix:** every registered path, every supported quant, prefill and decode, committed under
  `tests/bench/<update>.json`. Reporting-only before `1.3.0`; gating from `1.3.0`.

### Other gates

- **Fixtures:** every supported release adds `tests/fixtures/<id>/config.json` plus an optional
  header census; CI never hits the network.
- **Refusal gate:** zero silent fallbacks in CI; `oxide model plan` must show a path for every
  fixture in the supported matrix.
- **Version gate:** an update tag requires the bench matrix and floors for that exact version.
- **UI gate:** 60 fps / <1% CPU / install time are product-responsiveness gates, distinct from
  model throughput; they do not gate model updates.

---

## 12. Risks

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
| **27B-first schedule** | `1.0.0` proves GDN + dense; `1.1.0` adds MoE + PLE; `1.2.0` adds 512-expert tiering | `1.0.0` correctness gate |
| **Code-path sprawl** | registry + shared kernel set; new kernel only with a profile proof | kernel matrix gate |
| **Selection drift** | bench matrix re-runs; default within 2% of fastest | active from 1.3.0 |
| **Variant misdetection** | header census + field-level refusal report + fixture per release | refusal gate |
| **Heterogeneous quants** | per-module quant plan, slot-table bits descriptor | mixed-quant floors |
| Scope | update gates are binary; no vision/audio/diT/training | — |

---

## 13. Reference adaptations (verified)

| Source | Adopt | Avoid |
|---|---|---|
| mtplx | sealed launch list, buffer roles, verify-row quantization, exact residual correction | ObjC runtime swizzling of MLX |
| Strata | deterministic `moe_plan`, 16 KiB arena, resident-first, suffix drafter, event-ordered prefetch | env-flag sprawl |
| splash | `ExpertStore`/ARC, `F_NOCACHE` page reads, slot-table kernels, `MTLResidencySet`, KV tiering | private ANE in critical path |
| mlx-serve | op-family kernel layout, digests, acceptance policies | libmlx linkage, multi-engine ABI |
| omlx | KV codec slice/concat/batch, RAM-fraction write-behind, lease lifetime | MLX nanobind extensions |
| kapitsa | KFlash tree verify, slots + turn lock + `/v1/draft`, logit floors, Metal 4 gating | knob sprawl |
