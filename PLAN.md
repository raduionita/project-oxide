# Oxide — Implementation Plan

A native Rust + Metal LLM inference engine for Apple Silicon (M3/M4/M5), designed to run
large models on machines that cannot hold them.

**Status legend:** `[ ]` todo · `[~]` in progress · `[x]` done · `[!]` blocked
**Golden rule:** a phase is done only when its *exit gates* are measured, not when the code compiles.

---

## 0. Locked decisions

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

### Performance envelope (measured/derived, M3 Max 400 GB/s)

| Workload | Resident bytes/token | Ceiling | Plan target |
|---|---|---|---|
| Qwen3.8-27B 4-bit, plain | ~20.2 GB | 19.8 tok/s | 15–17 |
| Qwen3.8-27B 4-bit + MTP d3 | — | — | 35–45 |
| Qwen4-35B-A3B 4-bit, resident | ~2.0 GB | ~200 tok/s | 90–130 |
| Flash-Next 125B, 64 GB, 2-bit experts | ~2.5 GB @ ~100% hit | ~150 | **45–60** |
| Flash-Next 125B, 32 GB, 32K ctx | ~2.5 GB @ 80% hit | — | **4–7** |
| Flash-Next 125B, 32 GB, 128K ctx | — @ ~72% hit | — | **3–5** |

Prefill is the real wall on 32 GB: one 128-token chunk touches 300–450 distinct experts.

---

## 1. Architecture

### 1.1 Workspace

```
Oxide/
├── PLAN.md  AGENTS.md  README.md  rust-toolchain.toml
├── metal/{common,norms,rope,quant,qmm,attention,moe,gdn,ssm,sample,spec,kv,hc,bench}/
├── crates/
│   ├── oxide-metal/     device, queue, buffers, heaps, residency sets, PSO cache,
│   │                    binary archives, ICB, timing, objc2-metal wrappers
│   ├── oxide-tensor/    DType, Shape, Strides, TensorView, quant metadata
│   ├── oxide-io/        safetensors mmap, config, tokenizer, model index, slab packer,
│   │                    SSD reader pool (pread/F_NOCACHE), LoadEstimate
│   ├── oxide-kernels/   build.rs (metal → metallib), signature manifest, digests
│   ├── oxide-ops/       op traits, CPU reference, Metal impls, variant selection
│   ├── oxide-quant/     affine 2/4/6/8, KV codecs, calibration
│   ├── oxide-models/    qwen38, qwen38_flashnext, qwen4_moe
│   ├── oxide-engine/    graph, KV, scheduler, slots, sampler, speculative, reasoning,
│   │                    governor, metrics
│   ├── oxide-serve/     axum: OpenAI / Anthropic / Ollama
│   ├── oxide-cli/       run, serve, bench, model inspect|plan|list|pull|pack
│   ├── oxide-tui/       ratatui
│   └── oxide-gui/       Tauri 2
├── xtask/               metallib, kernel digests, floors, bench orchestration
└── tests/{floors,golden,fixtures}/
```

Dependency flow is acyclic: `metal → tensor → kernels → ops → models → engine → {serve,cli,tui,gui}`,
with `io` beside `metal` and `quant` beside `ops`.

### 1.2 Data path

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

### 1.3 Threading

One `Engine` actor per model owns all GPU state and is the sole encoder. A `Scheduler` actor
owns queues and slots. Blocking SSD I/O runs on a bounded pool, never on tokio. HTTP talks to
the engine over bounded `flume` channels. One command queue plus one prefetch queue ordered by
`MTLEvent`.

---

## 2. Metal strategy

- Build-time `metal → .air → .metallib`, embedded via `include_bytes!`; dev mode compiles from source.
- Function constants for `head_dim`, `group_size`, `bits`, `rope_kind`, `gate_kind`, `dtype`.
- `MTLBinaryArchive` keyed by `(os_build, gpu_family, metallib_digest, constants_digest)`.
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

---

## 3. Storage layout

```
~/.oxide/
├── config.toml                 # budget, defaults, server keys
├── models/<name>-oxide/        # repacked slabs (preferred)
│   ├── config.json
│   ├── dense.safetensors
│   ├── experts/layer_NN.slab   # contiguous 16 KiB-aligned experts
│   ├── ple.slab
│   └── manifest.json           # residency classes, quant, digests, predictor blob
├── cache/
│   ├── experts/<model-hash>/calibration.json
│   ├── kv/                     # spilled KV pages
│   └── pipelines/              # binary archives
└── logs/
~/.cache/huggingface/hub/       # source checkpoints (read-only to us)
```

---

## 4. Phases

### Phase 0 — Foundation (2 weeks)

**Measured so far (M3 Max 40c / 64 GB, macOS 27.0.1):** copy 344.6 GB/s =
86% of 400 GB/s peak (gate passed); Metal Toolchain 27B47 installed; 2 shaders
compiled to a 12,314-byte `default.metallib`; end-to-end fill kernel 64 MiB in
0.210 ms GPU (≈305 GB/s write) with pipeline compile 48.5 ms; 4-bit GEMV at M=1
387–391 GB/s = 97–98% of peak on 288 MiB of weights (0.78 ms/iter, median of 5
warmed passes, 2% spread; a cold first run reports ~310 GB/s, so the bench warms
up before timing; gate ≥75% passed, output verified); `kernels.lock` digest `0618a06325afdb45`; pipeline archive
20.2 KiB takes cold compile 1.6 ms → warm 0.2 ms (8.5×, `FailOnBinaryArchiveMiss`
proves the hit); 27B shard set (3 shards, 15.0 GiB, 1,532 tensors) maps zero-copy
in 10.8 ms (gate <3 s); Qwen4-35B-A3B real config parsed (40L = 10 attn / 30 GDN,
256 experts x 8, PLE 10.7 GiB streamed); `model plan --ram 32G --ctx 32K` →
RESIDENT, 19.9 GiB used of 27.2 GiB budget; Qwen3.8-27B RESIDENT 19.0 GiB;
Flash-Next PARTIAL 33% at 4.9–7.9 tok/s (66% expert hit); 20 GiB buffer measured
5.7 GiB of headroom reclaimed.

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

### Phase 1 — 27B forward pass (4–5 weeks)

- [ ] 1a: pure-attention fixture (2 layers, fp32, random weights) with per-op golden tests
- [ ] 1b: Qwen3.8-27B: embedding, GQA (24Q/4KV, head_dim 256), QK-Norm, RoPE/YaRN, SwiGLU
- [ ] 1b: GDN layers — depthwise conv1d + delta-rule chunked scan (prefill) + recurrent step (decode), fp32 state
- [ ] Paged KV: 64-token pages, per-layer K/V planes, block table, prefix hash + refcounts
- [ ] Sampler: greedy, temperature, top-k, top-p, min-p, repetition penalty, stop sequences
- [ ] Deterministic RNG shared by host and GPU
- [ ] `oxide run` with token streaming

**Gates**
- [ ] Top-1 agreement ≥ 99.5% vs `mlx-lm` on 192 rows × 3 prompts; mean KL ≤ 1e-3
- [ ] Greedy 200 tokens byte-identical on 8 prompts
- [ ] Decode ≥ 15 tok/s; TTFT 4K ≤ 3.0 s; RSS within ledger ±2%

### Phase 2 — Kernels + KV quantization (4–5 weeks)

- [ ] Fusions: `rmsnorm_linear`, `rope_kv_quant_write`, `qkv_fused_gemv`, `swiglu`
- [ ] Split-K GEMV, double-buffered GEMM, ICB replay, residency sets, PSO archives
- [ ] `KvCodec` trait (`encode`, `decode_tile`, `slice`, `concat`, `reserve`, `batch`)
- [ ] Affine 4/8 KV, INT8 KV (bf16 queries), TurboQuant family (MSE/Polar/PolarProd/Prod/Split)
- [ ] Fused rotate+quantize on KV write; dequant inside attention
- [ ] Optional W8A8 prefill path, off by default

**Gates**
- [ ] 27B 4-bit ≥ 24 tok/s decode, ≥ 900 tok/s prefill @4K
- [ ] TurboQuant 4×: mean next-token KL ≤ 2e-3 @16K; HumanEval-50 / GSM8K-100 within 1 pt
- [ ] Claimed-bitwise kernels verified bitwise; reassociated paths gated by a floor file
- [ ] `xtask bench matrix` emits M3/M4/M5 table

### Phase 3 — Reasoning, Loop, serving spine (4 weeks)

- [ ] `<think>` detection, token budget, forced close, `reasoning` vs `content` streams
- [ ] Post-thinking KV policy: keep / prune / drop-and-reprefill
- [ ] Encrypted reasoning round-trip (Fernet-equivalent, 0600 key in `~/.oxide`)
- [ ] `LoopSpec { start_layer, end_layer, passes, mixers, halt_policy }` with per-pass KV/state indices
- [ ] Dynamic halting (confidence/entropy)
- [ ] Server: OpenAI, Anthropic, Ollama; SSE; tool calls; `/status`, `/metrics`
- [ ] Slots + 30 ms turn quantum + prefix cache + continuous batching v1
- [ ] `POST /v1/draft` prefill-ahead + checkpoint restore

**Gates**
- [ ] Reasoning budget enforced; no leakage into `content`
- [ ] 3-pass loop == manually unrolled 72-layer execution, bitwise
- [ ] 4 concurrent 4K requests ≥ 2.5× single-request aggregate; TTFT p99 < 2× single
- [ ] `/v1/draft` cuts TTFT for a 2K typed draft by ≥ 50%

### Phase 4 — MoE + adaptive RAM/SSD tiering (5–6 weeks)

**4a — Qwen4-35B-A3B**
- [ ] `moe_router` (top-8), deterministic `moe_plan` (no atomics), indirect grids
- [ ] `moe_gu` / `moe_down` / `moe_combine` for 1–32 rows
- [ ] Hyper-connection mix kernels, fused into up projection where possible
- [ ] `ExpertStore` + `ExpertArena`: 16 KiB slots, `slot_of[]`, chunks ≤ `maxBufferLength`
- [ ] One kernel set for resident + streamed (slot-table addressing)
- [ ] Resident-first / streamed-last group ordering
- [ ] ARC cache (protected decode segment, pass-through prompt segment)
- [ ] Prefetch: EMA hot set + Markov co-activation + optional router-shadow predictor
- [ ] 32 `pread` readers, `F_NOCACHE`, whole-page reads, double-buffered staging, `MTLEvent` ordering
- [ ] Governor: budget ledger + admission control; refuse rather than swap
- [ ] `oxide model pack` → slab format + `manifest.json`
- [ ] Memory widget: pre-load verdict + post-load ledger, 2 Hz, CLI/TUI/Tauri

**4b — Flash-Next**
- [ ] Config/layout, 512-expert (verify from checkpoint), 4-stream hyper-connections
- [ ] PLE n-gram table as `StreamOnly` row cache
- [ ] Sparse attention past 2K
- [ ] Mixed-precision pack: `--cold-bits 2 --hot-bits 4`
- [ ] Expert-aware prefill chunking
- [ ] EXPERTDEC-style verify staging (rows 2..8 near-free)
- [ ] Context slider 32K↔128K → live governor re-plan (evict experts, keep KV)

**Gates (32 GB simulated)**
- [ ] Qwen4-35B-A3B ≥ 4 tok/s @32K, ≥ 3 tok/s @128K, hit ≥ 80% / ≥ 72%
- [ ] p99 miss stall < 20 ms; 32K→128K switch < 250 ms eviction stall
- [ ] `model plan` within 15% of measured
- [ ] Same models at 64 GB: Flash-Next ≥ 35 tok/s, Qwen4 ≥ 90 tok/s

### Phase 5 — Speculative suite (5 weeks)

- [ ] `Proposer` trait + `Verifier` enum (Exact default; Typical/TokenV3 opt-in)
- [ ] NGram proposer (suffix tree, min-match, backoff)
- [ ] Draft-model proposer
- [ ] MTP: `mtp.*` heads, separately quantized draft LM head, depth 1–3
- [ ] `BlockProposer` (DFlash/DFlash2/DSpark) with per-position top-N + transition scores
- [ ] KFlash-style best-first tree, ancestor mask, tree attention
- [ ] Tree budget controller from measured per-row cost table
- [ ] Device-side accept (`spec_accept`) with no host sync
- [ ] Greedy tail mode

**Gates**
- [ ] Exact-mode TV distance < 1e-3 over 1e6 samples; product sampler matches plain decode
- [ ] 27B + MTP d3 ≥ 35 tok/s; ≥ 2.0 accepted tokens/cycle
- [ ] MoE tree ≥ 1.35× chain on coding prompts; no eval regression
- [ ] `--spec 0` byte-identical to Phase 4

### Phase 6 — TUI (2 weeks)

- [ ] Stream pane with collapsible reasoning
- [ ] tok/s + ITL sparkline; acceptance per depth; proposer breakdown
- [ ] MoE hot/cold hit rate, SSD bytes/token, stall ms
- [ ] Memory widget (shared component), context slider, KV by tier
- [ ] Thermal state, GPU busy %, model picker, prompt editor
- [ ] Gate: 60 fps at 20k-token transcript; <1% CPU overhead

### Phase 7 — Tauri GUI + packaging (3–4 weeks)

- [ ] Tauri 2 shell + typed IPC from `oxide-engine::metrics`
- [ ] Model manager: inspect, download, pack, verify, delete
- [ ] Chat with reasoning view; spec tree visualizer
- [ ] Memory + expert-cache dashboard with 32K/128K slider
- [ ] First-run warning before any >20 GB download
- [ ] `aarch64-apple-darwin` only; codesign, hardened runtime, notarize, DMG, Homebrew cask
- [ ] Gate: fresh install → first token < 3 min; notarized

### Phase 8 — Hardening (continuous)

- [ ] Crash-safe cache recovery, cancellation, jetsam handling
- [ ] Thermal backoff
- [ ] Fuzz config/safetensors/slab parsers
- [ ] 24 h soak
- [ ] CI: golden logits + floors + microbench regression budgets

---

## 5. Risks

| Risk | Mitigation | Gate |
|---|---|---|
| SSD saturation on 32 GB | mixed precision, ARC, prefetch, admission control | p99 stall < 20 ms |
| Flash-Next expectations | publish per-machine tok/s; 128 GB is the real target | measured table |
| Metal 4 portability | capability-gated dispatch, simdgroup fallback | A/B + floors |
| PSO compile latency | function constants, binary archives, prewarm | cold start < 4 s |
| Numerical drift | per-model floors, logit dumps, bitwise where provable | CI floors |
| GDN underestimated | Phase 1a harness first; state checkpoints | golden logits |
| Spec overhead | measured row-cost table drives tree size | tokens/ms |
| Memory pressure | ledger, residency sets, idle release, KV spill | ledger ±2% |
| Binding churn | pin versions, single wrapper crate | CI build |
| Scope | phase gates are binary; no vision/audio/diT | — |

**Benchmark protocol:** pinned binary + commit, interleaved ABBA arms, ≥3 seeds, declared prompt
cache state, recorded thermal state, raw logs published, no cross-version comparisons.

---

## 6. Reference adaptations (verified)

| Source | Adopt | Avoid |
|---|---|---|
| mtplx | sealed launch list, buffer roles, verify-row quantization, exact residual correction | ObjC runtime swizzling of MLX |
| Strata | deterministic `moe_plan`, 16 KiB arena, resident-first, suffix drafter, event-ordered prefetch | env-flag sprawl |
| splash | `ExpertStore`/ARC, `F_NOCACHE` page reads, slot-table kernels, `MTLResidencySet`, KV tiering | private ANE in critical path |
| mlx-serve | op-family kernel layout, digests, acceptance policies | libmlx linkage, multi-engine ABI |
| omlx | KV codec slice/concat/batch, RAM-fraction write-behind, lease lifetime | MLX nanobind extensions |
| kapitsa | KFlash tree verify, slots + turn lock + `/v1/draft`, logit floors, Metal 4 gating | knob sprawl |
