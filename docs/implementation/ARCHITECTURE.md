# Architecture and cross-update contracts (historical)

> **Status: historical, partly superseded.** The root [`ARCHITECTURE.md`](../../ARCHITECTURE.md) is
> the single cross-version architecture authority. This file was the earlier planning document and
> is kept only for the storage, residency, kernel and refusal notes that are still accurate. Its
> format policy (slab as the only runtime format, GGUF prohibited, conversion and repacking assumed),
> its PP workload (4K/32K/128K matrix with a 4K gate) and its "speed gate from 1.3.0, report-only
> before" schedule are **superseded** for the current objective. Model artifacts are now read
> directly and unchanged; PP is gated on exactly 131,072 tokens. Do not follow items 12 and 15 in the
> table below as active policy, and do not use this file to decide a gate.

System-wide material that no single version owns: the locked decisions, the code-path contract, the workspace layout, the storage and format rules, the gate protocol, the risks and the adaptations taken from reference engines.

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
| 12 | **Correctness first, efficiency proven by measurement.** The selected path is the registered path. **[S]** The "enforced from `1.3.0`" part is superseded: Qwen4 now has active performance gates in `1.0.6` | A speed gate before the models run correctly would optimize noise; the gates now sit on one model whose correctness floors are green |
| 13 | **One typed memory contract, enforced before load.** `max_process` is a hard cap over resident, cached and streamed stores; `max_metal` bounds the wired GPU subset; refusal beats swapping | The references enforce different layers; Oxide needs one plan covering process RSS, Metal wired memory and per-family residency without double counting |
| 14 | **Residency is a per-family strategy, not a global mode.** Dense, MoE/PLE, sparse-attention and MLA families declare what is resident, streamed or spillable | A 27B dense model, a 35B MoE and a 125B Flash model fail in different ways; one cache policy cannot serve all three |
| 15 | **One ingest format, one runtime format.** `config.json` + `*.safetensors` + `tokenizer.json` in; the Oxide slab out. GGUF, MXFP4/NVFP4, AQLM/QTIP and Core ML are never runtime formats | **[S]** Superseded: the current objective reads the upstream artifact directly and forbids creating a slab or repacking it. GGUF is allowed as a direct-read artifact if a measurement selects it. See root `ARCHITECTURE.md` section 2 |
| 16 | **M3 is canonical; M5 tensor ops are an additive overlay.** Every layout is chosen to be optimal on Apple9 and merely *compatible* with Apple10 | An M5 base has 153 GB/s against M3 Max's 400 GB/s, so M5 is not uniformly faster at decode; `matmul2d` speeds up prefill only and must never force a layout that slows the floor machine |
| 17 | **Quality per byte is the quant contract.** A cold tier drops to 2-bit only where that model's floor survives it; otherwise 4-bit cold is chosen and the I/O cost is paid | Bit width is a measured quality decision, not a size-only default; the `0.8.0` ladder is the evidence and the per-model floor is the veto |

### Reported performance envelope (historical planning targets)

**[S]** These were planning targets under the old schedule, where `1.3.0` would turn them into gates. They are kept as history. The active contract is the Qwen4 131,072-token PP and sustained TG gate in [`1.0.6/SPECS.md`](1.0.6/SPECS.md) and the root `ARCHITECTURE.md`.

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

### 2.3 Efficiency proof (reported first, gated from 1.3.0) **[S]**

**[S]** The "report-only until 1.3.0" schedule below is superseded for Qwen4; the active version has
gated PP and TG now. The matrix mechanics are still a reasonable future plan.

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
├── AGENTS.md  README.md  HOW-IT-WORKS.md  CHANGELOG.md  rust-toolchain.toml
├── docs/implementation/{README,ARCHITECTURE}.md and one folder per version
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
# [S] slab-first layout from the old objective; the current gate reads the upstream
# MLX directory directly and does not require a packed copy.
~/.oxide/
├── config.toml                 # budget, defaults, server keys
├── models/<org>/<name>-oxide/        # repacked slabs (legacy, not the gate artifact)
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
| Runtime (the only container) **[S]** | Oxide slab: `manifest.json` + `*.slab`, 16 KiB-aligned | Superseded. The gate artifact is the upstream MLX directory read in place; the slab is a legacy container |
| Compute payload | affine 2/4/6/8 with per-group scales | 4-bit hot default, 4-bit cold default after the `0.8.0` ladder vetoed 2-bit; mixed 2/4 through the per-slot bits descriptor |
| Not a runtime format **[S]** | GGUF, MXFP4/NVFP4, AQLM/QTIP, Core ML | Superseded for GGUF: an upstream GGUF may be read directly if a measurement selects it. MXFP4/NVFP4/AQLM/QTIP/Core ML stay out |

Rules:

- **One container, versioned and additive.** `manifest.json` carries a `format_version`; an unknown version or section refuses to load with a field-level report. Reserved `capabilities` entries let a later update add an Apple10 layout section to *new* packs while every existing tier keeps working unmodified.
- **Streaming is a property of the slab, not a second format.** Each expert is one contiguous, page-aligned, independently checksummed record, so the cold path is one `pread(F_NOCACHE)` per expert. Hot 4-bit and cold 2-bit experts coexist in the same slab through the per-slot bits descriptor.
- **Layout is part of the payload.** A weight block is stored once, in the layout its kernels read: row-major for Apple9 `simdgroup`; pre-tiled 16×16/32×32 with innermost stride 1 and the B operand transposed for an Apple10 section. A pack that would need a per-load repack is a format bug.
- **Quant compatibility where it is free.** 2/4/8-bit use the MLX affine word layout, so MLX checkpoints ingest without a repack; 6-bit is Oxide-specific and stays inside the container.
- **Foreign formats convert at pack time, never at run time.** **[S]** Superseded: converting an upstream checkpoint into an Oxide container is prohibited for the current objective. A new format is supported by a direct reader, not by conversion.

---

> **Scope of the `0.x` line:** everything model-agnostic: execution, quantization framework, kernel selection, registry, serving, speculative framework, interfaces, hardening, format freeze.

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
- **Selection:** the engine selects the correct registered path and prints it; no fallback on M3 Max or M5. **[S]** Speed ranking is now gated for Qwen4 in `1.0.6`.
- **Estimator:** `model plan` within 15% of measured memory; ledger closes ±2%.

### Performance gate (from 1.3.0) **[S]**

**[S]** The deferral below is superseded: Qwen4 has active PP and TG gates in `1.0.6`. The
baseline-based no-regression mechanics remain the plan from `1.3.0` onwards.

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
