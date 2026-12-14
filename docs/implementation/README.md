# Oxide implementation plan

A native Rust + Metal inference engine for Apple Silicon. The immediate engineering objective is to make Oxide outperform Splash on the same machine, using the same unchanged upstream model artifact and equivalent workloads.

**Current target:** Qwen4-35B-A3B on Apple M3 Max, 64 GB unified memory.  
**Primary goals:** more than **1,500 prompt-processing tokens/s** on an uncached **131,072-token prompt**, and more than **250 sustained generated tokens/s** immediately after that prompt.

See the root [ARCHITECTURE.md](../../ARCHITECTURE.md) for the cross-version architecture, model-artifact policy, execution contracts, correctness requirements, and benchmark protocol. See [AGENTS.md](../../AGENTS.md) for contributor and coding-agent operating rules.

---

## 1. Current objective and non-negotiable constraints

### 1.1 Performance goals

| Metric | Required workload | Goal |
|---|---|---:|
| Prompt processing (PP) | Exactly 131,072 uncached prompt tokens | >1,500 tok/s |
| Token generation (TG) | Sustained, single sequence, immediately after the 131,072-token prompt | >250 tok/s |

These are end-to-end measurements. A 4K/8K prompt, synthetic repeated-token workload, isolated kernel rate, short speculative burst, or aggregate multi-request throughput does not satisfy either goal.

TG includes proposer work, target verification, selection, acceptance, correction, state commit/rollback, synchronization, and required host/device transfers. Report TTFT separately.

The goals are not considered achieved until Oxide beats Splash under the fair paired comparison defined in `ARCHITECTURE.md` and the active version's `VALIDATION.md`.

### 1.2 Model-artifact policy

Use existing upstream model artifacts unchanged. Eligible source artifacts may include upstream MLX or GGUF distributions, subject to direct support and benchmark evidence.

**Prohibited:**

- creating a new model/checkpoint format;
- converting MLX to GGUF or GGUF to MLX;
- converting source weights into an Oxide slab or private runtime container;
- persistent repacking, reordering, transposing, rewriting, or dequantized copies of model weights;
- re-quantization or changes to bit width, group size, scales, zero-points, biases, or weight codes;
- modifying source checkpoint files or the user's model cache.

**Permitted:** direct parsing of an existing format, source-backed tensor views, Metal buffer mapping, transient runtime state, and temporary threadgroup/register staging or on-the-fly decoding required to execute the original quantized representation.

Do not assume MLX or GGUF is inherently faster. Compare the same exact artifact in Oxide and Splash. If direct support is missing, implement a reader for the existing format; do not convert the model.

### 1.3 Splash comparison and startup accounting

Splash may spend significant time loading, preparing runtime layouts, compiling pipelines, and warming up. Record these phases separately:

1. process startup;
2. model read/load;
3. runtime preparation;
4. pipeline compilation;
5. warm-up;
6. steady-state PP;
7. steady-state TG.

Do not include one-time preparation in steady-state tok/s. Do not start either engine's throughput timer before it is ready and warmed. Report startup and preparation times separately rather than hiding them.

Primary comparison requirements:

- same physical M3 Max and comparable system state;
- exact same upstream model artifact, revision, tokenizer, and quantization;
- same prompt token sequence and generation length;
- exactly 131,072 prompt tokens for primary PP, with no prefix-cache hit;
- single-sequence TG from the resulting prompt state;
- all speculative work and synchronization included;
- normal Splash optimizations enabled for the primary comparison;
- at least three paired/interleaved runs (ABBA or randomized);
- median, spread, raw data, environment, settings, and final context position recorded.

If API measurement boundaries differ, align them or report engine-level and API-level comparisons separately. Record ANE/GPU mode, residency, KV precision, speculative settings, and cache behavior.

---

## 2. Planning document system

Keep `docs/implementation/` as the detailed planning, task-tracking, and validation system. It remains required. It must reflect the current objective and must not preserve obsolete constraints as active policy.

`ARCHITECTURE.md` is the single cross-version architecture authority. Do not create a second architecture document under `docs/implementation/`. The historical [`ARCHITECTURE.md`](ARCHITECTURE.md) in this directory predates the current objective; it now carries a supersede banner, is frozen, and receives no new policy.

Each active version directory uses these four documents:

| File | Contract |
|---|---|
| `SPECS.md` | Scope, goals, non-goals, behavior, invariants, requirements, and measurable exit gates. States what must be true. |
| `TASKS.md` | Ordered, atomic implementation work, dependencies, status, relevant files/symbols, and task-level acceptance criteria. States what work remains or is complete. |
| `DECISIONS.md` | Binding technical choices, rationale, alternatives rejected, consequences, and unresolved decisions. States why the implementation has this shape. |
| `VALIDATION.md` | Reproducible test/benchmark commands, workload definitions, environment, baseline and actual results, raw evidence, and gate status. States how claims are proved. |

Do not create empty or duplicate planning files merely to satisfy a template. Historical version directories may retain their original scope, but any plan that remains active or is used to guide current work must be reconciled with this direction.

### 2.1 Authority and conflict resolution

Use this order:

1. Current user-approved requirements and hard constraints.
2. Root `ARCHITECTURE.md`.
3. Root `AGENTS.md` for agent operating procedure.
4. Active version `SPECS.md`.
5. Binding `DECISIONS.md` that do not conflict with items 1–4.
6. `TASKS.md`.
7. `VALIDATION.md` for procedures and evidence.
8. This README and other explanatory documentation.
9. Source code, tests, logs, and benchmark artifacts as evidence of actual implementation behavior.

When an old document conflicts with the current objective, mark the old decision or gate as **superseded** and record the replacement. Do not treat old plans as immutable. Do not erase historical measurements or rewrite them as though they were collected under the new protocol.

### 2.2 Editing rules

- Read the relevant root documents, all active version documents, source paths, tests, kernel signatures, and benchmark artifacts before revising a plan.
- Separate verified facts, assumptions, proposed work, and unresolved questions.
- Never claim an implementation exists because a plan says it should.
- Never claim a task or gate is complete without concrete test or benchmark evidence.
- Preserve historical results with their original commit, environment, workload, and protocol.
- Append new results; do not overwrite old measurements.
- Use status consistently: `[ ]` todo, `[~]` in progress, `[x]` done with evidence, `[!]` blocked, `[S]` superseded.
- A `[x]` task requires a concrete source/test/benchmark reference.
- Every task must identify its objective, verified current state, relevant files/symbols, dependencies, implementation steps, constraints, and acceptance criteria.
- Every performance gate must state model artifact/revision, device, prompt and output lengths, cache state, metric, threshold, timing boundary, warm-up, repetition count, and statistical summary.
- Do not use vague criteria such as “fast”, “optimized”, “production-ready”, or “close enough”.
- Keep README status tables, version links, changelog, benchmark artifacts, and floors consistent.
- Never fabricate benchmark artifacts, device metadata, command output, or measurements.

### 2.3 Change control

The current user-approved objective authorizes substantial Oxide code and architecture changes. Agents do not need separate approval to restructure code, replace inefficient plans, change internal APIs, or add Metal kernels when the changes respect the hard artifact and correctness constraints.

Stop and request a decision only when a proposed change would:

- modify, convert, repack, or re-quantize an upstream model artifact;
- introduce a new persistent model format or Oxide slab for this objective;
- introduce a prohibited production inference runtime;
- weaken model correctness or exactness requirements;
- materially change the product objective or benchmark contract.

For a genuine blocker, identify the conflicting requirement, source location, evidence, impact, and recommended alternatives. Record approved changes in the relevant planning documents before proceeding.

---

## 3. Active plan and version policy

The current priority is the Qwen4-35B-A3B performance effort represented by the active plan in
[`1.0.6/`](1.0.6/SPECS.md). It is the only version directory that carries the current objective, and
the tree confirms it: the last commits are labelled `1.0.6`, `tests/bench/1.0.6.json` is the newest
benchmark record, and the Qwen4 execution work (batched prefill, QSA, block verify, sparse replay)
lives in that plan. `1.0.7` and `1.0.8` are planned quant arms, `1.1.x` and `1.2.x` are future model
paths, and everything after that is re-evaluated once the competitive objective is met.

The active plan must explicitly define:

- the exact upstream model artifact and revision;
- direct loading without conversion or persistent repacking;
- PP on exactly 131,072 uncached prompt tokens;
- TG as sustained single-sequence generation immediately after that prompt;
- the fair Splash comparison and separate startup/preparation/warm-up accounting;
- model fidelity and speculative correctness gates;
- measured end-to-end performance gates and evidence requirements.

Do not defer this objective to a future cross-model optimization version. Do not let an old version
number or roadmap sequence delay the current work. `1.3.0` still exists as the future cross-model
no-regression update, but its original framing (performance reported, not gated until 1.3.0) is
superseded for Qwen4 and is marked so in that directory.

### 3.1 Version index

Maintain this table from actual repository state. Do not invent status or performance claims.

| Version | Scope | Status |
|---|---|---|
| `0.1.0`-`0.8.3` | Generic engine foundation: execution core, quantization, serving, streaming, slab freeze, packaging | Historical, complete as recorded; evidence preserved, not active policy |
| `1.0.0`-`1.0.5` | Qwen4-35B-A3B base path, 4-bit pass, MTP wiring, PLE/n-gram, 128K context, DFlash2 | Historical, complete as recorded |
| [`1.0.6`](1.0.6/SPECS.md) | Qwen4 at 131,072-token PP and sustained TG, beat Splash on the same artifact | **Active**; gates open |
| `1.0.7`, `1.0.8` | Qwen4 6-bit and 8-bit quality arms | Planned; not on the critical path, no conversion of the 4-bit artifact |
| `1.1.x` | Qwen3.8-27B dense hybrid | Planned; future |
| `1.2.x` | Qwen3.8-Flash-Next 125B | Planned; future |
| `1.3.x` | Cross-model no-regression speed gates | Planned; its "report-only until 1.3.0" premise is superseded for Qwen4 |
| `1.4.x`-`1.7.x` | Agent terminal, LoRA adapters, decision models, new model families | Planned; backlog |

Per-version links, newest state as recorded in each directory:

| Version | Title | Status |
|---|---|---|
| [0.1.0](0.1.0/SPECS.md) | Foundation | done |
| [0.2.0](0.2.0/SPECS.md) | Execution core | done |
| [0.3.0](0.3.0/SPECS.md) | Quantization and kernel framework | done |
| [0.4.0](0.4.0/SPECS.md) | Serving, scheduling, reasoning, loop executor | done |
| [0.5.0](0.5.0/SPECS.md) | Speculative decoding framework | done |
| [0.6.0](0.6.0/SPECS.md) | Interfaces | done |
| [0.7.0](0.7.0/SPECS.md) | Hardening | done |
| [0.8.0](0.8.0/SPECS.md) | Format freeze and quant ladder | done |
| [0.8.1](0.8.1/SPECS.md) | CLI pack target | done |
| [0.8.2](0.8.2/SPECS.md) | Stats | done |
| [0.8.3](0.8.3/SPECS.md) | Pre-1.0 base | done |
| [1.0.0](1.0.0/SPECS.md) | Qwen4-35B-A3B | done |
| [1.0.1](1.0.1/SPECS.md) | Qwen4-35B-A3B 4-bit | done |
| [1.0.2](1.0.2/SPECS.md) | MTP/speculative wiring | done |
| [1.0.3](1.0.3/SPECS.md) | Qwen4 PLE and n-gram tables | done |
| [1.0.4](1.0.4/SPECS.md) | 128K context and KV tiering | done |
| [1.0.5](1.0.5/SPECS.md) | DFlash2 implementation and compatibility | done |
| [1.0.6](1.0.6/SPECS.md) | Qwen4: 131,072-token PP and sustained TG | **in progress**, gates open |
| [1.0.7](1.0.7/SPECS.md) | 6-bit variant | planned, off the critical path |
| [1.0.8](1.0.8/SPECS.md) | 8-bit variant | planned, off the critical path |
| [1.1.0](1.1.0/SPECS.md) | Qwen3.8-27B | planned |
| [1.1.1](1.1.1/SPECS.md) | MTP wiring | planned |
| [1.1.2](1.1.2/SPECS.md) | Speculative decode | planned |
| [1.1.3](1.1.3/SPECS.md) | Looped variant | planned |
| [1.2.0](1.2.0/SPECS.md) | Qwen3.8-Flash-Next | planned |
| [1.2.1](1.2.1/SPECS.md) | MTP and speculative tree | planned |
| [1.2.2](1.2.2/SPECS.md) | Hyper-connection fusions | planned |
| [1.2.3](1.2.3/SPECS.md) | 64 GB arm | planned |
| [1.3.0](1.3.0/SPECS.md) | Cross-model no-regression speed gates | planned |
| [1.3.1](1.3.1/SPECS.md) | 27B follow-up | planned |
| [1.3.2](1.3.2/SPECS.md) | Qwen4 follow-up | planned |
| [1.3.3](1.3.3/SPECS.md) | Flash-Next follow-up | planned |
| [1.4.0](1.4.0/SPECS.md) | Agent terminal | planned |
| [1.5.0](1.5.0/SPECS.md) | Adapters (LoRA) | planned |
| [1.6.0](1.6.0/SPECS.md) | Decision models | planned |
| [1.7.0](1.7.0/SPECS.md) | Future models and architecture expansion | planned |

If repository inspection shows the active work has moved, update this table to the real state and
explain the transition. This table is a planning index, not permission to move work between
versions.

Version identity is currently inconsistent: the workspace `Cargo.toml` reads `1.0.3`, the plan is
`1.0.6`, and `CHANGELOG.md` already lists 1.0.6. That is recorded in
[`1.0.6/DECISIONS.md`](1.0.6/DECISIONS.md) as D-032 and is not resolved by claiming a release.

Some sub-version documents under `1.1.x`, `1.2.x` and `1.3.x` still say a metric is "reported, not
gated". Read that as describing that path's own acceptance only. It never defers the active Qwen4
PP and TG gates, and it does not reinstate the old global rule that performance was ungated before
`1.3.0`.

### 3.2 Status legend

- `[ ]` Todo.
- `[~]` In progress.
- `[x]` Complete with evidence.
- `[!]` Blocked.
- `[S]` Superseded by an approved direction change; retain historical context.

A version is not complete because it compiles. Completion requires correctness, performance,
stability and validation gates to pass on the declared hardware.

### 3.3 Cross-version architecture

The root [`ARCHITECTURE.md`](../../ARCHITECTURE.md) is the only cross-version architecture
authority. The older [`ARCHITECTURE.md`](ARCHITECTURE.md) in this directory is historical: it
mandated a slab-only runtime format, prohibited direct GGUF support, defined PP on a 4K prompt and
deferred speed gates to 1.3.0. Those points are superseded; the file now carries a banner saying so
and is kept only for the storage, residency and kernel notes that are still accurate.

---

## 4. Required validation and benchmark evidence

### 4.1 Benchmark identity

Every benchmark record must include:

- Oxide commit, dirty-tree state, binary identity/hash, and Metal shader digest;
- exact upstream model repository, revision, artifact type, quantization, tokenizer revision, and source-file hashes;
- device identifier, actual GPU core count, unified memory, macOS build, Xcode/Metal and Rust versions;
- prompt corpus identity/hash and exact token count;
- generated-token count and final absolute position;
- PP, TTFT, and TG measurement boundaries;
- cache state, warm-up policy, and residency/streaming mode;
- KV/recurrent precision, QSA configuration, proposer/verifier settings, and acceptance statistics;
- ANE/GPU mode, relevant engine settings, memory pressure, power/thermal state, and run order;
- raw timing series, repetition count, median, and spread.

### 4.2 Protocol

- PP processes exactly 131,072 prompt tokens without a prefix-cache hit.
- TG starts from the state produced by that prompt and uses one sequence.
- TG lasts at least 16,384 generated tokens or 60 s, whichever is longer, and its KV window is sized explicitly for prompt plus output positions.
- TG includes all proposer, verifier, acceptance, correction, state-management, synchronization, and required transfer costs.
- Warm each engine before steady-state timing; record warm-up separately.
- Run at least three paired/interleaved comparisons using ABBA or randomized ordering.
- Report median and variation, not only the fastest observation.
- Record actual generated-token count and final context position. Respect validated checkpoint context and RoPE semantics.
- Repeat under thermally stable conditions and report throttling.
- Keep microbenchmarks and per-kernel profiles separate from end-to-end claims.

### 4.3 Result categories

Keep separate records for:

1. process startup and model-load time;
2. runtime preparation and pipeline compilation;
3. warm-up;
4. uncached PP at 131,072 tokens;
5. sustained single-sequence TG after the 131,072-token prompt;
6. TTFT;
7. correctness and model-quality floors;
8. microbenchmarks and per-kernel profiles.

A comparison that does not use the same artifact and workload is diagnostic, not proof that Oxide beats Splash.

---

## 5. Engineering priorities

The active task plan should prioritize measured end-to-end bottlenecks. Likely investigation areas include, but are not limited to:

### TG

- proposer cost and useful proposal rate;
- target block verification and weight reuse;
- MoE routing, expert gather/scatter, padding, and load balance;
- full-vocabulary logits materialization and host readback;
- GPU-side argmax and acceptance;
- accepted-prefix commit and redundant replay;
- recurrent-state snapshots, rollback, and KV management;
- synchronization, command-buffer boundaries, and CPU scheduling.

Optimize accepted output tokens per wall-clock second, not acceptance length in isolation.

### PP

- projection tiling and weight reuse across rows;
- grouped MoE execution and expert-row padding;
- routing/count/prefix/scatter overhead;
- QSA indexer, block selection, sparse gather, and attention;
- normalization and fused elementwise operations;
- activation/intermediate traffic;
- dispatch and command-submission overhead;
- residency and streaming behavior.

Do not extrapolate 4K measurements to 128K.

### Correctness

- QSA/indexer semantics, including partial current blocks and causal behavior;
- exact target verification and speculative output equivalence;
- recurrent-state and KV commit/rollback correctness;
- source quantization fidelity;
- context/RoPE correctness;
- memory lifetime and synchronization correctness.

These are requirements, not optional optimizations.

---

## 6. Repository and release hygiene

For every meaningful change:

- inspect the complete diff;
- run relevant Rust tests and Metal validation on the target device;
- update shader signatures and `kernels.lock` when shader contracts/digests change;
- preserve source model files and verify their hashes have not changed;
- update tasks and decisions to match the actual implementation;
- append benchmark evidence with commit and environment identity;
- update changelog/version metadata when a release is genuinely ready.

Do not claim Apple Metal validation from a non-Apple environment. Clearly distinguish static inspection, portable tests, simulator results, and real-device validation.

---

## 7. Reference links

- [Oxide repository](https://github.com/raduionita/project-oxide)
- [Splash repository](https://github.com/incoai/splash)
- [Splash model documentation](https://github.com/incoai/splash/blob/main/docs/models.md)
- [Splash performance methodology](https://github.com/incoai/splash/blob/main/docs/performance.md)
- [Splash validation documentation](https://github.com/incoai/splash/blob/main/docs/validate.md)

External documentation is reference material. Verify behavior against the exact selected model artifact and current engine source.
