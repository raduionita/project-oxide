# AGENTS.md — Project Oxide

Operational contract for human contributors and AI coding agents. Applies to the entire repository unless a deeper `AGENTS.md` provides narrower instructions.

The main project goal is to surpass Splash at every supported context length on the same Apple Silicon machine, using the same unchanged upstream model artifact and equivalent workloads. The immediate target is Qwen4-35B-A3B 4-bit on an M3 Max with 64 GB unified memory, up to a 512K context. 1.0.6 covers 8K, 32K and 128K.

## 1. Mission and priority

Primary goal: **surpass the Splash engine at all context lengths.** 1.0.6 is the first gate: 8K, 32K and 128K on Qwen4-35B-A3B 4-bit.

- **PP:** at each context length, median Oxide prompt-processing tok/s above the paired Splash median on the same artifact, prompt token sequence and session.
- **TG:** at each context length, sustained single-sequence Oxide tok/s above the paired Splash median, starting immediately after the PP state.
- **Scope:** a win at one length is not a pass. The project goal is every supported context length up to 512K.

These are end-to-end goals. Do not substitute a single context length, synthetic repeated-token prompts, isolated GEMM/verification rates, short speculative bursts, or multi-request aggregate throughput. Beating Splash at any one length is progress, not completion.

Read root `ARCHITECTURE.md` before substantial work. It defines the artifact policy, system boundaries, correctness requirements, and benchmark protocol.

## 2. Hard constraints

### 2.1 Model artifacts must remain unchanged

Use existing upstream model files, such as the upstream MLX or GGUF artifact, unchanged.

**Never:**

- invent or introduce a new model/checkpoint format for this objective;
- convert MLX to GGUF or GGUF to MLX;
- convert source weights into an Oxide slab or another private runtime container;
- repack, reorder, transpose, rewrite, or persistently transform model weights;
- re-quantize or change bit width, group size, scales, zero-points, biases, or weight codes;
- generate a persistent transformed/dequantized copy of the model;
- modify source checkpoint files or the user's model cache.

**Allowed:**

- direct parsing and reading of the existing upstream format;
- source-backed tensor views and Metal buffer mappings;
- temporary activation/state buffers;
- temporary threadgroup/register staging and on-the-fly decoding of source quantization;
- transient execution metadata and scheduling structures.

Temporary kernel staging is execution scratch, not model repacking. It must not mutate source weights or create a persistent transformed model artifact.

Do not assume MLX or GGUF is inherently faster. Benchmark eligible existing artifacts on the target machine and compare Oxide and Splash using the exact same artifact. If Oxide lacks direct support for the selected artifact, implement a direct reader; do not convert it.

### 2.2 Runtime and implementation

- Production inference remains native Rust + project-owned Metal.
- Do not add MLX, llama.cpp, C++, or Python as a production inference runtime.
- Code, crate structure, execution plans, APIs, kernels, and architecture may be changed when required to achieve the objective.
- Do not treat old plans, old architecture constraints, or previous agent assumptions as immutable when they conflict with the current objective.
- Preserve model semantics, source quantization, and correctness.
- Do not claim a goal is achieved without reproducible end-to-end evidence.

The user has authorized Oxide code and architecture changes, but has not authorized changes to upstream model artifacts. This distinction is binding.

## 3. Source of truth and conflict resolution

Use this authority order:

1. Current user-approved requirements and hard constraints in this file.
2. Root `ARCHITECTURE.md`.
3. Active update `Specs` in the file named by the update index under `plans/`.
4. Binding `Decisions` in the same file, provided they do not conflict with items 1–3.
5. Ordered `Tasks` in the same file.
6. `Validation` procedures and recorded evidence in the same file.
7. Root `README.md` and other explanatory documentation.
8. Current source, tests, logs, and benchmark artifacts as evidence of actual behavior.

If an old plan conflicts with the current objective, do not follow the stale instruction. Update the relevant plan and record the superseded decision. Preserve historical measurements; never rewrite them to imply that an old gate was measured under the new protocol.

Code is evidence of current behavior, not authority to redefine the user's requirement. If source behavior conflicts with a requirement, identify the discrepancy and fix it or report a concrete blocker.

## 4. Required initial reconnaissance

At the start of a task:

1. Run `git status --short --branch` and record `git rev-parse HEAD`.
2. Preserve uncommitted user changes. Do not reset, clean, or overwrite them.
3. Read root `ARCHITECTURE.md` and this file.
4. Read the active update file under `plans/` (all four sections), plus the root `README.md`, when planning or executing update work.
5. Inspect the actual source path, callers/callees, tests, Metal shader, kernel signature, digest, and benchmark artifact relevant to the task.
6. Verify assumptions against the checked-out commit. Do not rely on an old conversation summary or stale documentation as proof.
7. State the bottleneck hypothesis, supporting evidence, intended change, and correctness/performance validation before a large implementation.

Do not re-read unrelated subsystems. Follow the actual hot path end to end.

## 5. Agent autonomy and engineering approach

Agents are authorized to make substantial code changes required by the goal, including restructuring Rust modules and crate internals; replacing inefficient execution plans; adding/changing Metal kernels and dispatch strategies; changing internal APIs and state ownership; implementing direct support for an existing upstream artifact format; moving reductions, sampling, acceptance, and other work to the GPU; redesigning speculative commit/rollback to avoid redundant work; changing memory scheduling, residency, and streaming; and updating/replacing obsolete implementation plans.

Do not ask for approval merely because a change is architectural or touches multiple files. Use engineering judgment and proceed when the change respects the hard constraints.

Stop and report before proceeding only when a task requires changing an upstream artifact, changing its quantization, weakening correctness, introducing a prohibited runtime, or making a materially different product-level trade-off not authorized here.

Prefer measured, end-to-end bottleneck reduction over local cleanup. Do not preserve a design merely because it exists. Delete or replace dead/losing paths when evidence demonstrates they are harmful and removal is safe.

Avoid speculative complexity. Form a hypothesis, build the smallest useful experiment, measure it, and keep the change only if it improves the real workload or is necessary for correctness.

## 6. Performance-first workflow

For each optimization:

1. Establish a reproducible baseline on the current commit.
2. Profile the full PP or TG path before selecting a kernel-level target.
3. Identify dominant wall-clock cost, including CPU, GPU, transfer, synchronization, and memory effects.
4. State a falsifiable hypothesis and expected end-to-end impact.
5. Implement the smallest complete change.
6. Run correctness tests and relevant model-quality floors first.
7. Measure isolated kernels only to explain the result, not to claim success.
8. Re-run the complete workload under the same conditions.
9. Keep the optimization only if the end-to-end result improves without correctness, stability, or memory regressions.
10. Record the result, including regressions and failed experiments.

Do not optimize acceptance length in isolation. Optimize accepted output tokens per wall-clock second.

### 6.1 TG areas to inspect

Profile the complete speculative path, including proposer forward/selection; target block verification and target weight reuse; expert routing, gather, padding and load balance; full-vocabulary logits materialization and host readback; GPU-side argmax/acceptance opportunities; accepted-prefix commit and replay; recurrent-state snapshots and rollback; KV writes, stale-state masking and context growth; synchronization, command-buffer boundaries and CPU scheduling.

A likely optimization target is to keep logits, argmax, acceptance, and accepted-prefix metadata on the GPU rather than copying `rows × vocab` float logits to the host. Prove the transfer is material in the current path before implementing.

### 6.2 PP areas to inspect

Profile the complete prefill at each gate length: 8,192, 32,768 and 131,072 tokens. Include dense projection staging/reuse; grouped MoE and expert-row padding; routing/count/prefix/scatter overhead; QSA indexer, selection, sparse gather and attention; elementwise/norm/hyper-connection kernels; activation traffic and temporary materialization; host planning, dispatch count and command submission; memory residency and streaming.

Do not extrapolate 4K results to 128K. Optimize the actual long-prompt path, then re-check the shorter lengths for regressions.

## 7. Splash benchmark fairness

Splash may spend substantial time loading, preparing runtime layouts, compiling pipelines, and warming up. Separate those phases from steady-state throughput.

For both engines, report process startup, model load/read, runtime preparation, pipeline compilation, warm-up, steady-state PP, and steady-state TG. Do not count Splash's one-time preparation as steady-state inference time. Do not start measuring either engine before it is ready and warmed. Do not hide startup costs; report them as separate operational metrics.

Primary comparison requirements:

- same M3 Max and comparable system conditions;
- exact same upstream model artifact, revision, tokenizer, and quantization;
- exact same prompt token sequence and generation length at each context;
- gate contexts of 8,192, 32,768 and 131,072 prompt tokens, with the shorter rows taken from the same corpus prefix;
- no prefix-cache hit for primary PP at any context;
- single-sequence TG after each prompt;
- all proposal, verify, accept, correction, rollback/commit and synchronization costs included;
- normal Splash optimizations enabled for the primary comparison;
- at least three paired/interleaved runs per context (ABBA or randomized);
- report median, spread, raw data, environment, settings, and final context position per context.

A result at one context does not cover another. The project goal is to be ahead at every supported length; 1.0.6 requires 8K, 32K and 128K, and later updates extend the sweep toward 512K.

If API boundaries differ, align them or publish separate engine-level and API-level comparisons. Record ANE/GPU usage, residency, KV precision, speculative settings, and cache behavior. Never compare a cold Oxide run to a warmed Splash run.

## 8. Correctness is a hard gate

Performance does not justify semantic drift.

- Preserve exact source quantization semantics.
- Do not lower precision or change KV representation silently.
- Validate QSA/indexer behavior against an independent reference, including causal handling of partial blocks.
- Ensure all execution paths use consistent QSA and recurrent-state semantics.
- For exact-greedy speculative claims, every emitted token must match the target's sequential greedy reference.
- For stochastic speculative decoding, validate the required output distribution separately.
- Rollback/restore must restore every recurrent component and logical position; stale KV/state must not leak into future computation.
- Keep deterministic reduction order where required.
- A top-1-only check is not sufficient evidence for numerical equivalence.
- Never delete, weaken, skip, or conditionally disable tests to make a change pass.

A performance change that fails correctness is rejected, regardless of speedup.

## 9. Rust and Metal rules

### Rust

- Use the repository toolchain and edition; stable Rust unless the repository explicitly changes this.
- Keep dependency direction acyclic.
- Use typed errors at library boundaries.
- Avoid `unwrap()`/`expect()` in production paths unless a documented invariant makes it unavoidable.
- Use `tracing` for library diagnostics.
- Keep allocations out of the token hot path; reuse plans and buffers.
- Every unsafe block requires a `// SAFETY:` explanation.
- Do not add a dependency, public API, ambient environment-variable switch, or alternate runtime without a concrete need.

### Metal

- Metal source is authoritative; build through the repository's kernel build system.
- Update kernel signature metadata and `kernels.lock` whenever a shader contract or digest changes.
- Dispatch dimensions, threadgroup dimensions, and kernel bounds are one contract. Inspect `tid` bounds before changing launch geometry.
- Use SIMD-group operations where appropriate.
- Prefer FP32 accumulation unless the numerical contract explicitly permits another mode and validation passes.
- Respect static/dynamic threadgroup-memory conventions.
- Profile register pressure, occupancy, staging cost, and synchronization; do not infer performance from tile geometry alone.
- Capability-gate newer Metal features and preserve a tested M3/Apple9 path.
- Avoid nondeterministic floating-point atomics where deterministic reductions are required.

## 10. Model, memory, and resource invariants

1. Upstream model artifacts are read-only and unchanged.
2. No persistent Oxide-specific model pack/slab or transformed weight copy for this objective.
3. Temporary kernel staging is allowed; persistent model repacking is not.
4. Source-backed buffers/views outlive all encoded commands that reference them.
5. Streamed data is not evicted while in-flight commands use it.
6. Model weights are immutable; eviction removes residency and never writes back.
7. KV, recurrent state, speculative state, activations, and scratch are runtime state and must be budgeted.
8. Charge all persistent and transient allocations to the memory ledger.
9. Refuse unsafe admission rather than relying on OS swapping.
10. Speculative rollback restores all relevant state and logical position.

## 11. Plans, documentation, and evidence

Keep `plans/` as the detailed planning system. It remains useful and must be updated, not discarded.

- `ARCHITECTURE.md`: cross-version architecture and invariants.
- `AGENTS.md`: operational contract for agents.
- `README.md`: product overview, version index and planning policy.
- `plans/README.md`: the update index, status markers and revision rules.
- `plans/UPDATE.x.y.z.md`: one file per update, with `Specs` (scope, requirements and measurable gates), `Decisions` (binding choices and rejected alternatives), `Tasks` (ordered, atomic work and evidence-backed status) and `Validation` (exact commands, benchmark protocol, raw results and gate status).

Update stale plans where they conflict with the current objective. In particular:

- PP and TG are measured at 8K, 32K and 128K against the paired Splash row, not against an absolute historical threshold.
- Both engines load the same unchanged upstream MLX or GGUF artifact and the same prompt tokens at each context.
- The goal is to beat Splash at every supported context length, up to 512K, not to win one length.
- Splash startup/preparation/warm-up are reported separately from steady-state inference.
- The model artifact is unchanged; no Oxide slab/repack/conversion.

Preserve historical benchmark records. Mark obsolete targets and decisions as superseded; do not delete data or present it as if measured under the new protocol.

For every task, record commit/working-tree state; changed files and key symbols; hypothesis and measured bottleneck; tests and exact commands; correctness/floor results; before/after end-to-end metrics; regressions, limitations and unresolved work.

A task is not complete because it compiles. A release gate is not passed because an agent reports that it should pass.

## 12. Build and validation

Use the repository's current toolchain and scripts. Common commands include:

```bash
cargo build --workspace
cargo build --release
cargo test --workspace
cargo xtask ci
cargo xtask metal
cargo xtask digest
cargo xtask bench micro
cargo run -p oxide-cli -- info
```

Run commands relevant to the change; do not blindly run destructive or lengthy model benchmarks. Never claim Apple Metal validation on a non-Apple host. If the environment cannot run Metal or access the target model/device, perform portable/static checks and clearly mark device validation as not run.

Before reporting completion, inspect the complete diff; confirm no source model file was modified/generated; confirm no prohibited conversion/repacking/re-quantization was introduced; run relevant correctness tests and model floors; run the full benchmark needed for any performance claim; record exact output/environment; identify what remains unproven.

## 13. Required implementation report

End each substantial task with a concise report:

- **Status:** complete / partial / blocked.
- **Baseline:** commit, workload, and measured bottleneck.
- **Changes:** files, symbols, and architectural effect.
- **Correctness:** tests/floors and exact outcomes.
- **Performance:** before/after full-path metrics, repetitions, median and spread.
- **Artifact integrity:** confirm upstream files were unchanged and no prohibited model artifact was created.
- **Deviations:** divergence from plan and why.
- **Remaining work:** concrete next task and blocker, if any.

Do not claim to beat Splash until a fair paired benchmark demonstrates it on the target device.
