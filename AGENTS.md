# AGENTS.md — Project Oxide

Operational contract for human contributors and AI agents. These instructions apply to the entire repository unless a deeper `AGENTS.md` provides narrower rules.

## 1. Project source of truth

Oxide is a native Rust + Metal inference engine for Apple Silicon (M3/M4/M5). Read the relevant source before proposing or changing implementation. Documentation is an engineering contract, not proof that code already implements it.

Authority order when information conflicts:

1. User-approved requirements for the active task.
2. Active version specification: `docs/implementation/<version>/SPECS.md`.
3. Binding decisions: `docs/implementation/<version>/DECISIONS.md`.
4. Cross-version architecture/invariants: root `ARCHITECTURE.md`.
5. Ordered task breakdown: `docs/implementation/<version>/TASKS.md`.
6. Validation procedure and recorded evidence: `docs/implementation/<version>/VALIDATION.md`.
7. `docs/implementation/README.md`, `README.md`, `HOW-IT-WORKS.md` and other explanatory docs.
8. Existing code, tests and benchmark output are evidence of actual behaviour; they do not silently override an approved requirement. When code and an approved spec disagree, report a discrepancy and request a decision before changing the contract.

Never rely on a deleted root `PLAN.md`. Version plans live under `docs/implementation/<version>/`.

## 2. Planning document system

`ARCHITECTURE.md` is the single cross-version architecture document. Do not create a second architecture authority under `docs/implementation/`.

Every version directory contains exactly these four planning documents:

| File | Contract |
|---|---|
| `SPECS.md` | Scope, goals, non-goals, APIs/behaviour, invariants, requirements and release gates. States what must be true. |
| `TASKS.md` | Small, ordered implementation tasks, dependencies, task status, files/symbols and task-level acceptance criteria. States what work is done. |
| `DECISIONS.md` | Binding technical choices, reasons, alternatives rejected, consequences and unresolved decisions. States why the implementation has this shape. |
| `VALIDATION.md` | Reproducible test/benchmark commands, expected results, baseline data, actual results and exit-gate status. States how claims are proved. |

### 2.1 Rules for editing plans

- Read all four active version documents plus `ARCHITECTURE.md` and the version index before changing a plan.
- Read the relevant source, tests, kernel signatures and benchmark artifacts. Never expand a roadmap sentence into invented implementation facts.
- Preserve historical measurements and completed work. Do not overwrite an old result with a newer number; append a dated/commit-pinned record.
- Use the status legend consistently: `[ ]` todo, `[~]` in progress, `[x]` done with evidence, `[!]` blocked.
- `[x]` requires a concrete source/test/benchmark reference. A compile-only result does not close a correctness or performance task.
- Every task must have an ID, objective, verified current state, relevant files/symbols, ordered implementation notes, constraints, dependencies and acceptance criteria.
- Every release gate must identify workload, model revision, device, metric, threshold and measurement protocol. Avoid undefined terms such as “fast”, “production-ready” or “close enough”.
- Separate facts, assumptions, proposed decisions and blocked questions. Do not write an inference as a verified fact.
- Do not silently relax a floor, alter a model revision, change an API contract or move work between versions.
- Keep `README.md`/`docs/implementation/README.md` status links consistent with the version documents when a version changes state.
- Keep `CHANGELOG.md`, `tests/bench/` and `tests/floors/` consistent with a release; never fabricate the measurement artifact.

### 2.2 Change control

An approved specification is frozen for implementation. If repository evidence makes it impossible or unsafe to follow:

1. Stop the affected task before making the conflicting change.
2. Report the task ID, requirement, source location and exact discrepancy.
3. Explain why the discrepancy matters.
4. Offer alternatives and recommend one with impact analysis.
5. Wait for the planning authority/user to approve the specification change.
6. Record the approved change in `DECISIONS.md`, `SPECS.md` and `TASKS.md` as appropriate before proceeding.

Independent tasks may continue only when they cannot make the blocked decision harder to change.

## 3. Agent roles and handoff

The intended two-agent workflow is:

### Planning / architecture authority — Codex with GPT-6.2 Sol

- Inspect the repository and current benchmark evidence.
- Define technical decisions, interfaces, invariants, tasks and validation.
- Produce and adversarially review the four version documents.
- Approve specification changes.
- Review the actual Git diff and executed validation evidence.
- Accept/reject milestone completion.

The planning agent should not spend its usage budget doing routine implementation when the assigned implementer can do it. It must not claim tests passed without evidence.

### Implementation agent — OpenCode with DeepSeek

- Read the approved four-file plan and root `AGENTS.md` before editing.
- Implement the assigned task only.
- Follow approved interfaces and decisions; do not redesign the architecture.
- Add/update tests and run the prescribed validation.
- Report changed files, commands, results, acceptance criteria, deviations and blockers.

The implementation agent does not approve its own architectural deviations or mark a release gate as passed based only on its report.

### Handoff boundary

The Git repository is the shared source of truth. Handoff consists of the approved commit/specification, task ID, implementation commit(s), diff, test logs and benchmark artifact. Do not assume that the other agent has access to conversation history or private reasoning.

## 4. Required task execution protocol

Before editing:

1. Identify `git status`, branch and HEAD. Do not overwrite uncommitted user changes.
2. Read `ARCHITECTURE.md` and all four documents for the active version.
3. Read the relevant implementation, caller/callee path, tests, kernel manifest/signature and digest conventions.
4. Verify that the checked-out source matches the spec assumptions.
5. State the task ID, files/symbols to touch, invariants and test plan.
6. Stop and report blockers rather than guessing.

During implementation:

- Work on one assigned task at a time unless parallel tasks have independent interfaces and non-overlapping files.
- Make the smallest complete change. Avoid unrelated cleanup and speculative abstractions.
- Preserve existing APIs and observable behaviour unless the spec explicitly changes them.
- Do not remove, weaken, skip or conditionally disable tests to make a task pass.
- Do not introduce crates, feature flags, environment-variable knobs or public API surface without approval.
- Do not silently change numerical precision, quantization, tensor layouts, state ownership or synchronization.
- Update Metal signatures and `kernels.lock` whenever the corresponding shader contract/digest changes.
- Do not run destructive benchmarks, overwrite user artifacts or download large model checkpoints without authorization.

After implementation:

1. Inspect the complete diff, not only the edited function.
2. Run task-level tests first, then the required workspace validation.
3. Record exact commands and unabridged pass/fail summaries.
4. Update only task status that has evidence.
5. Provide an implementation report with: status, files/symbols, design details, commands, test results, criterion-by-criterion result, deviations, blockers and next task.

## 5. Build and validation commands

Platform: `aarch64-apple-darwin`, macOS 26+ and Xcode command-line tools for Metal compilation. Use the repository Rust toolchain file.

```bash
cargo build --workspace
cargo build --release
cargo test --workspace
cargo xtask ci
cargo xtask metal
cargo xtask digest
cargo xtask bench micro
cargo run -p oxide-cli -- info
cargo run -p oxide-cli -- model plan <path> --ram 32G --ctx 32K
```

Do not claim these commands were run unless the current environment supports Apple Metal and they were actually executed. On non-Apple hosts, use static inspection and portable tests, and explicitly mark Metal/device validation as not run.

## 6. Rust conventions

- Rust edition 2024, stable toolchain; no nightly.
- `#![deny(unsafe_code)]` in every crate except the explicitly permitted FFI/IO/kernel crates. Every unsafe block needs a `// SAFETY:` comment explaining the invariant.
- No `unwrap()`/`expect()` outside tests and `main` unless the existing documented invariant makes it unavoidable and the exception is justified.
- Use typed errors (`thiserror` in libraries); do not stringify errors at layer boundaries.
- Public APIs use explicit types and `&self`/`&mut self`; do not introduce a trait for a single implementation without a proven extension point.
- Logging uses `tracing`; no `println!` in library code.
- Keep allocations out of the token hot path; reuse buffers and plans.
- Configuration is typed and explicit. Do not add runtime behaviour controlled by ambient environment variables.

## 7. Metal conventions

- Static threadgroup memory ≤ 16 KiB by repository convention; use the dynamic threadgroup-memory path for larger declared scratch.
- Use function constants for supported kernel variants rather than proliferating nearly identical kernels.
- Every shader has a signature entry and a digest in `kernels.lock`.
- Prefer SIMD-group operations, FP32 accumulation and deterministic reduction order where required by the reference contract.
- A kernel claiming bitwise equality must be tested bitwise against its declared CPU/reference implementation.
- Metal 4 tensor operations are M5 + macOS 26.2+ capability-gated; Apple9/M3 must keep a tested path.

## 8. Data, memory and model invariants

1. One `MTLBuffer` per safetensors shard; tensors are offset views.
2. Streamed experts do not alias memory that may be evicted.
3. Buffer leases outlive every encoded command that reads them.
4. Experts are immutable; eviction drops the slot, never writes back.
5. Only KV spills to disk.
6. All allocations are charged to the memory ledger, including temporary batch plans and snapshots.
7. Refuse admission rather than silently swap or exceed configured process/Metal budgets.
8. `os_proc_available_memory()` is the process-headroom authority.
9. Source checkpoints/HF cache are read-only; runtime state stays under `~/.oxide`.
10. A speculative rollback must restore every recurrent component and logical position. Stale KV beyond the restored logical position must not be visible to subsequent attention rows.

## 9. Performance and numerical correctness

- Measure the end-to-end path before tuning an isolated kernel.
- Record bytes/token, effective in-plan GB/s, GPU time, host encode/wait, dispatch counts, thermal state and memory pressure.
- Use pinned release binaries, declared cache state, ABBA interleaving and at least three independent runs.
- Do not compare measurements from different commits unless both arms are rerun under the same conditions.
- Report medians and tail windows, not the fastest observation.
- Keep model-specific quality floors. A change that fails the floor is a regression even when it improves tok/s.
- Exact speculative output must match the target reference at every emitted token. Approximate proposals are permitted; approximate acceptance is not permitted for the exact-greedy performance claim.

### Active 1.0.6 release exception

The Qwen4-35B-A3B 4-bit `1.0.6` update has explicit user-set performance gates:

- PP target 1,500 tok/s, with a release floor of 1,350 tok/s under the defined 4K coding-prompt benchmark.
- TG 250 tok/s sustained, single sequence, under the defined 128K-prompt / 75K-token-generation benchmark.

Read `docs/implementation/1.0.6/{SPECS,TASKS,DECISIONS,VALIDATION}.md`. These are release requirements, not optional optimization notes and not deferred to 1.3.0. A synthetic repeated-token microbenchmark or a short speculative burst does not pass them.

## 10. Scope discipline

Out of scope unless an approved version spec adds them: vision, audio, video, VAE/DiT, training/fine-tuning, x86, M1/M2 tuning, private ANE APIs and a second inference runtime/container. If work is not in an approved version scope, do not add it opportunistically.
