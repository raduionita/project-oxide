# Oxide implementation plan

A native Rust + Metal LLM inference engine for Apple Silicon (M3/M4/M5), designed to run large models on machines that cannot hold them.

Every version has its own directory with four files: `SPECS.md` (what the version must do), `TASKS.md` (the atomic work and its status), `DECISIONS.md` (the choices and the reasons behind them) and `VALIDATION.md` (measurements, tests and exit gates). A miss is recorded as a miss.

Cross-version material (locked decisions, the code-path contract, architecture, gate protocol, risks and reference adaptations) lives in [ARCHITECTURE.md](ARCHITECTURE.md).

---

**Status legend:** `[ ]` todo · `[~]` in progress · `[x]` done · `[!]` blocked
**Golden rule:** an update is done only when its *exit gates* are measured, not when the code compiles.

> The plan is organized as **versions**, one directory per version. Generic, model-agnostic work ships in the `0.x` line. Each target model gets its own minor in the `1.x` line and ships a registered code path that the engine selects automatically. After the three target models run correctly, `1.3.0` is the cross-model optimization version where speed becomes a gate. `1.4.0` turns the TUI into an agent terminal. `1.5.0` adds LoRA adapter serving and `1.6.0` adds native decision models (System One: the Jev / Kev / Laya / Clef class). Future models continue at `1.7.x+`. Fine-tunes, revisions and quant variants are patch versions next to the model they belong to.

> **Format scope is locked (see §3.6).** One ingest format - `config.json` + `*.safetensors` + `tokenizer.json` - and one runtime format - the Oxide slab. GGUF, MXFP4/NVFP4, AQLM/QTIP and Core ML are not runtime formats in this engine. On M3, the design floor, decode already runs at 97–98% of peak bandwidth, so a second container buys no speed; the only levers left are **fewer bytes per weight** and **more quality per bit**, and both live in the slab's payload, not in its wrapper.

**Gate policy (locked by this plan):**

- Updates `0.1.0` through `1.2.0` gate **correctness, tests, leaks, and no harmful changes**. Performance is measured, committed and reported, but is **not** an exit gate.
- `1.3.0` is the first update with **speed gates**. Its speed minimum is the model's own prior measured result, never a hand-picked target. A change that lowers a gated metric fails.
- Every update after `1.3.0` inherits the no-regression speed policy.
- `1.4.0` gates interface behavior, approval integrity and frame cost; it inherits the no-regression rule for every model path.
- `1.5.0` (adapters) and `1.6.0` (decision models) arrive after the baseline is frozen: each must prove every earlier path is unchanged against the `1.3.0` baseline, and each new path is baselined and gated from its own first committed measurement.
- The hard goal is unchanged: the engine must select the most efficient code path for the exact model variant. Selection is verified functionally from `1.0.0`; its speed proof is enforced from `1.3.0`.

## 0. How versions work

### 0.1 Semver policy

| Version | Meaning | Examples |
|---|---|---|
| `0.x.0` | Generic engine update. No model-specific tuning. | `0.2.0` execution core, `0.3.0` kernels, `0.8.0` format freeze |
| `0.x.y` | Fix or tooling patch inside the generic line. | `0.3.1` kernel bugfix |
| `1.x.0` | A new model code path, a new capability (adapters, decision models), the cross-model optimization update, or a platform/interface update. | `1.0.0` Qwen4-35B-A3B, `1.3.0` optimization, `1.4.0` agent terminal, `1.5.0` adapters, `1.6.0` decision models |
| `1.x.y` | Revision, fine-tune, quant variant or performance patch for that model line. | `1.0.1` Qwen4 4-bit optimization, `1.0.2` Qwen4 MTP, `1.1.1` 27B MTP, `1.3.1` 27B optimization |
| `2.0.0` | Engine generation change (breaking internal ABI, Metal baseline shift). | reserved |

Rules:

- A version is tagged only after its gates are measured and its bench matrix is committed.
- A model's **minor** version changes only when a new architecture is added. A new fine-tune, re-upload, tokenizer or quant does **not** bump the minor; it is a patch.
- The three target models occupy `1.0.0`, `1.1.0`, `1.2.0`; `1.3.0` is the cross-model optimization version; `1.4.0` is the agent-terminal platform version; `1.5.0` adds adapter serving and `1.6.0` adds decision models. Future models start their own line at `1.7.x`.
- `0.8.0` is the last generic version and the only `0.x` one allowed to change the packed slab format. It freezes the container and the quant quality ladder *before* `1.0.0` writes artifacts that must never be repacked.
- Pre-release tags (`1.0.0-rc.1`) are allowed while gates are open. The final tag requires all gates green.
- The engine prints both the binary version and the selected code-path version at startup.

### 0.2 Version order

```
0.1.x Foundation            (0.1.0) [DONE]
  └─► 0.2.x Execution core  (0.2.0)
        └─► 0.3.x Quantization & kernels (0.3.0)
              └─► 0.8.x Format freeze & quant ladder (0.8.0, 0.8.1 CLI pack, 0.8.2 Stats, 0.8.3 Pre-1.0 base)
                    └─► 1.0.x Qwen4-35B-A3B (1.0.0)
                          └─► 1.1.x Qwen3.8-27B (1.1.0)
                                └─► 1.2.x Qwen3.8-Flash-Next (1.2.0)
                                      └─► 1.3.x Cross-model optimization (1.3.0)
                                            └─► 1.4.x Agent terminal (1.4.0)
                                                  └─► 1.5.x Adapters (1.5.0)
                                                        └─► 1.6.x Decision models (1.6.0)
                                                              └─► 1.7.x+ future models
0.4.x Serving, 0.5.x Speculative, 0.6.x Interfaces and 0.7.x Hardening run in parallel after 0.2.0.
```

Versions `0.4.0`, `0.5.0`, `0.6.0` and `0.7.0` may run in parallel with the model lines once `0.2.0` lands; they do not block model correctness. `0.8.0` must be tagged before `1.0.0` starts, because it freezes the container `1.0.0` packs into and it is the last point at which that container can be proven on a real checkpoint.

### 0.3 Version checklist (every version)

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

## Versions

| Version | Title | Status | Notes |
|---|---|---|---|
| [0.1.0](0.1.0/SPECS.md) | Foundation | done |  |
| [0.2.0](0.2.0/SPECS.md) | Execution core (4 weeks) | done |  |
| [0.3.0](0.3.0/SPECS.md) | Quantization and kernel framework (4-5 weeks) | done |  |
| [0.4.0](0.4.0/SPECS.md) | Serving, scheduling, reasoning, loop executor | done |  |
| [0.5.0](0.5.0/SPECS.md) | Speculative decoding framework (3 weeks) | done |  |
| [0.6.0](0.6.0/SPECS.md) | Interfaces (4 weeks; notarized distribution deferred) | done |  |
| [0.7.0](0.7.0/SPECS.md) | Hardening (continuous) | done |  |
| [0.8.0](0.8.0/SPECS.md) | Format freeze, quant ladder and conformance run (3 weeks) | done |  |
| [0.8.1](0.8.1/SPECS.md) | CLI pack target | done |  |
| [0.8.2](0.8.2/SPECS.md) | Stats | done |  |
| [0.8.3](0.8.3/SPECS.md) | Pre-1.0 base | done |  |
| [1.0.0](1.0.0/SPECS.md) | Qwen4-35B-A3B | done |  |
| [1.0.1](1.0.1/SPECS.md) | Qwen4-35B-A3B 4-bit | done |  |
| [1.0.2](1.0.2/SPECS.md) | MTP/speculative wiring | done |  |
| [1.0.3](1.0.3/SPECS.md) | Qwen4-35B-A3B PLE and n-gram tables | done |  |
| [1.0.4](1.0.4/SPECS.md) | 128K context and KV tiering | done |  |
| [1.0.5](1.0.5/SPECS.md) | DFlash2 implementation + compatibility | done |  |
| [1.0.6](1.0.6/SPECS.md) | Qwen4-35B-A3B 4bit: batched prefill, grouped MoE | in progress | TG met by block verify; PP open (216.8 tok/s at 32k against a 2000 target) |
| [1.0.7](1.0.7/SPECS.md) | 6-bit variant | planned |  |
| [1.0.8](1.0.8/SPECS.md) | 8-bit variant | planned |  |
| [1.1.0](1.1.0/SPECS.md) | Qwen3.8-27B | planned |  |
| [1.1.1](1.1.1/SPECS.md) | MTP wiring | planned |  |
| [1.1.2](1.1.2/SPECS.md) | Speculative decode | planned |  |
| [1.1.3](1.1.3/SPECS.md) | Looped variant | planned |  |
| [1.2.0](1.2.0/SPECS.md) | Qwen3.8-Flash-Next | planned |  |
| [1.2.1](1.2.1/SPECS.md) | MTP and speculative tree | planned |  |
| [1.2.2](1.2.2/SPECS.md) | Hyper-connection fusions | planned |  |
| [1.2.3](1.2.3/SPECS.md) | 64 GB arm | planned |  |
| [1.3.0](1.3.0/SPECS.md) | Cross-model optimization (speed gates) | planned |  |
| [1.3.1](1.3.1/SPECS.md) | 27B follow-up | planned |  |
| [1.3.2](1.3.2/SPECS.md) | Qwen4 follow-up | planned |  |
| [1.3.3](1.3.3/SPECS.md) | Flash-Next follow-up | planned |  |
| [1.4.0](1.4.0/SPECS.md) | Agent terminal (opencode/pi-class TUI) | planned |  |
| [1.5.0](1.5.0/SPECS.md) | Adapters (LoRA) | planned |  |
| [1.6.0](1.6.0/SPECS.md) | Decision models (System One) | planned |  |
| [1.7.0](1.7.0/SPECS.md) | Future models and architecture expansion | planned | planned work and the onboarding protocol |
