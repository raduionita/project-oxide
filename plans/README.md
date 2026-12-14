# Oxide update plans

One file per update: `UPDATE.x.y.z.md`. Every file carries the same four sections.

| Section | Contract |
|---|---|
| `## Specs` | goal, scope, target configuration, non-goals, exit gates |
| `## Decisions` | binding choices, measured ceilings, rejected routes |
| `## Tasks` | ordered atomic work, status and acceptance |
| `## Validation` | protocol, measured state, evidence, gate status |

Status markers: `[ ]` todo, `[~]` in progress, `[x]` done with evidence, `[!]` blocked, `[S]` superseded. A checked task is not release proof; the gates in the same file decide that.

## Active

| Update | Goal | State |
|---|---|---|
| [1.0.6](UPDATE.1.0.6.md) | Qwen4-35B-A3B 4-bit above the `goal.json` PP/TG targets | **WIP**, gates open |

1.0.6 is the only update with active performance work. Everything else is queued behind it. Its target is [`tests/bench/goal.json`](../tests/bench/goal.json). Source-semantics, correctness and timing prerequisites come before performance tuning.

## Queue

| Update | Goal | State |
|---|---|---|
| [1.0.7](UPDATE.1.0.7.md) | 6-bit quality arm from the upstream distribution | planned, off the critical path |
| [1.0.8](UPDATE.1.0.8.md) | 8-bit quality arm from the upstream distribution | planned, off the critical path |
| [1.1.0](UPDATE.1.1.0.md) | Qwen3.8-27B dense hybrid | planned |
| [1.1.1](UPDATE.1.1.1.md) | MTP wiring for the 27B path | planned |
| [1.1.2](UPDATE.1.1.2.md) | speculative decode for the 27B path | planned |
| [1.1.3](UPDATE.1.1.3.md) | looped 27B variant | planned |
| [1.2.0](UPDATE.1.2.0.md) | Qwen3.8-Flash-Next 125B with tiered experts | planned |
| [1.2.1](UPDATE.1.2.1.md) | MTP and speculative tree for Flash-Next | planned |
| [1.2.2](UPDATE.1.2.2.md) | hyper-connection fusions | planned |
| [1.2.3](UPDATE.1.2.3.md) | 64 GB resident arm | planned |
| [1.3.0](UPDATE.1.3.0.md) | cross-model baseline and no-regression gates | planned |
| [1.3.1](UPDATE.1.3.1.md) | 27B follow-up | planned |
| [1.3.2](UPDATE.1.3.2.md) | Qwen4 follow-up | planned |
| [1.3.3](UPDATE.1.3.3.md) | Flash-Next follow-up | planned |
| [1.4.0](UPDATE.1.4.0.md) | agent terminal | backlog |
| [1.5.0](UPDATE.1.5.0.md) | LoRA adapters | backlog |
| [1.6.0](UPDATE.1.6.0.md) | decision models | backlog |
| [1.7.0](UPDATE.1.7.0.md) | future models and architecture expansion | backlog |

## Archive

Done and kept for posterity. The numbers are the record of what shipped; do not re-run them as if they were current gates.

| Update | Goal |
|---|---|
| [0.1.0](UPDATE.0.1.0.md) | foundation: workspace, Metal layer, memory ledger, first kernels |
| [0.2.0](UPDATE.0.2.0.md) | execution core and reference path |
| [0.3.0](UPDATE.0.3.0.md) | quantization and kernel framework |
| [0.4.0](UPDATE.0.4.0.md) | serving, scheduling, reasoning, loop executor |
| [0.5.0](UPDATE.0.5.0.md) | speculative decoding framework |
| [0.6.0](UPDATE.0.6.0.md) | interfaces: TUI, GUI, packaging |
| [0.7.0](UPDATE.0.7.0.md) | hardening: soak, fuzz, floors, CI |
| [0.8.0](UPDATE.0.8.0.md) | format freeze, quant ladder, conformance run |
| [0.8.1](UPDATE.0.8.1.md) | CLI pack target |
| [0.8.2](UPDATE.0.8.2.md) | per-turn stats and session logs |
| [0.8.3](UPDATE.0.8.3.md) | pre-1.0 base fixes |
| [1.0.0](UPDATE.1.0.0.md) | Qwen4-35B-A3B base path |
| [1.0.1](UPDATE.1.0.1.md) | Qwen4 4-bit optimization pass |
| [1.0.2](UPDATE.1.0.2.md) | MTP and speculative wiring |
| [1.0.3](UPDATE.1.0.3.md) | PLE and n-gram tables |
| [1.0.4](UPDATE.1.0.4.md) | 128K context and KV tiering |
| [1.0.5](UPDATE.1.0.5.md) | DFlash2 draft head |

## Rules

- Read the root docs, the active update file, the source, tests, kernel signatures and bench artifacts before revising a plan.
- Separate verified fact, assumption, proposed work and open question. Never claim code exists because a plan says so.
- Every `[x]` needs a source, test or benchmark reference. Every gate states model, revision, device, prompt and output length, cache state, metric, target record, timing boundary, warm-up, repetitions and statistic.
- Mark an old decision or gate `[S]` and record the replacement. Never delete a measurement or present it as if it were taken under the new protocol.
- Version identity is inconsistent: `Cargo.toml` says 1.0.3, the plan is 1.0.6, and `CHANGELOG.md` already lists 1.0.6. Recorded as D-032 in [1.0.6](UPDATE.1.0.6.md); it stays unresolved until the metadata is fixed.
