# Oxide

A native Rust + Metal inference engine for Apple Silicon, built to run models that do not fit in memory and to win on measured throughput rather than on wrappers.

No Python, no MLX runtime, no llama.cpp, no C++ engine underneath. The Metal shaders, KV cache, weight streaming and scheduler are Oxide code. It targets M3/M4/M5 Macs with a 32 GB floor.

**Main goal:** achieve the highest sustainable PP and TG throughput at every supported context length.

**Current objective:** Qwen4-35B-A3B 4-bit on an M3 Max with 64 GB, up to a 512K context. The 1.0.6 target is [`tests/bench/goal.json`](tests/bench/goal.json).

| Metric | Workload | Goal |
|---|---|---:|
| Prompt processing | exactly 502 uncached prompt tokens | median Oxide tok/s above 1,526 |
| Token generation | exactly 9,218 tokens continuing from that PP state | median Oxide tok/s above 156 |

These are end-to-end targets. A synthetic repeated-token run, isolated kernel rate, short speculative burst or result at another prompt length does not satisfy them. The goal file also reports TTFT 515 ms, a 512K context limit and 21.6 GB memory as operational diagnostics. The gates are open, with work tracked in [`plans/UPDATE.1.0.6.md`](plans/UPDATE.1.0.6.md).

## How it fits together

```text
oxide-cli · oxide-serve · oxide-tui · oxide-gui    interfaces and HTTP dialects
oxide-engine        graph · KV · scheduler · spec decode · governor · metrics
oxide-models        architectures, reference semantics, registry
oxide-ops           op traits, CPU reference, Metal implementations
oxide-quant         upstream quant decoders, KV codecs
oxide-io            format readers, tensor index, fingerprints, streamed reads
oxide-kernels       metallib build, kernel signatures, digests
oxide-metal         device, queue, buffer, heap, residency set
oxide-tensor        dtypes, shapes, strides, views
```

Each layer depends only on the lines below it, so nothing low-level reaches back into model or serving code.

The rest of the design, including execution contracts, kernel rules and the benchmark protocol, lives in [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Model artifacts

Oxide's artifact contract is to read upstream MLX or GGUF artifacts without rewriting them. No conversion, no repack, no slab, no re-quantization, no second copy in a friendlier layout, no touching the HF cache. The required resident data path is one source-backed buffer per shard with tensor offset views; anything the kernels cannot consume directly is decoded on the fly in registers or threadgroup memory.

That is a hard constraint, not a preference. The current Qwen4 `quant_buf` path still copies tensors and converts BF16 scales and biases into model-lifetime F16 buffers. That is an open 1.0.6 artifact-semantics and loader-compliance blocker, not an approved exception; T00.6 in [`plans/UPDATE.1.0.6.md`](plans/UPDATE.1.0.6.md) tracks it. Existing rows remain historical diagnostics and cannot satisfy the gate. Details and the permitted exceptions are in [`ARCHITECTURE.md`](ARCHITECTURE.md) section 2.

Beyond the artifact itself, the engine does codec work where it changes bytes read per token: KV compression (affine 4/8-bit, INT8 with bf16 queries, rotation plus vector quantization) is runtime state, so it is Oxide's to choose.

## Build

Prerequisites: macOS 26+, Apple Silicon, Xcode command line tools for the Metal compiler, and Rust stable from `rust-toolchain.toml`.

```bash
cargo build                 # debug workspace build
cargo build --release       # the one to measure
cargo xtask metal           # metal/ -> target/metal/default.metallib
cargo xtask ci              # fmt + clippy + tests + kernel digest check
cargo test --workspace
cargo xtask digest          # regenerate kernels.lock after a shader change
```

The binary lands at `target/release/oxide`, or install it:

```bash
cargo install --path crates/oxide-cli
```

Before installing, `cargo run -p oxide-cli -- <verb>` is the same thing.

## Quickstart

Every command reports what it did and refuses with a typed reason rather than guessing.

```bash
# device, unified memory, available memory, storage roots, Metal family
oxide info

# inspect a checkpoint without loading weights
oxide model inspect ~/.cache/huggingface/hub/models--<org>--<model>/snapshots/<rev>

# will it fit, and what will it cost? RESIDENT, PARTIAL n% or STREAM-ONLY
oxide model plan <checkpoint> --ram 64G --ctx 128K

# a hard cap is a refusal, not a warning
oxide model plan <checkpoint> --max-memory 24G --max-metal 20G

# what is already on disk, with fit badges against the live budget
oxide model list --ram 64G

# run it
oxide run <checkpoint> --prompt "Hello" --max-tokens 256
oxide run <checkpoint> --prompt "Write a parser" --max-tokens 512 --stop "</answer>" --seed 7 --spec 3

# serve it: OpenAI /v1/chat/completions, Anthropic /v1/messages, Ollama /api/chat
oxide serve <checkpoint> --bind 127.0.0.1:8080 --capacity 4 --max-context 131072
```

### Stats and run logs

Each generation ends with a meta block that is not part of the output text:

```text
stats        PP TPS 119.5 (17 tok / 142.3 ms) · TG TPS 31.2 (16 tok / 512.8 ms)
             TTFT 148.1 ms · total 660.9 ms · stop eos
log          ~/.oxide/logs/session-cli-8123-000001.jsonl
```

`oxide run` and `oxide model generate` append one JSONL line per invocation to `~/.oxide/logs`. `--session` names the file, `--log-dir` moves the directory, `--no-log` turns it off. `oxide serve` uses the `x-oxide-session` header and returns the id in `oxide.session_id`. The log stores a SHA-256 of the prompt token ids, counts, timings and rates, never prompt or output text.

### Benchmarks and floor checks

```bash
oxide bench copy --bytes 1G --iterations 10      # machine copy ceiling
oxide bench mem --bytes 20G                      # allocation headroom
oxide bench fill --bytes 64M                     # end-to-end shader path
oxide bench gemv --rows 32768 --cols 16384 --group 64 --iterations 20 --passes 5
oxide bench matrix --out tests/bench/<version>.json
oxide bench cache --kernel gemv_q4               # pipeline archive round-trip

oxide logit info tests/golden/<dump>
oxide logit compare tests/golden/<candidate> --reference tests/golden/<reference> --floor tests/floors/<model>.json
oxide logit selftest
```

`bench gemv` measures 387-391 GB/s on an M3 Max 40-core, 97-98% of the 400 GB/s peak. Decode is bandwidth-bound, which is why format work here means fewer bytes per weight, not a cleverer kernel.

## Model support

| Model | Shape | Status |
|---|---|---|
| Qwen4-35B-A3B | 40L: 10 attention + 30 GDN, 256 experts x 8 active, PLE ~10.7 GiB, hyper-connections | shipped in 1.0.0, GPU-resident path |
| Qwen3.8-27B | hybrid GDN + attention, 24Q/4KV, head_dim 256, dense 64L | target, 1.1.0 |
| Qwen3.8-Flash-Next | ~125B total / ~6B active, 512 experts, PLE, sparse attention, 4-stream hyper-connections | target, 1.2.0 |

No default model, and every `oxide model list` entry carries a fit verdict against the live budget.

Expert streaming is designed but not shipped: the 1.0.0 path maps the 4-bit shards resident. Tiered experts land with the Flash-Next work in 1.2.0, where the model genuinely does not fit.

`Qwen/Qwen3-0.6B-MLX-4bit` is deliberately absent from this table. It is the 0.8.0 conformance fixture, used to prove the engine against a checkpoint this repository did not produce. It has no registered code path and no throughput claim.

## Storage

```text
~/.oxide/
├── config.toml
├── cache/                  # KV spill pages, pipelines, calibration
└── logs/                   # one JSONL line per generation
~/.cache/huggingface/hub/   # source checkpoints, read-only to Oxide
```

Source checkpoints stay where the user put them. Oxide never writes to the HF cache and keeps no second copy of a model.

## Status

`0.1.0` through `0.8.3` are complete: execution core, quantization framework, serving, hardening, slab freeze and the CLI/stat patches. The 0.7.0 soak ran 86,400 s with zero leaked leases, zero stale leases and zero ledger drift. 0.8.0 froze the container against a real published checkpoint, 704/704 tensors round-tripping byte-identically.

`1.0.0` shipped Qwen4-35B-A3B on its own GPU-resident path: 4-bit shards mapped in place, 557 dispatches per token in one submission across two command buffers, mean KL 5.5e-11 and 24/24 greedy agreement against the CPU reference. Those numbers were taken under the 1.0.0 protocol and are not evidence against the current PP/TG gates.

Next: beat the 1.0.6 goal benchmark, then broaden the performance sweep toward 512K, then Qwen3.8-27B, Flash-Next, adapters and decision models.

## Planning and versions

`plans/` is the detailed planning, task and evidence system. One file per update, `plans/UPDATE.x.y.z.md`, with four sections:

| Section | Contract |
|---|---|
| `## Specs` | scope, goals, non-goals, invariants, measurable exit gates |
| `## Decisions` | binding choices, rejected alternatives, consequences |
| `## Tasks` | ordered atomic work, dependencies, status, files and symbols |
| `## Validation` | exact commands, workload, environment, results, raw evidence, gate status |

[`plans/README.md`](plans/README.md) carries the index, the status markers and the rules for revising a plan. Updates through 1.0.5 are done and kept in compressed form; their recorded numbers stay historical.

### Authority

1. Current user-approved requirements and hard constraints.
2. [`ARCHITECTURE.md`](ARCHITECTURE.md).
3. Active update `Specs` in `plans/UPDATE.x.y.z.md`.
4. Binding `Decisions` in the same file that do not conflict with the above.
5. `Tasks` in the same file.
6. `Validation` for procedure and evidence.
7. This README and other explanatory docs.
8. Source, tests, logs and benchmark artifacts as evidence of actual behavior.

[`AGENTS.md`](AGENTS.md) governs how an agent works; where it disagrees with a version doc about procedure, it wins.

When an old document conflicts with the current objective, mark the old decision or gate **superseded** and record the replacement. Never delete a measurement or present it as if it were taken under the new protocol.

### Version index

| Group | Scope | Status |
|---|---|---|
| 0.x | generic engine: execution core, quantization, serving, streaming, freeze, packaging | done |
| 1.0.0 - 1.0.5 | Qwen4 base path, 4-bit, MTP wiring, PLE/n-gram, 128K context, DFlash2 | done |
| 1.0.6 | Qwen4-35B-A3B 4-bit above the `goal.json` PP/TG targets | **active**, gates open |
| 1.0.7, 1.0.8 | Qwen4 6-bit and 8-bit quality arms, from upstream distributions | planned, off the critical path |
| 1.1.x | Qwen3.8-27B dense hybrid | planned |
| 1.2.x | Qwen3.8-Flash-Next, tiered experts | planned |
| 1.3.x | cross-model optimization and no-regression speed gates | planned |
| 1.4.x - 1.7.x | agent terminal, LoRA adapters, decision models, new families | backlog |

Full list, newest state as recorded in each update file: [0.1.0](plans/UPDATE.0.1.0.md) · [0.2.0](plans/UPDATE.0.2.0.md) · [0.3.0](plans/UPDATE.0.3.0.md) · [0.4.0](plans/UPDATE.0.4.0.md) · [0.5.0](plans/UPDATE.0.5.0.md) · [0.6.0](plans/UPDATE.0.6.0.md) · [0.7.0](plans/UPDATE.0.7.0.md) · [0.8.0](plans/UPDATE.0.8.0.md) · [0.8.1](plans/UPDATE.0.8.1.md) · [0.8.2](plans/UPDATE.0.8.2.md) · [0.8.3](plans/UPDATE.0.8.3.md) · [1.0.0](plans/UPDATE.1.0.0.md) · [1.0.1](plans/UPDATE.1.0.1.md) · [1.0.2](plans/UPDATE.1.0.2.md) · [1.0.3](plans/UPDATE.1.0.3.md) · [1.0.4](plans/UPDATE.1.0.4.md) · [1.0.5](plans/UPDATE.1.0.5.md) · [1.0.6](plans/UPDATE.1.0.6.md) · [1.0.7](plans/UPDATE.1.0.7.md) · [1.0.8](plans/UPDATE.1.0.8.md) · [1.1.0](plans/UPDATE.1.1.0.md) · [1.1.1](plans/UPDATE.1.1.1.md) · [1.1.2](plans/UPDATE.1.1.2.md) · [1.1.3](plans/UPDATE.1.1.3.md) · [1.2.0](plans/UPDATE.1.2.0.md) · [1.2.1](plans/UPDATE.1.2.1.md) · [1.2.2](plans/UPDATE.1.2.2.md) · [1.2.3](plans/UPDATE.1.2.3.md) · [1.3.0](plans/UPDATE.1.3.0.md) · [1.3.1](plans/UPDATE.1.3.1.md) · [1.3.2](plans/UPDATE.1.3.2.md) · [1.3.3](plans/UPDATE.1.3.3.md) · [1.4.0](plans/UPDATE.1.4.0.md) · [1.5.0](plans/UPDATE.1.5.0.md) · [1.6.0](plans/UPDATE.1.6.0.md) · [1.7.0](plans/UPDATE.1.7.0.md)

Statuses: `[ ]` todo, `[~]` in progress, `[x]` done with evidence, `[!]` blocked, `[S]` superseded. A version is not done because it compiles; correctness, performance, stability and validation gates have to pass on the declared hardware.

### Working rules

- Read the root docs, the active version docs, the source, tests, kernel signatures and bench artifacts before revising a plan.
- Separate verified fact, assumption, proposed work and open question. Never claim code exists because a plan says so, and never claim a gate passed without evidence.
- Every `[x]` needs a source, test or benchmark reference. Every gate states model, revision, device, prompt and output length, cache state, metric, threshold, timing boundary, warm-up, repetitions and statistic.
- Every meaningful change: inspect the diff, run the relevant tests and Metal validation on the target device, update shader signatures and `kernels.lock` when contracts change, confirm source hashes are untouched, and append bench evidence with commit and environment identity.
- Never claim Metal validation from a non-Apple host. Say what was static, portable, simulated or real-device.
- Version identity is currently inconsistent: `Cargo.toml` says 1.0.3, the plan is 1.0.6, and `CHANGELOG.md` already lists 1.0.6. Recorded as D-032 in the Decisions section of [`1.0.6`](plans/UPDATE.1.0.6.md); it stays unresolved until the metadata is fixed.

## Requirements

- macOS 26+, Apple Silicon (M3/M4/M5)
- Xcode command line tools
- Rust stable, per `rust-toolchain.toml`

## References

- [1.0.6 goal benchmark](tests/bench/goal.json)
- [Contributor rules](AGENTS.md)

## License

MIT for the engine. Derived algorithms keep their upstream notices.
