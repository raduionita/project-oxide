# Oxide

**A native Rust + Metal inference engine for Apple Silicon that runs models bigger than your RAM.**

Oxide targets M3 / M4 / M5 Macs, a 32 GB memory floor, and the awkward truth that the
interesting models no longer fit. It is written from scratch: no Python, no MLX runtime, no
llama.cpp, no C++ engine underneath. The Metal shaders, the KV cache, the expert tiering, and
the scheduler are all ours.

```
        ┌──────────────────────────────────────────────────────────┐
        │  CLI · TUI · Tauri desktop · OpenAI/Anthropic/Ollama API  │
        └───────────────────────────┬──────────────────────────────┘
                                    │
                     ┌──────────────▼──────────────┐
                     │        oxide-engine         │
                     │ graph · KV · scheduler ·    │
                     │ spec decode · reasoning ·   │
                     │ governor · metrics          │
                     └───────┬─────────────┬───────┘
                             │             │
                ┌────────────▼───┐   ┌─────▼─────────────┐
                │  oxide-models  │   │    oxide-quant    │
                └────────┬───────┘   └─────┬─────────────┘
                         │                 │
                ┌────────▼─────────────────▼────────┐
                │            oxide-ops              │
                │   op traits · CPU reference ·     │
                │   Metal implementations           │
                └────────┬──────────────────────────┘
                         │
        ┌────────────────▼─────────────────┐    ┌──────────────────┐
        │          oxide-kernels           │    │     oxide-io     │
        │  .metal → .metallib · manifests  │    │ safetensors ·    │
        └────────────────┬─────────────────┘    │ slabs · SSD pool │
                         │                      └────────┬─────────┘
                ┌────────▼───────────────────────────────▼────────┐
                │                   oxide-metal                   │
                │  device · queue · buffer · heap · residency set │
                └──────────────────────────────────────────────────┘
```

## Why another engine

Most local engines assume the model fits. On a 32 GB Mac, a 125B mixture-of-experts model
does not — but only a small slice of it is active per token. Oxide treats memory as a
hierarchy from the start:

| Tier | Contents | Mechanism |
|---|---|---|
| Unified memory | dense weights, attention, KV, hot experts | `MTLBuffer` in `MTLResidencySet` |
| Expert cache | warm routed experts | ARC with a protected decode segment |
| NVMe | cold experts, PLE tables, spilled KV | `pread(F_NOCACHE)`, whole 16 KiB pages, 32 readers |
| Disk (repacked) | contiguous expert slabs | one read per expert instead of nine scattered ranges |

Experts are **immutable**: eviction drops the slot, it never writes back. Only KV spills.
A slot is only evictable when its lease is free and it is outside the pinned window, so
"swap the ones not in use" is a structural guarantee, not a policy hope.

**Mixed precision is the default** for over-budget models — hot experts at 4-bit, cold at
2-bit. That is the difference between 15 and 60 tok/s on a 64 GB Mac, and between "does not
run" and "runs at 4–7 tok/s" on 32 GB.

## Features

- **MLX checkpoints, zero-copy.** `config.json` + `tokenizer.json` + safetensors, mmap'd one
  buffer per shard; tensors are offset views, never copies.
- **Hybrid architectures.** Full attention, GQA, QK-Norm, RoPE/YaRN, SwiGLU, gated DeltaNet
  (GDN), hyper-connections, and looped layer blocks with correct per-pass KV indexing.
- **Speculative suite, one verifier.** NGram, draft model, MTP, DFlash/DSpark block drafters,
  emitted as a tree and verified in one pass. Exact rejection sampling by default; lossy
  acceptance policies are opt-in and gated.
- **KV compression.** Affine 4/8-bit, INT8 with bf16 queries, and rotation + vector
  quantization codecs, fused into the KV write path.
- **Reasoning mode.** Token budget, separated `reasoning` and `content` streams, configurable
  post-thinking KV retention, encrypted reasoning round-trip for stateless clients.
- **Honest UX.** Before you load anything, Oxide tells you whether it fits: `RESIDENT`,
  `PARTIAL 46%`, or `STREAM-ONLY`, with predicted hit rate, tok/s range, and TTFT. Live
  memory ledger in CLI, TUI, and GUI. A 32K↔128K context slider that re-plans the budget
  instead of OOMing.
- **Local API.** OpenAI, Anthropic, and Ollama dialects with SSE streaming.

## Quickstart

```bash
# Build
cargo build --release

# What does this machine look like?
cargo run -p oxide-cli -- info

# Inspect a checkpoint without loading weights
cargo run -p oxide-cli -- model inspect ~/.cache/huggingface/hub/models--nace-ai--Qwen3.8-27B-MLX-4bit/snapshots/<rev>

# Will it fit? What will it cost?
cargo run -p oxide-cli -- model plan ~/.oxide/models/qwen38-27b-oxide --ram 32G --ctx 32K

# Run it
cargo run -p oxide-cli -- run --model ~/.oxide/models/qwen38-27b-oxide --prompt "Hello"

# Serve it
cargo run -p oxide-cli -- serve --model ... --port 8080
```

## Model support

| Model | Shape | Status |
|---|---|---|
| Qwen3.8-27B | hybrid GDN + attention, 24Q/4KV, head_dim 256 | target (Phase 1) |
| Qwen4-35B-A3B | 256 experts, 8 active, hyper-connections, loop adapter | target (Phase 4a) |
| Qwen3.8-Flash-Next | ~125B total / ~6B active, 512 experts, PLE, sparse attention | target (Phase 4b) |

No default model. Every entry in `oxide model list` carries a fit verdict against the live
memory budget.

## Storage

```
~/.oxide/
├── config.toml
├── models/<name>-oxide/      # repacked slabs
├── cache/experts/<hash>/     # calibration + routing statistics
├── cache/kv/                 # spilled KV pages
└── cache/pipelines/          # Metal binary archives
~/.cache/huggingface/hub/     # source checkpoints (never modified)
```

## Performance envelope (M3 Max, 40-core, 400 GB/s)

| Workload | Target |
|---|---|
| 27B 4-bit, plain decode | 15–17 tok/s |
| 27B 4-bit + MTP depth 3 | 35–45 tok/s |
| Qwen4-35B-A3B 4-bit, resident | 90–130 tok/s |
| Flash-Next, 64 GB, 2-bit experts | 45–60 tok/s |
| Flash-Next, 32 GB, 32K context | 4–7 tok/s |

Prefill is the wall on 32 GB, not decode: a 128-token chunk touches hundreds of distinct
experts. The plan budgets for it explicitly.

## Status

Phase 0 — foundation. The roadmap, gates, and risk register live in [`PLAN.md`](PLAN.md).
Engineering conventions live in [`AGENTS.md`](AGENTS.md). The original brief is preserved in
[`docs/ORIGINAL_PROMPT.md`](docs/ORIGINAL_PROMPT.md).

## Requirements

- macOS 26+, Apple Silicon (M3/M4/M5)
- Xcode command line tools (Metal compiler)
- Rust stable (see `rust-toolchain.toml`)

## License

MIT (engine). Derived algorithms carry their upstream notices where applicable.
