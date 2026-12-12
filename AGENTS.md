# AGENTS.md

Operational guide for AI agents and humans working in this repository.

## What this is

Oxide is a native **Rust + Metal** LLM inference engine for Apple Silicon (M3/M4/M5),
built to run large models on machines that cannot hold them (32 GB floor). There is no
Python, MLX, llama.cpp, or C++ runtime. Metal shaders are ours.

Read `docs/implementation/README.md` and `docs/implementation/ARCHITECTURE.md` before
changing architecture. Work proceeds version by version; a version is complete only when
its exit gates are measured.

## Build & test

```bash
cargo build --workspace            # debug
cargo build --release              # release
cargo test --workspace             # unit + integration
cargo xtask ci                     # fmt + clippy + test + digest check
cargo xtask metal                  # compile metal/ → target/metal/default.metallib
cargo xtask digest                 # regenerate kernels.lock
cargo xtask bench micro            # bandwidth/microbench table
cargo run -p oxide-cli -- info     # device + memory report
cargo run -p oxide-cli -- model plan <path> --ram 32G --ctx 32K
```

Platform: `aarch64-apple-darwin`, macOS 26+. Metal compilation needs Xcode.

## Workspace

```
crates/oxide-metal     Metal FFI: device, queue, buffer, heap, residency set, PSO, archives
crates/oxide-tensor    dtype/shape/stride/view; no Metal calls
crates/oxide-io        safetensors, config, tokenizer, slab packer, SSD reader, LoadEstimate
crates/oxide-kernels   build.rs metal→metallib, signature manifest, digests
crates/oxide-ops       op traits + CPU reference + Metal impls
crates/oxide-quant     affine 2/4/6/8, KV codecs, calibration
crates/oxide-models    per-architecture graph definitions
crates/oxide-engine    graph, KV, scheduler, slots, sampler, spec, reasoning, governor, metrics
crates/oxide-serve     axum HTTP: OpenAI / Anthropic / Ollama
crates/oxide-cli       clap CLI
crates/oxide-tui       ratatui
crates/oxide-gui       Tauri 2
xtask                  build/bench/digest orchestration
metal/                 all .metal sources, grouped by op family
```

Dependency direction is strictly:
`metal → tensor → kernels → ops → models → engine → {serve, cli, tui, gui}`.
`io` sits beside `metal`; `quant` beside `ops`. Never introduce a back-edge.

## Code conventions

- Edition 2024, stable Rust. No nightly.
- `#![deny(unsafe_code)]` in every crate except `oxide-metal`, `oxide-io`, `oxide-kernels`.
  Every `unsafe` block needs a `// SAFETY:` comment stating the invariant.
- No `unwrap`/`expect` outside tests and `main`. Use `thiserror` in libraries.
- Public APIs take `&self`/`&mut self` and explicit types; no traits for one implementation.
- Errors are typed; do not stringify at boundaries.
- Logging via `tracing`; never `println!` in library code.
- Keep hot-path allocations out: reuse buffers, no `Vec` per token.
- No environment-variable knobs. Configuration is typed and explicit.

## Metal conventions

- Static threadgroup memory **≤ 16 KiB** per kernel (validation layer double-counts to the
  32 KiB cap). Use dynamic threadgroup memory for larger scratch.
- Variants go through **function constants**, not new kernels.
- Every kernel needs a signature entry in the manifest and a digest in `kernels.lock`.
- Memory order: prefer `simdgroup` ops, fp32 accumulation, deterministic reduction order.
- A kernel that claims bitwise equality must be tested against the CPU reference bitwise.
- Metal 4 tensor ops are only valid on M5 + macOS 26.2; gate behind `Capabilities`.

## Data & memory invariants

1. One `MTLBuffer` per safetensors **shard**; tensors are offset views.
2. Streamed experts never alias a mapping that can be evicted.
3. `BufferLease` drops only after command-buffer completion.
4. Experts are immutable: eviction drops the slot, never writes back.
5. Only KV spills to disk.
6. Every allocation is charged to the memory ledger; admission control refuses rather than swaps.
7. `os_proc_available_memory()` is the authority for headroom, not `sysctl` totals.

## Model paths

- Source checkpoints: `~/.cache/huggingface/hub` (read-only to us).
- Repacked slabs: `~/.oxide/models/<org>/<name>-oxide/`.
- Runtime state: `~/.oxide/{config.toml,cache,logs}`.
- Never write into the HF cache.

## Performance work

- Measure before changing. `cargo xtask bench micro` gives the bandwidth ceiling.
- Report achieved % of peak, not just tok/s.
- Benchmarks: pinned binary/commit, ABBA interleaving, ≥3 seeds, declared cache state,
  recorded thermal state. No comparisons across commits without both arms re-run.
- Any kernel change that touches a model path must pass that model's `tests/floors/*.json`.
- Regressions beyond the floor are failures, not "close enough".

## Testing

- Unit tests for shape/stride/quant logic, including tails and odd shapes.
- Golden logits: `tests/golden/` (generated artifacts are not committed).
- Floors: `tests/floors/<model>.json` with mean KL, p99, NLL delta, top-1 flips.
- CLI output that must stay stable is asserted directly in tests.
- CI is local `cargo xtask ci`; there is no hosted workflow, and `cargo miri` is not run because the toolchain is stable.

## Scope discipline

Out of scope for v1: vision, audio, video, VAE/diT, multi-engine plugin ABI, ANE,
training/fine-tuning, x86 builds, M1/M2 tuning. If it is not in a version gate under
`docs/implementation/`, it does not go in.
