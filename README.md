# Oxide - high performance inference engine

Oxide is a maximum performance LLM inference engine for Apple Silicon arm64 (M3, M4, M5), built in Rust + Metal.

## Goal

Achieve the highest sustainable PP tok/s, TG tok/s and TTFT ms at every supported context length.

## Overview

Oxide is a layered Cargo workspace for local LLM inference. `oxide-models` provides a dense CPU reference transformer for correctness gates, while `oxide-engine` runs the Qwen4 hybrid attention, gated DeltaNet and PLE runtime with Metal decode, prefill, verification and optional `DFlash2` or MTP speculative decoding. Models load from MLX safetensors checkpoints or GGUF files, with native GGUF blocks kept in their stored format. `oxide serve` exposes the OpenAI, Anthropic, Ollama and Oxide APIs, with `oxide web`, `oxide tui` and `oxide gui` sharing chats and server ownership. See [ARCHITECTURE.md](ARCHITECTURE.md) for the crate graph, execution flows, invariants and known gaps.

## Build

```sh
# requires macOS arm64, Rust edition 2024 and Xcode Metal tools (xcrun metal, xcrun metallib)
# without Metal tools, oxide-kernels embeds no metallib and GPU tests/commands fail or skip as coded
cargo build --workspace
cargo build -p oxide                         # single binary with Tauri desktop shell
cargo build -p oxide --no-default-features   # compute-only binary without Tauri
cargo test --workspace
cargo run -p oxide -- info
cargo xtask digest --check                   # verify kernels.lock against metal sources
cargo xtask ci                               # fmt, clippy, tests, digest, floors, bench matrix, fuzz, TUI gate, UI assets, Tauri check
```

## Usage

```sh
# bare invocation defaults to serve; flags also work without the serve subcommand
oxide serve --model qwen
oxide --model qwen
oxide serve /path/to/checkpoint --host 127.0.0.1 --port 1234
oxide serve /path/to/model.gguf --host 127.0.0.1 --port 1234
oxide serve --model mlx-community/Qwen4-35B-A3B-4bit \
  --draft incoai/Qwen4-35B-A3B-DFlash2 \
  --lora harness-hub/Qwen4-35B-A3B-opencode-adapted-xhigh-preview
oxide serve --model qwen --max-context 32k --reasoning medium --thinking on --api-key KEY
oxide serve --model qwen --background       # logs to ~/.oxide/logs/server-<port>.log
oxide --quiet serve --model qwen

oxide web --model qwen                      # shared web UI on loopback
oxide web --model qwen --port 1234 --ui-port 4321
oxide web --server http://127.0.0.1:1234 --no-open
oxide tui --model qwen                      # terminal frontend
oxide tui --server http://127.0.0.1:1234 --no-spawn
oxide gui --model qwen                      # macOS desktop window

oxide download <model-id>                   # delegates to hf CLI
oxide stop                                  # stop most recent verified server
oxide stop --all
oxide version

oxide info
oxide bench copy --bytes 512M
oxide bench gemv --rows 32768 --cols 16384
oxide bench matrix --out tests/bench/0.3.0.json
oxide model inspect /path/to/checkpoint
oxide model plan /path/to/checkpoint --ram 32G --ctx 32K
oxide model list --ram 32G
oxide model pack /path/to/checkpoint --out /path/to/model.slab
oxide model conform /path/to/checkpoint --prompts prompts.json --out logits.f32
oxide model conform-check --candidate logits.f32 --reference golden.f32 --vocab 151936 --out report.json
oxide model generate --slab /path/to/model.slab --config /path/to/checkpoint "prompt"
oxide logit info logits.f32
oxide logit compare candidate.f32 --reference golden.f32
oxide logit selftest
oxide run /path/to/checkpoint --prompt "Hello" --max-tokens 32 --spec 4 --draft ngram
oxide run /path/to/model.gguf --prompt "Hello" --max-tokens 32
oxide run --reference-demo
# use cargo run -p oxide -- <command> for terminal runs
# full flags and API routes: crates/oxide/README.md and ARCHITECTURE.md
```

## Documentation

- [AGENTS.md](AGENTS.md): goals, constraints and documentation rules.
- [ARCHITECTURE.md](ARCHITECTURE.md): architecture, flows, invariants, known gaps and full workspace map.
- [crates/oxide/README.md](crates/oxide/README.md): CLI command reference.
- [crates/oxide-engine/README.md](crates/oxide-engine/README.md): engine architecture and subsystem links.
- [crates/oxide-serve/README.md](crates/oxide-serve/README.md), [crates/oxide-client/README.md](crates/oxide-client/README.md), [crates/oxide-ui/README.md](crates/oxide-ui/README.md), [crates/oxide-chats/README.md](crates/oxide-chats/README.md): serving and frontend crates.
- [metal/README.md](metal/README.md): shader organization and kernel groups.
- [tests/README.md](tests/README.md): fixtures and absent fixture gaps.
- [xtask/README.md](xtask/README.md): automation and CI commands.
- [crates/oxide-engine/src/spec/README.md](crates/oxide-engine/src/spec/README.md), [crates/oxide-engine/src/qwen4_gpu/README.md](crates/oxide-engine/src/qwen4_gpu/README.md), [crates/oxide-engine/examples/README.md](crates/oxide-engine/examples/README.md): nested subsystem docs.

## License

MIT for the engine. Derived algorithms keep their upstream notices.
