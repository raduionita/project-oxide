# oxide-cli

## Purpose

`oxide-cli` builds the `oxide` command line binary. It exposes device and model inspection, planning, packing, logit handling, benchmarking, direct runs, and HTTP serving over the rest of the workspace.

## Responsibilities

- Report device, memory, storage paths, and cache information with `oxide info`.
- Run copy, memory, fill, quantized GEMV, benchmark matrix, and pipeline cache probes with `oxide bench`.
- Inspect and plan models header-only, list local models, pack `OXSLAB01` slabs, dump reference logits, generate from slabs, and compare conformance dumps with `oxide model`.
- Inspect, compare, and self-test logit dumps and enforce floor files with `oxide logit`.
- Select a code path from model fingerprints and host facts, then run Qwen4, reference, or supported fallback paths with `oxide run`.
- Resolve local models from the Hugging Face cache or explicit paths, load them through `oxide-serve`, and start the stateless inference server with `oxide serve`.
- Connect to or spawn the inference server and launch the shared web UI with `oxide web`, the terminal chat client with `oxide tui`, or the desktop shell with `oxide gui`.
- Own frontend lifecycle: closing a frontend shuts down its UI host and any server it spawned, while attached clients leave unowned servers running.
- Write optional per-session JSONL run logs and final generation statistics.

## Architecture

The crate is a single binary source file, `src/main.rs`, organized around Clap subcommands. It composes `oxide-engine`, `oxide-io`, `oxide-models`, `oxide-metal`, `oxide-kernels`, `oxide-ops`, `oxide-quant`, and `oxide-serve`, plus `oxide-client`, `oxide-ui`, and `oxide-tui` for frontends. The binary owns argument parsing, user output formatting, process launch, and exit codes; model math, planning, storage, scheduling, HTTP, chat persistence, and UI rendering remain in their crates.

Code path selection builds a `RegistryKey` from a `ModelFingerprint` and local host facts (GPU family, Metal major, OS major), asks `Registry`, and prints a `SelectionReport`. Mismatches are refused unless the command explicitly allows reference fallback. `oxide run` has direct reference, direct Qwen4, and actor-backed generation paths; `oxide serve` delegates checkpoint loading to `oxide-serve::loader` and starts the model supervisor. Frontend commands use `oxide-client` for discovery and spawn ownership, `oxide-ui` for the shared loopback web host, or `oxide-tui` for the terminal interface; chat files stay under `~/.oxide/chats`.

## Directory Structure

```text
crates/oxide-cli/
  Cargo.toml
  src/
    main.rs    clap schema, command handlers, run and serve orchestration, tests
```

## Important Files

- `src/main.rs`: `Cli`, `Command`, subcommand enums, `CliError`, `run`, `run_model`, `serve_model`, frontend launch helpers, bench/model/logit handlers, code path reporting, stats output, and inline unit tests.

## Core Concepts

### Subcommands

- `info`: prints device, memory, storage, and path report.
- `bench copy | mem | fill | gemv | matrix | cache`: microbenchmarks and benchmark matrix generation.
- `model inspect | plan | list | pack | conform | generate | conform-check`: model and slab workflows.
- `logit info | compare | selftest`: logit dump inspection, comparison, and synthetic roundtrip checks.
- `run <path>`: code path selection plus generation.
- `serve [path] --model <query>`: resolves a local model, loads it with optional draft and LoRA configuration, and runs the stateless HTTP server on `127.0.0.1:1234` by default.
- `web [--model <query>] [--port <port>] [--server <url>] [--no-open]`: starts the loopback web UI host and opens its tokenized URL in the default browser.
- `tui [--model <query>] [--port <port>] [--server <url>] [--no-spawn]`: starts the terminal chat client; `--no-spawn` attaches to a live server only.
- `gui [--model <query>] [--port <port>] [--server <url>]`: launches the sibling `oxide-gui` desktop binary with the same connection options.

### Path selection

Selection uses model architecture, structural variant, graph digest, quantization plan, GPU family, Metal version, and OS version. The report distinguishes exact, fallback, and refused selections and lists mismatch fields. `oxide run --allow-reference-fallback` permits a generic fallback when the exact path is unavailable; `oxide serve` requires `--allow-reference-fallback` to serve the reference path at all. `--force-path` exists only for diagnostics and is explicitly refused in serve mode.

### Inference paths

The Qwen4 path loads source checkpoints and can use host or GPU plans exposed by `oxide-engine::qwen4`. The CLI reports slab-based Qwen4 loading as unsupported even though lower-level engine constructors have slab and slot variants. The reference path uses the CPU graph/session demo for `--reference-demo` or the serving actor for checkpoints. Speculative runs on the Qwen4 path configure `SpecDecoder` with exact verification and either `NgramProposer` or `Dflash2Proposer`; DFlash2 loads the draft checkpoint and target attention taps.

### Run logging and stats

Commands that generate instantiate an optional `RunLog` with request/session IDs, token hashes, phase timings, and transport metadata. `--no-log` disables it; `--session` and `--log-dir` control naming and destination. Final output includes generation statistics when available.

## Execution Flow

### Inspect and plan

1. Read `config.json` and map safetensors headers through `oxide-io`.
2. Build a header-only estimate from memory limits and residency strategy.
3. Print the breakdown, fit class, and predicted metrics without copying full tensors. `model pack` optionally plans or writes a slab.

### Direct run

1. `run` validates the model path, opens `OxidePaths`, and selects a code path from fingerprint and host facts.
2. For the Qwen4 path, load config and tokenizer, load `Qwen4Model`, optionally load taps and draft model for speculative decoding, run generation, decode deltas, apply stop sequences, and finalize stats.
3. For the reference demo, `GraphSession` drives the CPU reference model with streaming callbacks, stopping, timing, and optional logging.
4. For other reference checkpoint runs, the command builds an engine actor with capacity one and drives token output through `EngineHandle::generate`.

### Serve

1. `serve` opens `OxidePaths`, resolves `--model` or the positional path (or picks the first discovered checkpoint when omitted), and checks memory limits before loading.
2. It passes the resolved checkpoint and options to `oxide_serve::load_model`, which selects the code path, loads tokenizer, template, weights, optional DFlash2 draft, and optional LoRA adapter.
3. It constructs `Server::from_loaded` and calls `oxide_serve::serve_server_blocking` to bind, advertise `~/.oxide/run/server-<port>.json`, and serve all wire dialects with graceful shutdown. `--max-memory` and `--max-metal` set hard caps; `--force-path` is rejected in serve mode.

### Frontends

1. Frontend commands connect through `oxide-client`: an explicit `--server` attaches, a reachable local server is reused, otherwise the client spawns `oxide serve` on port 1234 (or `--port`) with a stdin lifeline.
2. When `--model` names a different model than the active one, the command asks the server to load it before opening the UI.
3. `web` starts the `oxide-ui` loopback host, prints the one-time bootstrap URL, and opens the default browser unless `--no-open` is set. Chat files are written by the UI host under `~/.oxide/chats`.
4. `tui` runs directly on `oxide-client` and `oxide-chats` without the web host; its default model selection, cancellation, and ownership rules match the other frontends.
5. Closing the process stops the UI host, cancels in-flight UI work, and stops only a server spawned by this client.

### Bench and logit

- `bench copy` measures raw copy bandwidth; `bench mem` probes streamed memory; `bench fill` touches buffers; `bench gemv` tests quantized GEMV kernels; `bench matrix` writes benchmark JSON; `bench cache` measures pipeline archive behavior.
- `model conform` writes row-major float32 logits for prompt token arrays; `model conform-check` compares candidate and reference dumps against top-1 and mean KL thresholds and writes a JSON report.
- `logit compare` compares dumps and enforces a floor file; `logit selftest` roundtrips a synthetic dump.

## Public Interfaces

`oxide` binary commands and flags are the user interface. Key flag groups from the Clap definitions:

- `bench copy`: `--bytes` (default `512M`), `--iterations` (default 10).
- `bench mem`: `--bytes` (default `20G`).
- `bench fill`: `--bytes` (default `64M`).
- `bench gemv`: `--rows`, `--cols`, `--group`, `--iterations`, `--passes`.
- `bench matrix`: `--out` (default `tests/bench/0.3.0.json`).
- `bench cache`: `--kernel` (default `gemv_q4`).
- `model inspect <path>`, `model plan <path>` with `--ram`, `--ctx`, `--bits`, `--batch`, `--max-memory`, `--max-metal`, `--slots`, `--draft`.
- `model list --ram`, `model pack <path>` with `--out`, `--dry-run`, `--bits`, `--cold-bits`, `--manifest`.
- `model conform <path> --prompts --out`; `model generate --slab --config <prompt>` with `--max-tokens`, `--eos`, logging flags.
- `model conform-check --candidate --reference --vocab` with `--min-top1` (0.95), `--max-kl` (0.01), `--out`.
- `logit info <path>`, `logit compare <candidate> --reference --floor` with `--near-tie`, `logit selftest`.
- `run <path>` with `--prompt` (default `Hello`), `--max-tokens` (32), `--reference-demo`, `--seed` (42), repeatable `--stop`, `--allow-reference-fallback`, `--spec`, `--draft ngram|dflash2` (default `ngram`), `--draft-dir`, `--session`, `--log-dir`, `--no-log`.
- `serve [path]` with `--model`, `--bind` (`127.0.0.1:1234`), `--port`, `--draft`, `--lora`, `--capacity` (4), `--max-context` (8192), `--seed` (42), `--allow-reference-fallback`, `--force-path`, `--max-memory`, `--max-metal`, `--log-dir`, `--no-log`. `--model` conflicts with the positional path.
- `web` with `--model`, `--port`, `--server`, `--no-open`, `--ui-port`.
- `tui` and `gui` with `--model`, `--port`, `--server`.

Errors are typed by `CliError` variants including model, filesystem, Metal, engine, models, Qwen4, session, graph session, tokenizer, floor, unsupported, size, context, bits, quant, no GPU, serve, and frontend errors. The binary returns a nonzero exit code on error.

## Internal Dependencies

Direct crate dependencies listed in the manifest: `oxide-metal`, `oxide-tensor`, `oxide-io`, `oxide-engine`, `oxide-models`, `oxide-kernels`, `oxide-ops`, `oxide-quant`, `oxide-serve`, `oxide-client`, `oxide-ui`, `oxide-tui`, plus `clap`, `serde_json`, `thiserror`, and `tokio`.

## Consumers

- Users run the binary directly.
- `xtask` invokes it for benchmark copy and matrix generation.
- `tests` and scripts use its `model conform` and `model conform-check` commands to compare against external reference dumps.
- `oxide-gui` is launched by `oxide gui` and resolves its sibling `oxide` binary when spawning a server.

## Invariants and Constraints

- `force_path` is diagnostics-only and must never be accepted in serve mode.
- Serving the generic reference path requires explicit fallback permission.
- Model inspection and planning must stay header-only; they must not copy full weight shards.
- Slab-based Qwen4 loading is not supported by the CLI even if lower-level APIs expose it.
- Serve loading, package validation, draft validation, and LoRA validation live in `oxide-serve::loader`; the CLI only parses options and reports results.
- Frontend commands never create or edit chat files directly through the CLI; the web UI host and TUI own persistence.
- Qwen4 speculative proposals are always verified by the target; depth zero must remain plain decoding.
- Run logs are opt-in and can be disabled per invocation.
- The crate uses workspace `unsafe_code` denial and handles Metal access through other crates.
- Bench and GPU commands report missing Metal device or embedded metallib as typed errors rather than silently falling back.

## Extension Points

- Add a Clap subcommand or flags and route through existing library APIs.
- Add new benchmark cases to `bench matrix` output while preserving the kernel digest and candidate schema expected by `xtask bench check`.
- Extend model/workflow reporting using existing `oxide_io` inspection and estimation types; keep planning header-only.
- Add generation runs by composing engine actors or direct model types instead of duplicating decode logic.

## Testing

- Inline unit tests in `main.rs` cover argument parsing, sizing and memory parsing helpers, logit handling, and report/formatting helpers.
- Broader behavior is exercised by engine, serve, and IO tests plus CLI commands run from `xtask`.
- Commands requiring a real checkpoint or GPU are not unit tests; they fail through typed errors when preconditions are missing.

## Implementation Notes

The Qwen4 run path supports source checkpoints only. Speculative runs require `--spec` depth greater than zero, load Qwen4 attention taps when needed, and reject unsupported combinations early. DFlash2 uses `--draft-dir` or a default draft directory beside the target. Non-speculative Qwen4 and reference checkpoint runs use the serving actor with capacity one and the normal turn quantum, so streaming and stopping behavior matches served requests.

Known gaps referenced by command defaults include `tests/bench/0.3.0.json` and floor files under `tests/floors/`; both are absent in this checkout. Some commands and test fixtures depend on local model files not present here.

## Related Documentation

- [Root README](../../README.md)
- [oxide-engine](../oxide-engine/README.md)
- [oxide-serve](../oxide-serve/README.md)
- [oxide-io](../oxide-io/README.md)
- [oxide-models](../oxide-models/README.md)
- [oxide-ops](../oxide-ops/README.md)
- [metal/README.md](../../metal/README.md)
- [tests/README.md](../../tests/README.md)
- [scripts/README.md](../../scripts/README.md)
