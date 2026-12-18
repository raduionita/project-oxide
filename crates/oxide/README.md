# oxide

`oxide` is the single command line and desktop binary for Oxide. It exposes device and model inspection, planning, packing, logit handling, benchmarking, direct runs, HTTP serving, the shared web interface, the terminal frontend, the Tauri desktop shell, model downloads and server lifecycle commands.

## Commands

- `oxide` with no subcommand defaults to `oxide serve`.
- `serve [path] [OPTIONS]` loads one checkpoint and serves the OpenAI, Anthropic, Ollama and Oxide HTTP APIs. `--model` conflicts with the positional path. `--host` defaults to `127.0.0.1` and `--port` to `1234`; hidden `--bind host:port` remains as a compatibility alias. `--max-context` accepts plain tokens or case-insensitive `k`/`m` suffixes and auto-fits an even context within 90% of RAM when omitted, accounting for capacity, memory caps, native context and draft/LoRA footprint. `--draft` and `--lora` accept local paths or cached Hugging Face repo ids, including adapter repos without `config.json`. `--reasoning none|low|medium|high|xhigh|max`, `--thinking on|off|auto` (default `on`) and `--api-key` (or `OXIDE_API_KEY`) configure server defaults and authentication. `--background` launches a detached server that logs to `~/.oxide/logs/server-<port>.log` and waits for `/ready`; foreground is the default. Other flags: `--capacity` (4), `--seed` (42), `--allow-reference-fallback`, `--force-path`, `--max-memory`, `--max-metal`, `--log-dir`, `--no-log`.
- `download <model-id>` runs `hf download <model-id>` and surfaces Hugging Face CLI output and errors.
- `stop [--all]` verifies runtime files against `/health` and stops the newest server, or all servers, with SIGTERM then SIGKILL fallback.
- `version` prints the workspace version, matching `oxide --version` and `oxide -V`.
- `web [--model] [--port] [--server] [--no-open] [--ui-port] [--api-key]` opens the shared web interface through the loopback UI host.
- `tui [--model] [--port] [--server] [--no-spawn] [--api-key]` runs the terminal chat frontend directly over `oxide-client` and `oxide-chats`.
- `gui [--model] [--port] [--server] [--api-key]` starts the in-process Tauri desktop shell around the shared UI host.
- `info`, `bench`, `model`, `logit` and `run` cover diagnostics, inspection, planning, packing, conformance and direct execution.

Global `--quiet` suppresses normal output, operational logs and child `hf` output while fatal errors remain on stderr. `oxide -h`, `oxide --help`, `oxide help`, `oxide help <command>` and `oxide <command> --help` expose root and subcommand help.

## Architecture

The binary composes the workspace crates through one Clap `Cli` with an optional subcommand and a flattened `ServeArgs` block, so bare `oxide` resolves to `Command::Serve`. `src/main.rs` owns argument parsing, command output, process spawn/stop and exit codes. `src/tui` is a library-style module tree (`app`, `state`, `render`, `worker`, `transcript`, `layout`, `palette`, `headless`) with the hidden `--headless` frame gate used by xtask. `src/gui` is the desktop host and Tauri shell, enabled by the default `desktop` feature; `--no-default-features` builds the compute-only binary.

Serving delegates checkpoint loading to `oxide-serve::loader` and the model supervisor to `oxide-serve::server`; the CLI resolves model, draft and LoRA queries through `oxide-io`, sizes the context with `LoadEstimate`, configures API auth, reasoning and thinking defaults, and runs foreground or detached background lifecycle. Frontend commands connect through `oxide-client`: an explicit `--server` attaches, a live discovered server is reused, otherwise the client spawns an owned `oxide serve` with a stdin lifeline. `oxide web` and `oxide gui` both host `oxide-ui`; frontends own chats under `~/.oxide/chats` and settings under `~/.oxide/settings.json`, while the server never stores transcripts.

Background serving spawns a detached process group through `nohup` when available, redirects output to `~/.oxide/logs/server-<port>.log`, waits for unauthenticated `/ready`, and passes an API key through `OXIDE_API_KEY` instead of command-line arguments. `stop` probes `/health`, compares the reported pid with the runtime file, terminates verified servers, removes stale files and reports each result. `download` validates empty and flag-like ids before invoking `hf`.

## Tests

Unit tests in `src/main.rs` cover default serve parsing, version/help forms, host/port and hidden bind compatibility, context parsing, reasoning/thinking arguments, background argument construction, auto context sizing, `hf` download success/failure/missing/quiet behavior and chunked HTTP decoding. TUI and GUI tests live alongside their modules and run as binary unit tests. Frontend, safety and lifecycle integration tests live in `crates/oxide-ui/tests`, `crates/oxide-chats/tests` and `crates/oxide-client/tests`.

## Dependencies

Direct crate dependencies: `oxide-metal`, `oxide-tensor`, `oxide-io`, `oxide-engine`, `oxide-models`, `oxide-kernels`, `oxide-ops`, `oxide-quant`, `oxide-serve`, `oxide-client`, `oxide-ui`, `oxide-chats`, plus `clap`, `crossterm`, `ratatui`, `serde_json`, `thiserror`, `tokio`, `unicode-width` and optional `tauri` for the `desktop` feature.

## Related Documentation

- [Workspace README](../../README.md)
- [oxide-serve](../oxide-serve/README.md)
- [oxide-client](../oxide-client/README.md)
- [oxide-ui](../oxide-ui/README.md)
- [oxide-chats](../oxide-chats/README.md)
- [oxide-io](../oxide-io/README.md)
