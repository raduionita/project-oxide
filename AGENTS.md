# AGENTS.md - Oxide

Oxide is a best performance LLM inference engine for Apple Silicon arm64 (M3, M4 and M5), built in Rust + Metal.

## Goal
Oxide surpass Splash: higher prefill/PP tok/s, higher decode/TG tok/s, lower time-to-token/TTFT ms, similar output quality

## Constraints
- Rust (and needed dependencies) and project-owened Metal
- during development and testing max context allowed is 512k (on this machine)

## Documentation
- start with [README.md](README.md) then read the nearest README.md to the code
- source code is the source of truth
- keep the README.md files updated, matching code
- [ARCHITECTURE.md](ARCHITECTURE.md) - architecture, flows, invariants, known gaps and full workspace map
- [Splash](/Users/Radu/Workspace/External/splash): splash inference engine

## Benchmarking
- [review-find-issues-go.md](prompts/review-find-issues-go.md) - test prompt for benchmarking
- when benchmarking (against other engies) use the same settings, models, quants, parameters, prompt
- write benchmark results to [tests/bench/](tests/bench/) folder

## Reporting
- periodically briefly report the status of what's being worked on

