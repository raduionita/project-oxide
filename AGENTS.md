# AGENTS.md - Oxide

Oxide is a maximum performance LLM inference engine for Apple Silicon arm64 (M3, M4 and M5), built in Rust + Metal.

## Goal

Achieve the highest sustainable **PP** tok/s, **TG** tok/s and **TTFT** ms at every supported context length.

## Constraints

- use existing models formats (from huggingface) - GGUF, MLX or safetensors - use the fastest
- only native Rust (and needed dependencies) and project-owened Metal
- during development and testing max context allowed is 512k (on this machine)

## Documentation

- start with [README.md](README.md) then read the nearest README.md to the code
- source code is the source of truth
- keep the README.md files updated, matching code

## Other

- [review-find-issues-go.md](prompts/review-find-issues-go.md) - test prompt for benchmarking
- `hf cache list` - shows local models
- [scripts/conformance-mlx.py](scripts/README.md) - external MLX logit dump for conformance checks
- [tests/README.md](tests/README.md) - golden fixtures and absent fixture gaps
- [xtask/README.md](xtask/README.md) - repository automation and CI commands
