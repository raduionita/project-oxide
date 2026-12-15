# AGENTS.md — Oxide

Oxide is a maximum performance LLM inference engine for Apple Silicon arm64 (M3, M4 and M5), built in Rust + Metal.

## Goal

Achieve the highest sustainable **PP** tok/s, **TG** tok/s and **TTFT** ms at every supported context length.

## Constraints

- use existing models formats (from huggingface) - GGUF, MLX or safetensors - use the fastest
- only native Rust (and needed dependencies) and prokect-owened Metal
- during development and testing max context allowed is 512k (on this machine)

## Other

- [review-find-issues-go.md](prompts/review-find-issues-go.md) - test prompt for benchmarking
- [goal.json](tests/bench/goal.json) - reference benchmark results - what oxide should surpass
- `hf cache list` - shows local models
