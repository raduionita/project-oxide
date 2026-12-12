# 0.8.3 - Pre-1.0 base

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Exit gates

- [x] Qwen4 config yields graph `b0cd2df66c5701a0` and flags hc 4, lowrank 256, partial rotary 0.25, sigmoid gate, MTP 1, indexer `2048/4/4/1/128`, GDN `16/32/128/128/4`, MRoPE `[11,11,10]`, PLE ngram 3
- [x] The Qwen3-0.6B key is unchanged at `9c8f00d19c95b003` and graph `b789080796db87fe`, so 0.8.0 artifacts still resolve
- [x] `model plan tests/fixtures/qwen4-35b-a3b --max-memory 24G --max-metal 20G` reports 19.9 GiB used, 4.1 GiB headroom and the vision exclusion; `--max-memory 1G` on Qwen3 refuses with `resident state 3.8 GiB exceeds max_process 1.0 GiB`
- [x] A 316,879,833-byte slab packs to `/tmp/oxide-slab-test`, verifies 704 tensors, and bundles 3 metadata files
- [x] The real multimodal snapshot packs to `~/.oxide/models/qvonyx/Qwen4-35B-A3B-oxide`: 31,261,949,251 bytes, 2,271 tensors, 31,261,491,568 payload bytes, 333 vision tensors skipped, 5 metadata files
- [x] `oxide serve` on that slab answered two requests with TTFT 3977.5 ms then 3918.0 ms, proving the checkpoint is not reloaded per request; both wrote lines to `session-slab-test.jsonl`
- [x] `oxide model generate --slab` reports stop id 151645 from the config instead of a hardcoded token, emits ids `12095 13 576`, and reports the engine's PP/TG/TTFT stats
- [x] `oxide serve /tmp/oxide-slab-test` prints `template chatml (tokenizer_config.json)` and the Qwen4 fixture selects ChatML from its `chat_template.jinja`
- [x] A default `model pack` resolves under `qvonyx/` and `collect_dirs` reports `qvonyx/Qwen4-35B-A3B-oxide` for a namespaced store
- [x] `cargo clippy --workspace --all-targets -- -D warnings` and `cargo xtask ci` are green
