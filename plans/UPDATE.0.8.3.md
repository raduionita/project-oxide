# Update 0.8.3 - Pre-1.0 base fixes

**Status:** done. Closed the gaps the 1.0.0 audit found before model work started.

## Specs

**Goal.** Fingerprint the Qwen4 switches, accept multimodal checkpoints without packing the vision tower, read a slab without loading it twice, stop reloading weights per request, take the prompt format from the checkpoint, and expose the typed memory cap.

**Scope.** Qwen4 graph switches; vision exclusion; single-load slab; request reuse; template detection; typed `max_process`/`max_metal`; namespaced store.

## Decisions

None recorded separately.

## Tasks

All shipped: fingerprint switches, vision skip, single load, template detection, memory cap, namespaced pack path, tests.

## Validation

- Qwen4 graph `b0cd2df66c5701a0`: hc 4, lowrank 256, partial rotary 0.25, sigmoid gate, MTP 1, indexer `2048/4/4/1/128`, GDN `16/32/128/128/4`, MRoPE `[11,11,10]`, PLE ngram 3.
- Qwen3-0.6B key unchanged at `9c8f00d19c95b003`, graph `b789080796db87fe`, so 0.8.0 artifacts still resolve.
- `model plan tests/fixtures/qwen4-35b-a3b --max-memory 24G --max-metal 20G` reports 19.9 GiB used, 4.1 GiB headroom and the vision exclusion; a 1 GiB cap refuses with the typed reason.
- Real multimodal snapshot packs to 31,261,949,251 bytes, 2,271 tensors, 333 vision tensors skipped.
- `oxide serve` answered two requests with TTFT 3,977.5 ms then 3,918.0 ms, so weights are not reloaded per request.
- Qwen4 fixture selects ChatML from `chat_template.jinja`.
- Clippy and `cargo xtask ci` green.

Gates: all passed.
