# 1.0.2 - MTP/speculative wiring

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Measured

- Snapshot self-check: 66,325,960-byte state blob, restore plus replay bitwise equal (`qwen4_spec` example).
- Depth 0 vs depth 3 over 64 tokens on the repeating pattern prompt: sequences identical, 54.0/59.6 tok/s at depth 0 against 61.8/60.2 tok/s at depth 3 across two runs; 39 cycles, 42 drafted, 26 accepted (61.9%), 1.41 tokens per cycle. The pattern makes the n-gram proposer look better than it is.
- CLI prose check (`Name three metals.`, 16 tokens): `--spec 0` and `--spec 3` outputs byte-identical; the proposer drafted 0 tokens on short prose with no repeated 4-gram.
- MTP head: 76 tensors, 507,549,824 bytes, 856,754,176 values, 4.74 effective bits, one layer, tap at layer 39. Depth 1 agreement with the target's greedy next token: prose 20/44 (45.5%), pattern 44/83 (53.0%). Depth 2 chain 7/42 (16.7%) and 30/81 (37.0%); depth 3 chain 6/41 (14.6%) and 23/80 (28.8%). A head step is 6.3-7.0 ms, so a depth-3 draft is about 20 ms against a 10-11 ms target decode step; the cycle only pays at accept rates near the depth-1 numbers.
- Norm convention: the head needs the Gemma `(1 + weight)` scale. With raw weights the draft agrees 0% of the time. That is a property of this checkpoint, not the target, whose MLX norms are pre-adjusted.
- Alignment check: at the last prompt position the head's top-1 equals the target's next token at rank 0 of 248,320 on both prompts, so the tap and the head geometry line up.
- The head repo has no `tokenizer.json` and its own base fails to load (`language_model.lm_head` side channel shorter than packed rows), so only `mtp.*` is read from it while the base stays the 4-bit checkpoint.
- Numbers in `tests/bench/1.0.2.json`; floor in `tests/floors/qwen4-spec.json` (all quality bounds zero by construction, gate is the 1e-3 TV bound).

## Exit gates

- [x] `--spec 0` matches `1.0.1` bitwise
- [x] Every accepted token is verified; no unverified token reaches the stream
- [x] Accept rate and speed are reported, not gated
