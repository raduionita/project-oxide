# Update 1.0.2 - MTP and speculative wiring

**Status:** done. The MTP head loads and is exact; it is not yet a speed win.

## Specs

**Goal.** Wire the checkpoint's MTP head into the speculative path with exact verification, a typed config that is off by default, and a GPU GDN snapshot so a draft can start from the target state.

**Scope.** `MtpHead::load` with per-tensor widths and groups; depth 1-3; snapshot and restore; acceptance accounting; `--spec 0` identity; floor file.

## Decisions

None recorded separately.

## Tasks

All shipped: per-tensor head load, typed spec config, `--spec 0` identity, exact verification, GPU GDN snapshot, depth wiring, floor file.

## Validation

M3 Max 64 GB:

- Snapshot self-check: 66,325,960-byte state blob; restore plus replay bitwise equal.
- Depth 0 vs depth 3 over 64 tokens on the pattern: sequences identical, 54.0/59.6 vs 61.8/60.2 tok/s, 39 cycles, 42 drafted, 26 accepted (61.9%), 1.41 tokens per cycle. The pattern flatters n-gram.
- `--spec 0` and `--spec 3` byte-identical on prose; no 4-gram to find, so the proposer drafted nothing.
- MTP head: 76 tensors, 507,549,824 bytes, 4.74 effective bits, tap at layer 39. Depth 1 agreement 45.5% prose and 53.0% pattern; depth 2 16.7%/37.0%; depth 3 14.6%/28.8%. A head step is 6.3-7.0 ms against a 10-11 ms target step.
- The head needs the Gemma `(1 + weight)` norm scale; raw weights agree 0%.
- Head top-1 equals the target next token at rank 0 of 248,320 on both prompts.

Gates: `--spec 0` identity, every accepted token verified, acceptance and speed reported. All passed.
