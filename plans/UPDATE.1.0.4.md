# Update 1.0.4 - 128K context and KV tiering

**Status:** done. 128K is a sized policy, not a refusal, and the KV ledger matches what the engine allocates.

## Specs

**Goal.** Size the runtime for 128K by policy, charge the KV cache the engine actually allocates, and make the 32K to 128K move a live re-plan instead of fit-or-refuse.

**Scope.** Typed context policy (`DEFAULT_CONTEXT` and `MAX_CONTEXT` 131,072, checkpoint caps it down); per-element KV accounting; `model plan --ctx 128K`; KV spill and restore; live re-plan.

## Decisions

None recorded separately.

## Tasks

All shipped: context policy, private 32K constant removed, fp32 per KV element, plan reporting, `spill_kv`/`restore_kv`, live re-plan that clears the host expert cache first.

## Validation

M3 Max 64 GB:

- `model plan --ctx 128K`: KV 5.0 GiB, scratch 25.9 MiB, budget 54.4 GiB, TTFT 101.9-203.9 s; at `--ram 32G`, 23.4 of 27.2 GiB (86%).
- `oxide run` at the 128K policy allocates the cache and decodes at 108.9 tok/s.
- `qwen4_replan` on 4,096 prompt tokens at 32K: ledger weight 18.07 GiB, KV 1.25 GiB, scratch 0.24 GiB.
- Re-plan to 128K in 0.76 s: 160.00 MiB spilled and restored, 20 writes, 20 reads, 0 evictions, expert bytes evicted 0, KV 1.25 to 5.00 GiB.
- Continuation after the re-plan matches the pre-re-plan snapshot: 16 greedy tokens, `max_abs_logit_delta 0.000000`, 0 argmax mismatches. A 256-token smoke run moved 10.00 MiB in 0.33 s.
- Digest `cbc9e019858025f1` unchanged; `cargo xtask ci` green.

Gates: 128K fits the plan or refuses with the reason; tiering is streaming, not fit-or-refuse. Passed.
