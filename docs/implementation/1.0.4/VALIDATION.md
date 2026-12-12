# 1.0.4 - 128K context and KV tiering

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Measured

- `model plan --ctx 128K`: `kv @ 128K 5.0 GiB`, `scratch 25.9 MiB`, `budget 54.4 GiB`, `TTFT@128K 101.9-203.9s`; at `--ram 32G`, `23.4 GiB used of 27.2 GiB (86%)`.
- `oxide run` at the 128K policy allocates the cache and decodes at 108.9 tok/s, so it is a live tier.
- `qwen4_replan` on 4,096 prompt tokens at 32K: prefill 47.06 s, ledger `weight 18.07 GiB, kv 1.25 GiB, scratch 0.24 GiB`, position 4096.
- The same run re-planned to 128K in 0.76 s: 160.00 MiB spilled, 160.00 MiB restored, 20 writes, 20 reads, 0 evictions, expert bytes evicted 0 (resident checkpoint, empty host cache), and `kv` went from 1.25 GiB to 5.00 GiB.
- Continuation after the re-plan matched a snapshot taken before it: 16 greedy tokens, `max_abs_logit_delta 0.000000`, 0 argmax mismatches. A 256-token smoke run moved 10.00 MiB in 0.33 s with the same exact replay.
- `ExpertCache::clear` unit test: two 4-byte records free 8 bytes and a later insert lands at 4 bytes used.
- `cargo xtask ci` green, digest `cbc9e019858025f1` unchanged (no shader was touched by this update).

## Exit gates

- [x] The 128K default fits the memory plan or refuses with the exact reason
- [x] KV tiering is streaming, not fit-or-refuse: a live re-plan moves the live prefix through `SpillStore` and restores it into the larger cache before decoding continues
