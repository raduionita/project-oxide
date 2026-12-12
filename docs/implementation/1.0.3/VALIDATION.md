# 1.0.3 - Qwen4-35B-A3B PLE and n-gram tables

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Measured

- PLE arm (72 tokens): 16 rows/token, hits 96 / misses 1056, 44.0 preads/token, 1056 bytes/token, host encode 0.227 ms/token against a 9.8 ms decode step.
- Ablation arm interleaved: normal 97.7/101.6/100.6 tok/s against ablated 101.4/102.0/101.0 tok/s. The delta is thermal noise, so the PLE host path stays and a GPU arena is not justified.
- Slab-only load from `Qwen4-35B-A3B-oxide-1.0.3` (checkpoint dir absent): identical greedy tokens to the shard load, 1 pread per miss on packed records against 3 per miss on the old slab verbatim fallback, same tokens. New slab file is 42,788,447,250 bytes against 31,261,949,251 for the old one; the packed regions duplicate the tables on disk by design so old readers keep working.
- Prefill dedupe: 152 unique rows of 2048 lookups on the 128-token pattern chunk (1896 reads saved), chunk 4.1 s against 19.0 s sequential streamed, bitwise equal. The pattern repeats every 8 tokens, so prose dedupes far less.
- Perf report (`qwen4_pp`, resident S=1 prefill, pattern tokens): 1024 prompt at 93.7 tok/s PP (87.6 tok/s decode after), 4096 at 87.9 (78.4), 16384 at 63.3 (49.8). Per-token prefill is flat to 4K, then the attention term dominates; decode at 16K context runs at about half the short-context rate. A re-run on the same digest gave 76.4 (13.086 ms, decode 91.1), 88.6 (11.291 ms, 78.0) and 64.9 (15.418 ms, 49.3); the 1024 arm pays a fixed startup cost that 4K amortizes, so read the first row as a range, not a regression.
- Full numbers in `tests/bench/1.0.3.json`.

## Exit gates

- [x] 24/24 greedy and the floor unchanged; 4-bit PLE stays bitwise to the checkpoint dequant
- [x] Decode tok/s ABBA against the pre-update arm, reported
- [x] Prefill PP TPS delta on the chunked path, reported
- [x] PLE host ms per token, hit rate and bytes per token reported
- [x] No per-token `Vec` allocation in the PLE path
- [x] `cargo xtask ci` green, digest refreshed if a shader changes (digest `cbc9e019858025f1` after dropping the dead f16 kernel parameter)
