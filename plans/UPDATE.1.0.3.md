# Update 1.0.3 - PLE and n-gram tables

**Status:** done. PLE became slab-native and batched; the GPU arena was measured and rejected.

## Specs

**Goal.** The 16 n-gram tables in layer 2 are about 11 GiB of the checkpoint and streamed through a 256-row direct-mapped host cache with three preads per row. Make the path native, batched and measured.

**Scope.** Instrumentation, row-packed records, set-associative cache, one gather-first read pass, allocation removal, chunk dedupe.

## Decisions

**No GPU PLE arena.** The ablation delta sat inside thermal noise, and the tables cannot arena at 32 GB. Host gather stays.

## Tasks

All shipped: PLE instrumentation, ablation arm, tier label fix, slab-native rows, 4096-row 4-way LRU cache charged to the ledger, one gather pass per token, scratch reuse, dedupe per chunk, dead buffers removed.

## Validation

M3 Max 64 GB:

- PLE arm, 72 tokens: 16 rows per token, 96 hits and 1,056 misses, 44 preads per token, 1,056 bytes per token, host 0.227 ms per token against a 9.8 ms decode step.
- Ablation interleaved: 97.7/101.6/100.6 tok/s normal against 101.4/102.0/101.0 ablated, inside thermal noise.
- Slab-only load with the checkpoint directory absent gives identical greedy tokens; 1 pread per miss on packed records against 3 on the old fallback.
- Prefill dedupe: 152 unique rows of 2,048 lookups on a 128-token chunk, 4.1 s against 19.0 s sequential streamed, bitwise equal. The pattern repeats every 8 tokens; prose dedupes less.
- Prefill on pattern tokens: 1,024 at 93.7 tok/s (decode 87.6), 4,096 at 87.9 (78.4), 16,384 at 63.3 (49.8).
- Digest `cbc9e019858025f1`; `cargo xtask ci` green.

Gates: floor and 24/24 greedy unchanged, decode and prefill deltas reported, no per-token `Vec`. All passed.
