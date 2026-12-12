# 1.0.3 - Qwen4-35B-A3B PLE and n-gram tables

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Step 0 - Baseline and correctness

- [x] Instrument the PLE path: rows per token, per-table hit rate, preads and bytes, host microseconds, upload bytes and GPU microseconds, printed from a `qwen4_rate` PLE arm
- [x] Ablate the layer 2 PLE add in a timing-only arm to get the current decode and prefill ceiling
- [x] Fix the slab tier label: a verbatim 4-bit PLE record must declare 4-bit, not the cold tier, and a pack test asserts the copied bytes match the declared tier
- [x] Load PLE rows from the slab records instead of the source checkpoint, so a slab plus config and tokenizer runs with the checkpoint directory absent
- [x] Fix `oxide model pack` post-write verification through `SlabIndex::open` plus a real budget, so a full slab verifies without a second 29 GiB allocation

## Step 1 - Row layout and host cache

- [x] Row-packed PLE records: weight words, scales and biases interleaved per row, one pread per row (72-byte exact stride; 64-byte padding per row would double the 11 GiB region for no measured gain)
- [x] Set-associative LRU row cache sized from `PleCachePlan` (16 rows per token floor, 4096 rows cap), bytes charged to the ledger and printed by `model plan`
- [x] One gather-first read pass per token for all 16 misses instead of 48 `read_exact_at` calls (a literal `preadv` cannot scatter across rows, so each miss reads its one packed row)
- [x] Cache hits copy into reusable scratch, no `Vec` clone per row

## Step 2 - GPU path

- [x] Upload only missing rows and gather/dequantize on the GPU, or keep a bounded GPU row arena, choosing by measurement (measured: ablation delta inside thermal noise, host gather kept; the tables cannot arena at 32 GB)
- [x] Drop the unused `emb_h` upload and buffer, or use it for an f16 key/value gemv (dropped, along with the never-written `gated_half` kernel parameter and `ple_gated_h`)
- [x] Remove per-token heap allocation in `prepare_view` (hidden bytes, embedding, byte buffers)
- [x] Keep key/value as one `gemv_batch`; fuse gate and conv only if the arm wins (already one batch; ablation showed no PLE cost worth fusing for)

## Step 3 - Prefill

- [x] Compute the chunk's n-gram ids first, dedupe per table, bulk-read unique rows once, then dequantize and upload once
- [x] Unit test: chunk ids and rows are bitwise identical to the token-by-token loop
- [x] Report unique rows per 128-token chunk and preads saved
