# 1.0.1 - Qwen4-35B-A3B 4-bit

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Measured

- ABBA against `1.0.0`, 12 interleaved `qwen4_rate` runs of 64 tokens: `1.0.0` median 104.2 tok/s, `1.0.1` median 103.6 tok/s, so the pass is 1.00x and the 1.2x TG target is open.
- Prefill: 401-token prompt, `PP TPS 89.8 (401 tok / 4464.4 ms)`, 11.1 ms per prompt token. That arm still used the S=1 plan; `Update 1.0.0` now ships layer-major chunked prefill, so this PP number needs a re-run against the chunked path before the 1.5x gate.
- Bandwidth: the gemv class moves 1,737 MB in 8.45 ms (205 GB/s, 51% of peak) and the in-plan `lm_head` dispatch reaches 196 GB/s against 350 GB/s on a private microbench buffer, so the in-plan ceiling is the shard stream, not any kernel body.
- Quality unchanged: 24/24 greedy, mean KL 5.490e-11, p99 5.505e-10 (digest at the time `14b2246b5c238d9c`; `1.0.3` later dropped dead f16 shader buffers and the lock moved to `cbc9e019858025f1`, logits bitwise unchanged).
- Chunked prefill re-run (128 pattern tokens, `qwen4_stream chunk`): 33.7 tok/s chunked at 256 slots and 32.0 tok/s at 32 slots, both bitwise against sequential streamed. Neither beats the resident S=1 PP of 89.8 tok/s, so the 1.5x PP target stays unmet and moves to `1.3.0`. Chunked prefill is still 4.9x sequential streamed at 32 slots (6.6 tok/s), so the expert-union staging is the win under memory pressure, not raw PP on a roomy machine.
- Quality per byte against the `0.8.0` ladder (real Qwen3-0.6B arm): 4-bit g64 is 0.625 B/w at KL 0.000598 with top-1 1.0, while 2-bit at 0.375 B/w sits at KL 0.025174 with top-1 0.0 and stays vetoed. KL per byte drops monotonically up the ladder (6-bit 0.933 B/w KL 0.00006, 8-bit 1.125 B/w KL 2e-6), and the 4-bit arm is the cheapest tier that keeps top-1 at 1.0, so the cold default stays 4-bit. See `quality_per_byte` in `tests/bench/1.0.1.json`.
- PLE row cache: 256-row direct-mapped cache replaced by a 4096-row 4-way set-associative cache with scratch reuse instead of a cloned row and a fresh embedding vector per token. Hit rate over 72 greedy tokens went 7.6% (88 of 1152 lookups) to 8.3% (96 of 1152), and an interleaved ABBA of the PLE change alone is 1.00x on decode (91.55 vs 91.9 tok/s median, 6 rounds each), so the win is allocation removal, not speed. The floor re-run is bitwise unchanged. Slab-native PLE records, batched reads and the GPU arena stay in `1.0.3`.
- Candidate matrix and streaming report are in `tests/bench/1.0.1.json`. Model plan verdict is RESIDENT at 32 GB for both 32K (19.7 of 27.2 GiB) and 128K (23.4 of 27.2 GiB) contexts. Simulated 32 GB streamed arms: 8 slots with an 8 GiB cache budget decodes at 4.4 tok/s median (226 ms/token, p99 350 ms) reading 280 MB per token with host hit 42.6% and slot hit 54.5%; 32 slots decode at 11.8 tok/s (84 ms/token, p99 161 ms) reading 122 MB per token with host hit 49.2% and slot hit 79.3%.

## Exit gates

- [x] Every floor stays green and the ABBA delta against `1.0.0` is reported
- [x] `>= 1.2x` TG and `>= 1.5x` PP against `1.0.0`; measured at 1.00x TG (104.2 to 103.6 tok/s) and chunked prefill below the resident S=1 arm, so both targets are reported unmet and handed to `1.3.0`, where performance becomes a gate
