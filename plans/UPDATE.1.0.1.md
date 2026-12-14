# Update 1.0.1 - Qwen4 4-bit optimization pass

**Status:** done. The pass came out flat, and that is the record.

## Specs

**Goal.** Rank 4-bit kernel candidates by measurement, remove dead work, and report an ABBA delta against 1.0.0. Speed targets were 1.2x TG and 1.5x PP; both were reported unmet and handed to 1.3.0 at the time. The current gate lives in 1.0.6.

**Scope.** Per-slot 4-bit kernels, PLE row cache, quality per byte, prefill and decode candidate matrix, expert streaming report.

## Decisions

None recorded separately.

## Tasks

All shipped: hyper-down two rows per threadgroup, router folded into gateup, dead kernels and f16 mirrors removed, GEMM microbench warm-up, quality-per-byte report, PLE n-gram cache, candidate matrix, streaming report.

## Validation

M3 Max 40c / 64 GB:

- ABBA, 12 interleaved `qwen4_rate` runs of 64 tokens: 1.0.0 median 104.2 tok/s, 1.0.1 median 103.6, **1.00x**. TG and PP targets unmet.
- Prefill: 401-token prompt at 89.8 tok/s, 11.1 ms per prompt token, on the S=1 plan. Chunked prefill re-run read 33.7 tok/s at 256 slots and 32.0 at 32 slots, both bitwise against sequential streamed, neither beating resident prefill.
- Bandwidth: GEMV class 1,737 MB in 8.45 ms = 205 GB/s (51%); in-plan `lm_head` 196 GB/s against 350 GB/s on a private buffer.
- Quality unchanged: 24/24 greedy, mean KL 5.490e-11, p99 5.505e-10.
- Quality per byte: 4-bit g64 0.625 B/w, KL 5.98e-4, top-1 1.0; 2-bit 0.375 B/w, KL 0.025174, top-1 0.0, vetoed; 6-bit 0.933 B/w; 8-bit 1.125 B/w. Cold default stays 4-bit.
- PLE cache 256 to 4096 rows, 4-way, hit 7.6% to 8.3%, decode 1.00x; the win is allocation removal.
- Plans RESIDENT at 32 GB for 32K (19.7 of 27.2 GiB) and 128K (23.4 of 27.2 GiB); simulated 32 GB streaming 4.4 tok/s at 8 slots, 11.8 at 32 slots.

Gates: floor green, delta reported. Both speed targets recorded as misses.
