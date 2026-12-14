# 1.0.6 - Validation and benchmark record

**Status:** gates open

**Reviewed repository commit:** `df05dde6b2ddbe0237739b143a843e67155b9358`

[Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md)

Section 1 is the historical measurement log. Every row there was recorded under the protocol that
was active at the time, which for most of it was a 4,096-token PP workload, a 75,000-token TG
continuation, and a Splash arm on a different repository and KV precision. Those rows are preserved
as facts and are not evidence for the current gates.

Section 2 is the current acceptance protocol: exactly 131,072 uncached prompt tokens above
1,500 tok/s PP, sustained single-sequence TG above 250 tok/s after that prompt, and a paired
comparison against Splash on the same artifact and revision (D-029, D-030, D-031).

No current gate has been measured yet under this protocol. The best recorded rows are warm 4,096
PP at about 1151 tok/s, warm 8,192 PP at 1099 tok/s, 128K sparse PP at 392.1 tok/s and 128K block
verify TG at 19.5 tok/s. All four are misses against the current thresholds.

## 1. Historical measurements (not current acceptance)

### 1.1 Q4 single-token and DFlash2 baseline - 1.0.5

From `tests/bench/1.0.5.json`, pinned Qwen4-35B-A3B Q4 group-64 on Apple M3 Max 40-core GPU /
64 GB:

| Metric | Recorded values |
|---|---:|
| Plain greedy TG | 92.3, 99.6, 100.8 tok/s |
| DFlash2 TG | 38.5, 39.4, 39.5 tok/s |
| DFlash2 accepted tokens/cycle | 1.71 each run |
| DFlash2 draft time/cycle | 11.5, 10.0, 10.0 ms |
| DFlash2 verify time/cycle | 17.0, 17.3, 17.3 ms |
| Draft + selector detail | approximately 4.5 ms block and 4.5 ms selector on the recorded keeper |
| Sequence equivalence | true for the recorded prompts |

DFlash2 at 38.5-39.5 tok/s was slower than plain greedy in that benchmark. It is not a demonstrated
speedup yet.

### 1.2 Batched prefill - existing 1.0.6 notes

| Workload / path | Recorded PP | Notes |
|---|---:|---|
| 1.0.5 baseline, 512 tokens | 83.8 tok/s | 6.106 s |
| Batched 512-row chunk | 473.2-496.8 tok/s | cold/back-to-back runs |
| Batched 1,024-row chunk | 518.9 and 597.5 tok/s | keeper chunk size at the time |
| Batched 2,048-row chunk | 552.0 tok/s | approximately 2% gain for roughly 2x scratch; 1,024 rows retained |
| 4,096 context | 675.6 tok/s | repeated-pattern prompt |
| 8,192 context | 591.7 tok/s | repeated-pattern prompt |
| 16,384 context | 425.5 tok/s | repeated-pattern prompt |
| 32,768 context | 216.8 tok/s | repeated-pattern prompt |

The 1,024-row plan has approximately 400 MB chunk scratch in the plan analysis; its accounting in
`model plan` remains open. A three-stage prefetch variant measured slower than the two-stage kernel.
The 64x128 Q4 GEMM tile and grouped MoE variants are incumbents, not unmeasured assumptions.

### 1.3 Block verification - existing synthetic results

`qwen4_verify` builds an n-gram table from a short repeated token pattern. The old records:

| Verify depth | Rows | Recorded rate |
|---:|---:|---:|
| 30 | 32 | 210.1 tok/s |
| 60 | 61 | 222.3 tok/s |
| 126 | 129 | 285.0 tok/s |

The depth-126 result had acceptance 1.00 on the repeating prompt. It is a best-case probe, not proof
of 250 tok/s on realistic code or repository prompts. It calls lower-level model methods directly;
`SpecDecoder::run_block` enforces a 64-row limit. The example also returns complete per-row logits to
host memory.

### 1.4 Numerical floor

`tests/floors/qwen4-35b-a3b.json` records mean KL `7.953e-11`, p99 KL `5.64e-10`, NLL delta
`-9.809e-7`, zero top-1 flips and 24 records. Gate thresholds:

- min top-1 agreement: 1.0
- max mean KL: `1e-8`
- max p99 KL: `1e-7`
- max far flips: 0

The file is driven through one-token `model.forward()` and therefore does not arbitrate batched
prefill or QSA semantics. It is not sufficient coverage for the batch path.

### 1.5 Measurements from the 2026-12-13 implementation pass

Recorded against `kernels.lock` digest `4247b5b4dad4bc61` (20 shaders, 490869-byte
metallib), release examples, Apple M3 Max with a 40-core GPU (docs still say 16-core; the
hardware reports 40 cores and that is what the numbers come from), 64 GB.

`qwen4_pp` gained `prompt=<file>` during this pass: it encodes a text file with the
checkpoint tokenizer and cycles the ids to the requested row count, so PP can finally be
measured on code instead of the repeated eight-token pattern. The corpus is built from the
repository itself and pinned by hash:

```
cat crates/oxide-engine/src/qwen4_gpu/batch.rs crates/oxide-engine/src/qwen4.rs \
    crates/oxide-engine/src/qwen4_gpu.rs metal/gemm/gemm_q4.metal > coding.txt
```

337,819 bytes, sha256 `2942cd431ec6d53dd5e5379f86fc68f9dadebb44a8ecc1af6b02edb76258ba18`,
4096 tokens after encode and cycle.

`./target/release/examples/qwen4_pp <ckpt> 4096 8 prompt=coding.txt`, three independent
processes, no other GPU work running:

| run | prefill | PP | decode | last token |
|-----|---------|----|--------|------------|
| 1 | 15.564 s | 263.2 tok/s | 63.4 tok/s | 309 |
| 2 | 13.440 s | 304.8 tok/s | 62.8 tok/s | 309 |
| 3 | 14.808 s | 276.6 tok/s | 60.5 tok/s | 309 |
| 4 | 15.356 s | 266.7 tok/s | 63.0 tok/s | 309 |
| 5 | 11.853 s | 345.6 tok/s | 66.8 tok/s | 309 |
| 6 | 14.705 s | 278.6 tok/s | 64.0 tok/s | 309 |

Runs 4 to 6 repeated the measurement after the example was rebuilt with an equivalent
`if let` shape over the same argument handling. The spread across all six is 263.2 to 345.6
tok/s and comes from how much of the expert weight set a fresh process pages in, not from the
kernel path, which is why six runs are recorded rather than the best three.

Median 278.6 tok/s, 21% of the 1350 floor. These are cold runs and the cold penalty is
content-dependent: a broad-routing prompt reads about 12 GB of expert weights that the
pattern prompt never touches, and a fresh process pays to page them in. The same process
reads `profile all` at 5570.08 ms on its second pass, 735 tok/s, so both states are real and
both are recorded. The same binary on the repeated pattern reads 711 tok/s cold and 5213.50
ms warm (786 tok/s), which is how much the old prompt flattered prefill: 2.6x cold, 7% warm.

Warm pass, 4096 rows, `profile all`:

| kernel | ms | note |
|--------|----|------|
| `moe_gather_q4_n128_k32d` | 2206.54 | 30 layers, pad 64 against a count near 32 |
| `gemm_q4_m64n128_k32d` | 1709.74 | 6.3 TFLOP/s against a 13.45 TFLOP/s pure-MMA pipe |
| `q4_attn_decode_rows` | 944.43 | 10 full-attention layers, dense history |
| `q4_gdn_scan_reg` | 245.39 | 128x128 state held in registers |
| `router_rows` | 174.61 | 256x2048 fp32, one thread per expert |
| `q4_attn_qkv_rows` | 154.76 | 10 layers |
| `moe_act_slots` | 121.34 | silu and gate over 8192 slot rows |
| `rmsnorm_rows` | 103.13 | 81 dispatches |
| `hyper_mix` | 83.31 | 4 copies per layer |
| `moe_reduce` | 81.81 | float4, 512 threads |
| rest | under 70 each | 18 kernels |

Kept kernels, each with a same-session A/B, floor passing, `qwen4_verify ... check`
`match=true`, `qwen4_spec ... check` 252/252 accepted, `qwen4_logits batch 16` unchanged at
`220 14.831436`:

| kernel | change | before | after |
|--------|--------|--------|-------|
| `moe_gather_q4_n128_k32d` | double-buffered 64x128 tile, 24704 B dynamic threadgroup memory | 1941.89 ms | 1738-1786 ms |
| `q4_gdn_scan_reg` | state in registers, one write-back per chunk | 407.16 ms | 241.35 ms |
| `moe_reduce` | float4 accumulator, 512 threads, dead routed store dropped | 194.97 ms | 77-82 ms |
| `q4_attn_decode_rows` | four rows per threadgroup, one key/value read per position | 836-870 ms at 32k | 215-240 ms at 32k |

Rejected, measured against the same warm profile:

| variant | ms | verdict |
|---------|----|---------|
| 32-row MoE tile, single buffered | 2203.22 | half the rows per weight stage |
| 32-row MoE tile, 512 threads, dynamic tile | 2698.05 | one threadgroup per SM, all warps stall on each barrier |
| 32-row MoE tile, kstep 16, double buffered | 2344.00 | buffering did not rescue the narrow tile |
| `moe_pad` 128 for wide rows | 1766.63 | padding rows are never read back |
| `PREFILL_BATCH` 2048 | 1769.90 | no gain for 4x the scalar scratch |
| dense 64x128 at kstep 16, static tile | 1750.83 | same tile without double buffering |
| dense 128x128, 512 threads, dynamic tile | 2584.06 | occupancy loss beats the wider tile |
| `moe_act_slots`, one threadgroup per row | 153.32 | worse than 128.47 |
| `moe_act_slots`, float4 per slot | 150.51 | worse than 128.48 |

The MMA density of a staged tile is `M*N/(M+N)`: 64x128 gives 42.7 and 32x128 gives 25.6, so
a narrower tile needs more staging work per flop and cannot win here. The wider direction
needs more than 8 warps to keep the tile fed, and 512-thread threadgroups with about 16 KB of
threadgroup memory drop to one resident threadgroup on this part. 256 threads over 64x128 with
24704 B of dynamic threadgroup memory is where the two curves cross, for dense and for MoE.

One regression was found and fixed during this pass: sixteen dispatches in
`crates/oxide-engine/src/qwen4_gpu/batch.rs` had been widened from `[256, 1, 1]` to
`[512, 1, 1]` without a matching kernel change, so the scatter and prefix path corrupted
routing. It presented as a 9x too-fast MoE and `last_token=248319` in `qwen4_pp` while
`qwen4_logits`, `qwen4_verify` and `qwen4_spec` all still read correctly. Only `moe_reduce`
legitimately runs 512 threads now.

The TG protocol cannot be executed yet: it needs 206,072 logical positions and `MAX_CONTEXT`
is 131,072 (`crates/oxide-engine/src/qwen4.rs:1975`), clamped in `Qwen4Gpu::new`, so the run
aborts at the 128K boundary. Plain decode on the corpus reads 60 to 63 tok/s and block verify
reads 210 to 285 tok/s on the oracle-style prompt, both far from 250.

**[S] Corrected later:** `MAX_CONTEXT` is now 524,288 with a 128K default, and the 206,072-position
TG protocol itself is gone (D-029). That blocker is closed; the throughput blocker is not.


Note on numbering: sections 1.6-1.23 were appended block by block during 2026-12-13/15. Two numbers
were reused in the original file; the later duplicate is now suffixed `b` (1.9b, 1.11b) so links and
references stay unambiguous. Nothing else in those sections was renumbered or rewritten.

### 1.6 Late-attempt variants (2026-12-13, second block)

All at 4096 rows, `qwen4_pp <ckpt> 4096 8 profile`, warm pass, same session:

| variant | measurement | verdict |
|---------|-------------|---------|
| `gemm_q4_m64n128_k8d`, 6176 B dynamic tile | 1837.39 ms dense, pass 5264.16, `last_token=220` | rejected, 6% slower than the 32-wide stage |
| `moe_gather_q4_n256_k16d`, 64 fragments per thread | 16250.67 ms MoE, pass 22578.78 | rejected, register pressure |
| assignment row map in threadgroup memory | 1766.73 ms MoE, pass 5113.83 | rejected, inside the 1738-1786 band |
| dense staging split over two threads per row | 7.70 TFLOP/s against 7.72 | rejected, no separation |

The tree is back at digest `4247b5b4dad4bc61` with these kernels deleted, `cargo fmt --all --check` clean, and `qwen4_pp` back to `decode ... last_token=220`. See D-021 for the utilisation ceiling these four results establish.

### 1.7 Half-weight GEMM probe (2026-12-13, third block)

D-021 claimed the staged 4-bit GEMM family tops out at 7.0 TFLOP/s and that PP above 800 tok/s was therefore unreachable. That inference is wrong, because the dequant is a real cost and it can be removed. `metal/gemm/gemm_f16.metal` is the same 64x128 tile, the same 32-wide K stage, the same 24704 B of dynamic threadgroup memory and the same grid as `gemm_q4_m64n128_k32d`, with `device const half *w` staged directly instead of unpacked, scaled and biased:

`./target/release/examples/gemm_simd_bench 4096`, one process, q4 arm then f16 arm at the same shapes:

| shape | 4-bit | half weights | gain |
|-------|-------|--------------|------|
| in_qkv 8192x2048 | 17820.9 us, 7.71 TFLOP/s | 13817.3 us, 9.95 | +29% |
| in_z 4096x2048 | 9083.8 us, 7.57 | 7098.2 us, 9.68 | +28% |
| out_proj 2048x4096 | 9776.1 us, 7.03 | 7209.6 us, 9.53 | +36% |
| hyper_down 260x8192 | 4263.9 us, 4.09 | 2993.4 us, 5.83 | +42% |
| hyper_up 8192x256 | 1920.6 us, 8.94 | 1737.6 us, 9.89 | +11% |
| lm_head 248320x2048 | 525501.0 us, 7.93 | 419514.0 us, 9.93 | +25% |

`simd_peak` on the same run reads 13.34 TFLOP/s at 640 threadgroups, so the half-weight tile runs at 71 to 74% of the pure-MMA pipe where the 4-bit tile runs at 53%. The difference is exactly the nibble extract, scale, bias and store that the packed path does for every staged value.

Model arithmetic at the measured warm profile (30% faster dense): dense 1738 ms becomes about 1254, the pass goes from 5240 to about 4760 ms, which is 860 tok/s warm instead of 786. The routed experts stay 4-bit because their 12 GB of streamed weights would become 48 GB in half precision; only the resident dense weights (about 0.9 GB at 4-bit, 3.6 GB at half) are worth repacking. That is a memory-ledger decision, not a kernel one.

### 1.8 Half-weight dense cache in the model path (2026-12-13, third block)

The kernel probe in 1.7 was wired end to end: `GpuAffine` gained a `w16` half copy, `repack_half` expands a 4-bit matrix on the device with `unpack_q4_half`, `gemm_n` takes the half tile whenever `w16` is present, and `Qwen4Layer::repack_dense` converts the GDN and attention projections, the shared expert and the hyper mixers at load. Experts are `GpuAffine::view`, which never carries `w16`, so the routed gather stays 4-bit by construction.

`qwen4_pp <ckpt> 4096 8 prompt=<corpus> profile` with the cache on:

| kernel | baseline 1.5/1.6 | half cache on |
|--------|------------------|---------------|
| `gemm_f16_m64n128_k32d` | n/a | 1403.36 ms |
| `gemm_q4_m64n128_k32d` (rest) | 1738 total | 310.53 ms |
| dense total | 1738 | 1713.89 |
| `moe_gather_q4_n128_k32d` | 2206.54 | 2242.41 |
| `q4_attn_decode_rows` | 944.43 | 937.09 |
| pass | 5570.08 | 5569.57 |

Output is unchanged (`last_token=309`), so the repack is exact, but the speedup is 1.4%, not the 30% the isolated probe promised. The reason is traffic, not arithmetic: a 64-row output tile re-reads a projection's weights once per 64-row group, so a 4096-row pass touches them 64 times. At 4-bit that is about 58 GB, at half precision about 186 GB, and the extra 128 GB costs roughly 350 ms at the measured 400 GB/s peak, which cancels the dequant saving almost exactly. The probe did not show this because it repeats one matrix three times inside one command buffer and stays L2-resident.

The same arithmetic explains the MoE: 2206 ms for 12.4 TFLOP of padded MMA is 5.6 TFLOP/s, and the padding is pure waste because a 1024-row chunk gives 32 routed rows per expert against a 64-row tile. A 128-row by 64-column tile with 256 threads (eight simdgroups as 4x2, density still 42.7, no 512-thread residency loss) is the untried shape that removes that 2x and halves the dense weight re-reads at the same time. The cache is left wired but dormant behind `HALF_DENSE_WEIGHTS = false` until that tile lands, so the production path does not pay 2.7 GB for 1.4%.

### 1.9 Taller half tile rejected (2026-12-13, third block)

`gemm_f16_m128n64_k32d` (128 rows by 64 columns, 256 threads as eight simdgroups 4x2, same 24704 B of double-buffered threadgroup memory, 16 activation values and 16 weight values per thread) was built to test the traffic model in D-023: halve the row groups and the weight re-reads halve with them.

`qwen4_pp <ckpt> 4096 8 prompt=<corpus> profile`, half cache on, exact output (`last_token=309`):

| tile | dense half part | pass |
|------|-----------------|------|
| `gemm_f16_m64n128_k32d` | 1403.36 ms | 5569.57 |
| `gemm_f16_m128n64_k32d` | 1877.95 ms | 6019.29 |

34% slower, so the traffic model is wrong for this kernel: halving the re-reads does not pay because the narrower N doubles the number of output tiles and the staged bytes per flop. The dense GEMM is staging-instruction bound, not DRAM bound. Kernel deleted, `gemm_half` back to `gemm_f16_m64n128_k32d`, and `HALF_DENSE_WEIGHTS` back to `false` because the 19% dense saving does not survive to the pass level (1713.89 against 1738) while costing 2.7 GB.

### 1.9b Splash comparison and the 8K breakdown (2026-12-13)

Splash on the same machine with `unsloth/Qwen4-35B-A3B-MLX-4bit`, KV int8, weights original,
fresh nonce prompts, greedy, 192 generated tokens: PP **1604.8** tok/s at 8,197 prompt tokens,
**1353.6** at 28,706, **1043.4** at 113,216, with TG **305.1 / 293.3 / 205.3**.

Oxide on the pinned coding corpus reads 191.1 tok/s cold and 478 warm at 8k, and 217.8 cold at
28.7k. A profile must use a row count that is a multiple of `PREFILL_BATCH`, because the example
prints the counters of the last chunk's plan only; at 8,197 rows the last chunk is 5 rows and the
wide-kernel lines disappear.

Warm 8,192-row pass, 13130.25 ms (624 tok/s):

| kernel | ms | share |
|--------|-----|-------|
| `moe_gather_q4_n128_k32d` | 4160.36 | 31.7% |
| `q4_attn_decode_rows` | 3915.43 | 29.8% |
| `gemm_q4_m64n128_k32d` | 3419.66 | 26.0% |
| `q4_gdn_scan_reg` | 505.69 | 3.9% |
| `router_rows` | 364.26 | 2.8% |
| `moe_act_slots` | 314.64 | 2.4% |
| `rmsnorm_rows` | 227.67 | 1.7% |
| `hyper_mix` | 183.40 | 1.4% |
| `moe_reduce` | 177.14 | 1.3% |
| `q4_ple_gate` | 158.91 | 1.2% |

Splash needs 8192 tokens in 5.1 s, so the pass has to fall 2.57x. Attention is the largest single
recoverable term: it does 1.4 TFLOP/s out of a 13.45 TFLOP/s pipe, and a fused MMA kernel that
keeps the key tile in threadgroup memory should reach 5 to 6 TFLOP/s, which takes 3915 ms to
about 900. That lands the pass near 10.1 s (810 tok/s) and still leaves the two GEMM families at
6.3 to 6.5 TFLOP/s.

### 1.10 Eight-row attention (2026-12-13)

`q4_attn_decode_rows` now keeps eight rows of softmax state and accumulators per threadgroup
(`row0 = tgid.x * 8`, grid `[rows.div_ceil(8), heads]`), so one key and value read feeds eight
queries instead of four. Arithmetic per row is untouched, so the result is exact: `last_token=309`
on the 4096-token corpus and `qwen4_verify ... check match=true first_diff=None`.

Warm 8,192-row pass: attention **3915.43 to 3326.47 ms**, pass **13130.25 to 12549.97 ms** (653
tok/s), MoE 4157.04 and dense 3389.27 unchanged. Digest `5751cd9b0bde5ae7`, 21 shaders.

Halving the key and value traffic only bought 15%, so attention is issue bound, not bandwidth
bound: per position each lane now runs eight dots, eight softmax corrections and two `exp` calls.
That is the case for a real MMA kernel, since `simdgroup_matrix` replaces thirty-two scalar FMAs
with one instruction and drops the divergence. More rows per threadgroup will not help: eight is
already at the register limit (64 accumulators plus 16 softmax scalars).

### 1.11 Grid order and the staging verdict (2026-12-13)

Row-major grid order swapped for column-major (`[batch/64, ld/128, slices]` with `n0 = tgid.y * nwidth`, `m0 = tgid.x * mwidth`), measured on the 4096-row coding corpus in the same session:

| arm | dense | MoE | warm pass |
|-----|-------|-----|-----------|
| n-major (original) | 1797.83 ms | 2289.26 ms | 5475.17 ms |
| m-major (swap) | 1896.62 ms | 2531.79 ms | 5652.10 ms |

The MoE line was not touched by this edit, so the 10% MoE move is machine drift and the swap separated nothing. Reverted; `kernels.lock` is back to `5751cd9b0bde5ae7`. See D-024.

Also fixed in this block: `qwen4_pp` now aborts with `resident plan unavailable: shader function not found: <name>` instead of silently running the per-token path when the GPU plan fails to build, and prints `resident gpu_bytes=19402454016` on a healthy load. A missing `shared_logit_rows` in the metallib had been turning every benchmark into a 30x slower per-token pass with no error.

### 1.11b Vectorized staging in both 4-bit tiles (2026-12-13, third block)

Both the dense tile and the gathered expert tile now produce the dequantized stage in MMA
fragment order instead of value order. Weights: four output rows and eight k values per
thread, one word per row and one scale/bias pair per row, so the eight dequantized k values
leave as eight `half4` stores instead of thirty-two scalar stores. Activations: one row and
eight consecutive k per thread, two `float4` loads and two `half4` stores. The tile stride
went from 129 to 136 halves so every row start is 16-byte aligned, which raises the dynamic
threadgroup request to 25600 bytes on those two dispatches only.

| arm | dense ms | MoE ms | pass ms |
|-----|----------|--------|---------|
| base | 1812.83 | 2364.07 | 5481.61 |
| new | 1816.18 | 2157.20 | 5361.75 |
| base | 1692.27 | 2150.20 | 5468.61 |
| new | 1654.00 | 2025.84 | 5187.73 |

Dense mean 1752.55 to 1735.09 is 1%, inside the drift, so the dense win is not separated
this block (an earlier ABBA read 3.8%; the honest reading is "small, sometimes zero"). The
MoE mean 2257.14 to 2091.52 is 7.3% with the same sign in both pairs. Pass mean 5475.11 to
5274.74, 3.7%, which is 776 tok/s warm at 4096 rows.

Correctness unchanged: `qwen4_logits batch 16` still reads `at 220 14.831436` and
`at 95882 3.117294`, `qwen4_verify 512 200 30 check` still reads `last_token=77`,
`check match=true first_diff=None`.

Also rejected this block: swapping the dense grid to m-major so sixty-four consecutive
threadgroups share one weight tile read 1896.62 ms against 1797.83 for n-major, with the
untouched MoE drifting 10% in the same run, so L2 reuse is not what limits the tile.

### 1.12 Two-block dense tile (2026-12-13, fourth block)

`gemm_q4_m128n128_k32s` stages one 128x128 weight tile and multiplies two 64-row activation blocks against it, halving the dequant per output row.

| arm | dense ms | MoE ms | pass ms |
|-----|----------|--------|---------|
| `gemm_q4_m64n128_k32d` | 1753.12 | 2107.83 | 5499.64 |
| `gemm_q4_m128n128_k32s` | 20207.20 | 2272.42 | 23684.25 |
| `gemm_q4_m64n128_k32d` | 1655.81 | 2041.77 | 5189.89 |
| `gemm_q4_m128n128_k32s` | 20002.44 | 2011.48 | 23608.62 |

Exactness held (`qwen4_logits batch 512` -> `at 220 20.548754`, `batch 16` -> `at 220 14.831436`, `qwen4_verify 512 200 30 check` -> `match=true`), so the 12x loss is the dynamic accumulator index pushing fragments into local memory. Kernel and dispatch deleted, digest `726ae70efccde1f5`. See D-025.

### 1.13 Tensor-pipe attention, dense tile and router (2026-12-13, fifth block)

All runs are warm `profile` passes on the pinned 4096-token coding corpus, `qwen4_pp <ckpt> <rows> 1 prompt=coding.txt profile`, checkpoint `mlx-community/Qwen4-35B-A3B-4bit` snapshot `8f55c017`, digest `0280c7c95b8e9486` (21 shaders). One GPU job at a time.

| change | 4096 rows | 8192 rows |
|--------|-----------|-----------|
| session start (batch 1024) | pass 5182.39, attn 837.53, MoE 2018.68, dense 1656.43, router 176.78 | pass 11995, attn 3720 (recorded earlier) |
| `PREFILL_BATCH` 1024 -> 4096 | pass 4586.45, MoE 1326.70 | |
| `q4_attn_flash_rows` (32 rows x 128 keys, MPP float QK/PV) | attn 143.81, pass 3898.69 | attn 635.39, pass 9076.85 |
| `gemm_q4_splash_m128n64_k64` (4 simdgroups share one 64-column stage, float activations) | dense 1475.17, pass 3687.45 | dense 3500.55, pass 8358.08 |
| `router_mpp_rows` (batched tensor-pipe router dot) | router 36.81, pass 3540.79 | router 82.33, pass 7485.99 |

Warm rates: 4096/3.54079 = **1157 tok/s**; 8192/7.48599 = **1094 tok/s**. The 8K rate is the honest one since it uses two resident chunks; the 4K gate is measured at 4096 rows. **[S]** That was the protocol then; the current PP gate is 131,072 tokens.

Exactness: `qwen4_logits batch 512` moved from `at 95882 3.616684` / `at 220 20.548754` (old tiles) to `at 95882 3.666733` / `at 220 20.307526` after the attention kernel, and `at 220 20.282539` after the router. The top-1 token is 220 throughout. `qwen4_verify 512 200 30 check` still reads `last_token=77`, `check match=true first_diff=None`, so the greedy stream over 200 tokens is unchanged. The shift is the MPP float matmul's summation order (standalone probe: max relative error 2.4e-7 on random 32x32x32; a direct 32x128x256 attention tile agrees with a CPU float reference to 1.5e-6). The one-token floor path is untouched.

Rejected in the same block:

| variant | measurement | verdict |
|---------|-------------|---------|
| `gemm_q4_m128n128_k32d`, 512 threads, 4x4 simdgroups | dense 1973.92, pass 4225.65 | rejected, 17.5% slower |
| same tile, 256 threads, 4x2 simdgroups and 64 accumulators per thread | dense 20808.06, pass 23019.77 | rejected, spills to local memory |
| `moe_gather_q4_splash_m128n64_k64` | MoE 2043.56 against 1324.34 | rejected, gathered rows must be staged and N=64 halves the activation reuse |
| `router_rows` unchanged | router 176.78 | superseded by `router_mpp_rows` |

The MoE result fixes the tile constraint: a gathered tile wants the widest N it can stage (128), so the next MoE attempt must raise M while keeping N=128 and still double-buffering both stages.

Follow-up in the same block:

- `moe_gather_q4_n128_k32d` now applies the expert activation while it stages the down projection's input (`p[5]`), so wide chunks skip the separate `moe_act_slots` pass. 4096 rows: pass 3540.79 -> 3561.11 in one pair and MoE 1292.04 -> 1351.41 with the pass removed, so the fusion is inside run-to-run drift; 8192 rows: `moe_act_slots` 263.50 ms disappears from the profile. Exactness: `qwen4_verify 2048 200 30 check` -> `last_token=77`, `match=true`.
- `q4_gdn_scan_reg` drops the third barrier per token: the next token's `summed` write is ordered by its own first barrier, which part 0 reaches only after reading the previous result. 4096 rows: GDN scan 246.03 -> 237.43 ms; `qwen4_logits batch 16` still `at 220 14.831436`, `at 95882 3.117294`; `qwen4_verify 512 200 30 check` still `match=true`.

Final warm passes this block, digest `0280c7c95b8e9486` before the last two edits and `cargo fmt`/clippy clean after them: 4096 rows 3557.31 ms (1151 tok/s), 8192 rows 7454.58 ms (1099 tok/s). Splash remains at 1604.8 tok/s at 8197 and 1353.6 at 28,706, so the 8K row is still 1.46x behind.

### 1.14 QSA scaffolding (2026-12-13, fifth block)

`Qwen4Config` now parses `indexer_n_heads`, `indexer_kv_heads`, `indexer_head_dim`, `indexer_budget` and `indexer_compress_ratio` (`qsa_*` fields, `qsa_top_blocks()` = 512 for this checkpoint, `has_qsa()`). `AttnWeights` carries an optional `IndexerWeights` (`index_qk` in the 4-bit affine layout plus the two per-head RMS norms), loaded by name from `{prefix}.indexer.*`; the MTP layer passes `None`.

Evidence: `cargo test --release -p oxide-engine --lib qsa_geometry` passes against `tests/fixtures/qwen4-35b-a3b/config.json` (4/1/128/2048/4) and asserts the synthetic dense config has no QSA. Loading the real snapshot still gives the recorded one-token logits, `at 220 14.831436`, `at 95882 3.117294`, so the extra tensors do not disturb the dense path.

`qwen4_qsa` now holds the CPU reference arithmetic: per-head RMS norm, half-split partial RoPE, the float32 four-token key mean, the per-head relu score sum over `sqrt(head_dim)` and the deterministic top-block selection (descending score, ties to the lower block id, returned ascending). Seven unit tests cover the norm scale and weight, RoPE identity at position zero and a rotated pair, the pooled mean, the relu-before-sum rule and the tie-break. `cargo test --release -p oxide-engine --lib qwen4_qsa` passes 7/7. The reference currently stays in float32; the Metal path must pin whether it stores bf16 like splash and the MLX reference.

Not yet done: indexer scoring, top-k selection, selected-KV attention, the QSA floor and dynamic context beyond 128K. Until those land, `MAX_CONTEXT` stays 131,072 and the 128K TG protocol still cannot run. [S] All of it landed later; the cap is now 524,288.

Thermal spread check: the same binary that read 7454.58 ms at 8192 rows before the fused activation and the GDN barrier removal read 7781.15 ms after them in the next pass, with dense 3250.87 -> 3535.26 and MoE 2702.90 -> 3096.72 while the untouched `q4_attn_flash_rows` moved 581.07 -> 622.16. That is a 4.4% whole-run drift, so neither the fusion nor the barrier change is separated by these two runs; the honest range for the 8192-row warm pass today is **7455-7781 ms (1053-1099 tok/s)**, and the 4096-row range is **3541-3557 ms (1151-1157 tok/s)**. The bench matrix ran between the two 8K passes and is the likely heat source. Re-run the ABBA pairs on a cool GPU before quoting a single number.

32K row, `qwen4_pp <ckpt> 32768 1 prompt=coding.txt pass` (new pass-only mode: one warm pass, then the mean of three), same binary: **53,615.23 ms = 611.2 tok/s** at 32,768 rows, cold first pass 64,474 ms. Splash at 28,706 prompt tokens is 1353.6 tok/s, so the 32K row is 2.2x behind and the deficit is now the dense-attention quadratic: at 32K the flash tile alone is roughly twelve times its 8K cost while the GEMM terms grow four times. No amount of tile tuning closes that; the QSA selection (T02.4-T02.9) is the next required change for the 32K and 128K rows.

### 1.15 QSA Metal kernels (2026-12-13, fifth block)

`metal/qwen4/qsa.metal` adds four kernels:

- `qsa_pool_keys`: one threadgroup per four-token block, float32 mean of the raw indexer keys, per-head RMS norm, partial RoPE at the block's first position.
- `qsa_prepare_queries`: per-head query norm and partial RoPE at the row's position.
- `qsa_score_rows`: 32 rows by 64 blocks of four heads on `matmul2d` (float), relu per head, sum over heads, divide by `sqrt(128)`.
- `qsa_select_rows`: four 8-bit radix passes on the non-negative float bits to pin the exact cutoff key, then a contiguous-chunk prefix scan that takes equal-score blocks in ascending block id.

Standalone validation, `mpprun/qsahost.swift` against a double-precision CPU implementation of the `qwen4_qsa` arithmetic, 64 rows, 16 blocks, 4 heads of 128, top 8:

```text
block key max abs diff 2.0549481728471264e-06
query max abs diff 3.604804294621289e-06
score max abs diff 1.0756766805286588e-05, selected rows mismatched 0/32
```

The first selection run mismatched 32/32 because only thread 0 updated the radix prefix; the cutoff now lives in threadgroup memory. The tie-heavy path is covered by the `select_top` unit tests, not yet by a GPU case.

`qsa_attn_sparse_rows` is the same 32-row by 128-key flash tile with a per-group union word (`qsa_group_masks`) for skipping empty tiles and a per-row block bitmap for masking. Against the dense `q4_attn_flash_rows` on synthetic data, 32 rows, 256 keys, all blocks selected:

```text
all-selected max abs diff 0.0
masked row0 max abs diff 1.4305115e-06
```

The masked case selects blocks 0 and 3 only (keys 0..3 and 12..15) for row 0; the CPU reference attends exactly those keys. Neither the indexer nor the sparse kernel is wired into the model plan yet, so the PP/TG rows in 1.13-1.14 are unchanged by this block.

### 1.16 QSA wired into the prefill plan (2026-12-13, fifth block)

`plan_attn` now projects `index_qk`, runs `qsa_prepare_queries` and `qsa_pool_keys` once per chunk into a per-layer absolute block-key cache (`LayerBuf::qsa_keys`, 16 MiB at 131,072 positions), and then emits `qsa_score_rows`, `qsa_select_rows`, `qsa_group_masks` and `qsa_attn_sparse_rows` in 128-row batches. The select sets the incomplete current block's tail bit; the attention reads the batch-local bitmap and the group union. The branch is behind `QSA_PREFILL_ENABLED` in `qwen4_gpu/batch.rs` and is currently **false**.

Correctness at the all-selected boundary: at 512 rows every one of the 128 blocks is selected, and QSA and dense produce **identical** logits, `at 220 20.282539`, `at 95882 3.702621` (the `20.307526` in 1.13 predates the router change). No NaN after fixing the group-mask base: the group mask is batch-local and the attention had been given the global group index.

Measured cost of enabling it:

| rows | QSA pass | dense pass | sparse attention | indexer kernels |
|------|----------|------------|------------------|-----------------|
| 4096 | 3702.57 ms (1106 tok/s) | 3557.31 ms (1152) | 268.14 vs 143 | 110.2 ms |
| 8192 | 8602.22 ms (952) | 7454.58-7781.15 | 995.21 vs 581 | 292.9 ms |
| 32768 | 59,799.97 ms (548) | 53,615.23 ms (611) | not split | not split |

The cause is the tile union, not the indexer: a 32-row attention tile runs a key tile if **any** of its rows selected it. With 512 selected blocks out of 1024 (4K), 2048 (8K) or 8192 (32K) blocks, the union is 100%, 100% and 87% of the blocks, so the mask check and the score/select dispatches are pure overhead. Splash runs 8-row sparse tiles (`SPLASH_ATTENTION_TILE_ROWS 8`) exactly to shrink that union; at 32K an 8-row union of 512/8192 selections is about 40%, and at 128K about 12%, versus 87% and 38% for 32 rows.

Thermal caveat: the last dense profile after these runs reads 4335.63 ms with dense 1912.34, MoE 1565.53 and attention 155.36, a uniform 20-30% slowdown against the cooled 3557.31/1469/1292/143, so the GPU was hot from the preceding long passes. The cooled numbers in 1.13 remain the reference; the QSA comparison rows above are from the same hot window and are directionally valid but not release-grade.

The QSA plan scratch and the per-layer block-key caches are now allocated only when
`QSA_PREFILL_ENABLED` is true, so the dense prefill path carries no extra memory or buffers
while the switch is off. With the switch off, `qwen4_logits batch 16` still reads
`at 220 14.831436`, `at 95882 3.117294` and `batch 512` still reads `at 220 20.282539`,
`at 95882 3.702621`. Digest `43d63b3f5f92af2e` (22 shaders), `cargo xtask ci` clean.

The QSA-on versus QSA-off pairs above were taken on a hot GPU (the dense control moved from
3557 to 4176-4335 ms in the same window), so they establish the sign and the union cause but
not a release-grade delta. The cooled repeat is the first measurement to run when the machine
is back to idle: same binary, `QSA_PREFILL_ENABLED` toggled, ABBA pairs at 4K, 8K and 32K,
with the GPU allowed to return to the pre-run thermal state between pairs.

### 1.17 Eight-row and sixteen-row QSA tiles (2026-12-13, sixth block)

The 8-row tile is not usable: MPP `matmul2d` with `execution_simdgroups<1>` and M=8 compiles but produces wrong scores even in the standalone harness (`all-selected max abs diff 2.36`, masked 1.23). M=16 with two simdgroups is exact: `all-selected 9.5e-7`, masked `1.9e-6`.

`qsa_attn_sparse16_rows` (16 rows, 128 keys, two simdgroups) plus the 16-row `qsa_group_masks` were then checked with the full model geometry in the harness: 64 rows, lengths 1..64, 16 heads, 2 KV heads, `kv_dim 512`, query stride 4096, gate stride 8192, 1024 bitmap words, real select and group kernels. The bitmap matches on 64/64 rows and the output matches the CPU reference to **5.0e-6**. Two harness mistakes were found on the way: the attention grid omitted the head dimension, and an earlier debug select used a non-atomic `|=`; both were fixed.

The integrated path still returns NaN even with the group mask forced to all ones and the select forced to every complete block, while the same kernels are exact in the harness. `QSA_PREFILL_ENABLED` is back to **false** and the dense logits are restored (`at 220 20.282539`, `at 95882 3.702621` at 512; `14.831436` / `3.117294` at 16). The remaining suspect is the model-side bitmap/scratch state rather than the kernel math: the next step is to dump the first full-attention layer's bitmap, group mask and `merged` output and compare them with a dense run forced to the all-selected bitmap.

### 1.18 QSA 16-row tile enabled: the 32K and 128K rows flip (2026-12-13, sixth block)

**Withdrawn, kept for history.** The rows below were produced by a QSA path that returned all-NaN
logits and was never logit-checked; section 1.22 found the defect and 1.23 replaced the numbers. The
real 128K QSA row is 392.1 tok/s, not 1177.9. Do not quote anything in 1.18-1.20 as a PP win.

`QSA_PREFILL_ENABLED` is true with the 16-row tile. The integrated NaN was a mismatched group
mask (the attention read 16-row groups while the mask had been built for 32), found by
rebuilding the emit block cleanly; the 16-row select/group/attention chain then matched the
standalone harness and the greedy stream.

Warm `pass` measurements, pinned 4096-token coding corpus, `qwen4_pp <ckpt> <rows> 0 prompt=... pass`:

| rows | QSA 16-row | dense (same block) | splash |
|------|------------|--------------------|--------|
| 4096 | 3665.57 ms = **1117.4 tok/s** | 3557.31 ms = 1152 | n/a |
| 8192 | 8301.95 ms = **986.8 tok/s** | 7454.58-7781.15 = 1053-1099 | 1604.8 at 8197 |
| 32768 | 29,385.22 ms = **1115.1 tok/s** [S] NaN path | 53,615.23 = 611 | 1353.6 at 28,706 |
| 131072 | 111,277.47 ms = **1177.9 tok/s** [S] NaN path | not run (extrapolates far below) | 1043.4 at 113,216 |

The 128K cold pass was 119,630 ms = 1095.6 tok/s, also above splash. This is the first row
where Oxide beats splash: **1177.9 against 1043.4 at 128K**, and the 32K row improves 1.82x over
the dense path. The 4K and 8K rows still lose to the dense path by 3% and 7% because the 16-row
union is still nearly all blocks there.

**[S] Withdrawn by 1.22/1.23:** those rows were NaN, so this is not the first win. The corrected
128K sparse row is 392.1 tok/s.

`qwen4_verify 512 200 30 check` still reads `last_token=77`, `match=true` with the QSA prefill.

### 1.19 Context ceiling raised to the checkpoint's 1M (2026-12-13, sixth block)

**Withdrawn rows.** The throughput numbers in this section came from the same NaN QSA path as 1.18.
The context-window mechanism they describe (explicit `ctx=`, 128K default, no 1M allocation by
default) is still accurate and was later re-confirmed; the tok/s figures are not.

`MAX_CONTEXT` is now 1,048,576 (the checkpoint's `max_position_embeddings`). The plain
`Qwen4Model::load` keeps a 128K default window (`DEFAULT_CONTEXT`) and `load_with_context` /
`from_weights_with_context` allocate the requested window, so nothing allocates 1M KV by
default. `qwen4_pp` takes `ctx=<tokens>` to request a window.

Evidence, single cold passes of the pinned coding corpus, QSA 16-row on:

| prompt tokens | window | seconds | tok/s | gpu bytes |
|---------------|--------|---------|-------|-----------|
| 131,072 | 131,072 | 119.63 | 1095.6 [S] logits unchecked | 19.40 GB |
| 262,144 | 262,144 | 231.40 | 1132.8 [S] logits unchecked | 19.40 GB |

The 256K prompt crosses the old 131,072 cap and runs, which confirms the positions, QSA block
addressing and chunked prefill beyond 128K. A full 1M prompt at the current fp32 KV would need
about 40 GB of KV on top of the 19.4 GB resident weights (59.4 GB of 64 GB), so it is not
attempted again after the interrupted run; the memory-feasible 1M path needs half or paged KV
(T03.2/T03.3), not a larger cap.

### 1.20 Development context ceiling and the 128K TG mechanism (2026-12-13, sixth block)

**Partly withdrawn.** The prompt-throughput rows below used the NaN QSA path (1.22) and are not
valid PP wins; the real 128K QSA row is 392.1 tok/s (1.23). The TG mechanism rows (147.4 tok/s
diagnostic, phase split, verify-depth sweep) were measured on the verify path and are still the
recorded TG evidence, with the caveat that they use a synthetic prompt.

The engine cap is now **524,288** on this 64 GiB machine (the checkpoint advertises 1,048,576,
but fp32 KV at 1M is ~40 GiB beside the 19.4 GiB weights; the constant is documented and can be
raised on a larger box). Requested windows still go through `load_with_context` / `ctx=`.

New corpus after the temp-directory wipe: same recipe from the current sources,
360,786 bytes, sha256 `d39deab303d7789d88150d2d885bb557cdfb82949758a4343a55da56243b79a6`.
The 128K/256K rows below were measured on the previous copy of the recipe; the token count and
content class are unchanged.

| prompt | window | seconds | tok/s | note |
|--------|--------|---------|-------|------|
| 131,072 | 131,072 | 119.63 | 1095.6 [S] logits unchecked | cold |
| 262,144 | 262,144 | 231.40 | 1132.8 [S] logits unchecked | crosses the old cap |
| 524,288 | 524,288 | 758.84 | 690.9 [S] logits unchecked | dev ceiling, cold; scorer and GEMMs dominate |

TG mechanism at 128K, `qwen4_verify <ckpt> 131072 200 30 ctx=524288 check` (synthetic prompt, so
a diagnostic, not the release TG protocol): **147.4 tok/s**, acceptance 21.70/30, 10 cycles,
`check match=true first_diff=None`, `last_token=248319`. Phase split per cycle: verify 98.3 ms,
rollback 46.9 ms, snapshot 0.3 ms. The flash tile is now used for verify blocks of 16+ rows
(previously 32+), which is the efficient 30-row path at long context. Rollback is 32% of the
cycle and is the first TG target; the verify term is the second.

The release TG gate still needs the real 128K corpus prompt plus 75K generated tokens with the
production speculator, not this 200-token diagnostic.

Verify-depth sweep at 128K, same synthetic prompt and `check` path:

| depth | tps | tokens | cycles | acceptance | verify ms | rollback ms | match |
|-------|-----|--------|--------|------------|-----------|-------------|-------|
| 30 | 147.4 | 227 | 10 | 21.70/30 | 98.3 | 46.9 | true |
| 8 | 21.9 | 203 | 23 | 7.83/8 | 379.7 | 20.3 | true |
| 8 (flash from 8 rows) | 21.9 | 203 | 23 | 7.83/8 | 359.1 | 20.3 | true |

Smaller blocks are much slower per cycle, not cheaper: 9 rows take 359-380 ms to verify
against 30 rows' 98 ms, and lowering the graph attention threshold from 16 to 8 rows only
saves 5%. The fixed per-cycle cost (plan shape rebuild and/or the small-row kernels) dominates
the 9-row path, so depth 30 is the current best; adaptive depth cannot help until that fixed
cost is removed. The rollback column is a replay of the accepted rows, not just the state blit.

`check match=true first_diff=None` in every arm. TG gate still open.

QSA gate for verify blocks: the QSA branch now runs from 8 rows (was 32), and a block whose
row count is not a multiple of four is accepted because the pool already skips the partial
tail. The 9-row verify then drops from 359-380 ms to **68.1 ms** and the 30-row verify keeps
98.3 ms. Same synthetic 128K prompt:

| depth | tps | cycles | acceptance | verify ms | replay ms | match |
|-------|-----|--------|------------|-----------|-----------|-------|
| 30 | 147.4 | 10 | 21.70/30 | 98.3 | 46.9 | true |
| 8 | 95.9 | 23 | 7.83/8 | 68.1 | 20.5 | true |

The verify phase alone at depth 30 runs 21.70/0.0983 = **221 tok/s**; the 46.9 ms replay of
accepted rows is the only thing between the measured 147.4 and the 250 gate. Commit-on-accept
(keep the verify's accepted KV, set the logical position, and advance the recurrent state
without a full prefill) is the next change. The boundary block that a verify chunk completes
mid-context is not pooled yet (later fixed by the absolute-block pooling in the 2026-12-15 entry); the greedy checks still match over 203 tokens.

Replay instrumentation: a `plans_rebuilt` counter on `Qwen4Gpu` increments in
`rebuild_batch`/`rebuild_verify` and is printed by `qwen4_verify`. The depth-8 128K run reads
`plans_rebuilt=2` after the initial prefill and the verify plan, so the 20.3 ms average replay
is **not** a plan rebuild. The per-rollback replay (about 156 ms over the three rollbacks) is
the full forward of the accepted rows, dominated by the MoE expert sweep: 22 accepted rows
route to nearly all 256 experts, so it streams about 20 GB of expert weights and pads the
small per-expert counts. Commit-on-accept therefore needs per-row recurrent snapshots (GDN,
conv and PLE) written by the scans during the verify, restoring the accepted row's snapshot
and keeping the verify's KV with the logical position set to the accepted prefix. The state
is 63 MB per 32-row block for GDN plus the small conv/PLE parts, so the write is a few MB per
row, about 5 ms per cycle, against the 156 ms replay.

### 1.21 Production SpecDecoder TG baseline (2026-12-13, sixth block)

`qwen4_spec <ckpt> 131072 1 2000 30 prompt=coding.txt ctx=524288` (real corpus prompt,
production `SpecDecoder` + `NgramProposer::new(2,1,30)`): prefill 84,338 ms (the batch QSA
path after routing `prefill_taps` without taps through `Qwen4Model::prefill`), decode
490,460 ms for 2,000 tokens = **4.1 tok/s**. `drafted=59,970`, `accepted=0`, `ratio=0.00`:
the 2-gram proposer accepted nothing on the real code tail, so every cycle paid the 31-row
verify and the replay for one token. This is far below both the 147.4 tok/s diagnostic (whose
draft table was built from the prompt and hit 21.7/30) and the 250 gate.

The production TG path has two blockers, in order: a proposer that accepts on real code
(the ngram table at the corpus tail has no continuation; the MTP/DFlash2 draft is the
candidate), and the 31-row verify+replay cycle cost (about 245 ms here against 145 ms in the
diagnostic, the difference being the SpecDecoder's per-row logit readback and accept path).
The earlier per-token `prefill_taps` loop (106 ms/token) was the reason the first 75K attempt
spent an hour before reaching generation; the batch route removes it.

Ngram proposer diagnosis at 128K: `NgramProposer::new(2, 1, 30)` accepted 0/59,970 because
`min_match=1` falls back to unigram continuations and a 65K-entry index clears itself on a
131K prompt. Switching the production driver to `NgramProposer::new(2, 2, 30).with_capacity(1
<< 18)` removes the clear and the unigram fallback, but then `drafted=0`: the seed is
`(last token, pending)`, and the pending token is newly generated, so the pair is usually not
in the prompt. Decode 175.7 s for 2,000 tokens = 11.4 tok/s, still one single-row verify per
token. The ngram route cannot propose on this model's real code.

The required proposer is the checkpoint's MTP head. The hooks are identified: `SpecDecoder`
passes `hidden: None` in `ProposalState` (`spec/mod.rs`), `MtpProposer` needs that hidden
(`spec/propose.rs`), and the target must expose the MTP tap at the pending position from the
batch/verify plan (`Qwen4Model::forward_tapped` is per-token today). `qwen4_mtp` already loads
`MtpHead` and measures depth 1-3 agreement, so the missing piece is the tap plumbing and the
`SpecDecoder` hidden state.

Draft-candidate comparison for the production TG path (2026-12-13):

- **MTP head**: the base 4-bit checkpoint has no `mtp.*` tensors. The cached
  `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` has 76 `mtp.*` tensors, but its config is a mixed
  quantization (mostly `bits: 8, group 64/128`, PLE shards `bits: 4, group 32`), so
  `MtpHead::load` under the base 4-bit group-64 scheme cannot read it. The head needs a
  per-tensor quantization map or a 4-bit requantization before it can drive `MtpProposer`.
- **DFlash2**: `qwen4_dflash2 <4bit target> <RadixArk DFlash2> 64` loads a 300 MiB draft,
  `taps [19,23,27,31,35]`, and measures **28 accepted / 259 drafted = 1.76 tok/cycle**,
  draft 10.9 ms + verify 18.8 ms + split 4.4 ms + select 5.5 ms per cycle at short context.
  The run then fails with **`draft changed the output`**: the produced sequence is not the
  greedy sequence (the draft head diverges at position 5, `4307` against `27502`). That is an
  exactness bug in the current DFlash2 block/accept path, not just low acceptance.
- **Corpus-fed ngram**: 0 accepted, 11.4 tok/s (1.21).

No draft candidate is usable today; DFlash2 is closest but must first be made exact.

DFlash2 exactness root cause: the example's greedy baseline used the batch `prefill`/`forward`
path while the speculative arm used the per-token tap `prefill_taps`/`forward_attn_taps`
path. With identical weights the two paths diverge at the argmax (prompt position 5:
`4307` on the batch path, `27502` on the tap path), so the benchmark compared different
models. Running both arms through the tap path gives:

```text
dflash2 44.6 tok/s, 37 cycles, 259 drafted, 28 accepted, 36 rejected, 1.76 tok/cycle
greedy head  [271, 4639, 11316, 369, 279, 4307, 27502, 13]
draft head   [271, 4639, 11316, 369, 279, 4307, 27502, 13]
sequences identical: true
```

So the DFlash2 block/accept logic is exact; the draft accepts 1.76 tok/cycle at short
context. The production blocker is the two prefill paths: `prefill_taps` is per-token and
impractical at 128K, and the batch plan does not capture the tap hidden the proposer needs.
The fix is batch tap capture (the tapped layer's attention input per row) so `prefill_taps`
uses the batch/QSA path and both the greedy and speculative arms share one numeric path.

MoE small-expert skip A/B on the restored pinned corpus (`b128591` sources, 337,819 bytes,
sha256 `2942cd43...`, exact token stream since `last_token=11` matches): skip on 2315.89 ms,
skip off 2314.64 ms, which is **neutral**. The `profile moe_gather` filtered number (163 vs 156 ms)
is not trustworthy: the filter skips the router/sort steps and the MoE reads empty counts, so
it is a grid of immediate returns. The full-pass 2315 ms is the real figure and is 1.24 s
below the previously recorded 3665/3557; that gap is not the skip and needs a cooled
QSA-on/off pair with a full-pass breakdown before it is claimed. The skip is kept (safe on
full-count tiles, helps only a skewed tail).

The temporary corpus rebuild during the server restart is replaced by the commit-pinned
`b128591` corpus, so future numbers compare with the recorded baseline.

### 1.22 Correction: the QSA prefill returns NaN at 4096 rows (2026-12-13, sixth block)

`qwen4_logits batch 4096` with `QSA_PREFILL_ENABLED = true` returns **all-NaN logits**, while
the same build with QSA off returns the finite `220 22.657631` head. The `pass`/`profile`
harness never checked the logits, so the QSA-on arms below are the NaN path, not a speedup:

| arm | 4K | 8K |
|-----|----|----|
| QSA off (dense, verified finite) | 3537.81 ms = 1157.8 tok/s | 7460.57 ms = 1098.0 tok/s |
| QSA on (NaN logits) | 2319.05 ms = 1766.2 | 4710.29 ms = 1739.2 |

**Withdrawn:** the 32K 1115 tok/s and 128K 1177.9 tok/s rows in 1.18-1.20 used the same
QSA path and did not verify finite logits. They must not be quoted as PP wins until the NaN
is fixed and the logits check passes. The dense baseline (4K 1157.8, 8K 1098.0, 32K 611) is
the only valid PP evidence right now; the 128K dense row was never run.

The NaN is in the partial-selection regime: 512 rows select all 128 blocks and the logits are
finite, while 4096 rows (512 of 1024 blocks) produce NaN. The most likely path is a row whose
bitmap ends up empty (the radix select sees NaN scores and sets no bit; rows completing a
block have no tail bit), leaving `row_sum = 0` in the sparse attention. That is the next fix;
the 4096-row logit check is its acceptance test.

`qwen4_pp` now refuses to time a prefill whose logits are not finite, so this cannot be
reported as a speedup again.

Follow-up on the QSA NaN: an empty-bitmap guard was added to `qsa_select_rows` (after a
barrier, if a row with `count > 0` still has no bit, take its first `min(count, top)` blocks).
`qwen4_logits batch 4096` with QSA on still returns NaN, so the empty-row hypothesis is
rejected. The NaN is upstream of the mask: the 4096-row indexer scores or the 16-row sparse
tile under partial (non-all-selected) tiles. QSA is back to `false`; the dense 4096 logits are
finite (`220 22.657631`). Next diagnostic: dump the indexer scores and the bitmap for one
4096-row batch, and run the 16-row sparse kernel with a hand-built partial bitmap on the real
q/k/v, to separate the scorer from the attention tile.

QSA NaN localization at 4096 rows (QSA on): the new `qwen4_qsa_debug` probe reads the plan
buffers after a prefill. Results:

```text
blocks=131072 words=4096 scores=524288 finite=524288 nonfinite=0
bitmap rows=128 empty=0 min_bits=512 max_bits=513
merged nonfinite=0 row=0 col=0 head=0
hidden nonfinite=0 row=0 col=0
```

So the indexer scores are finite, the bitmap has 512-513 bits on every row (none empty), the
16-row sparse attention output is finite, and the final multi-stream hidden is finite. The NaN
is downstream of the final hidden: the final mixer or the head GEMV. The empty-bitmap guard was
therefore not the fix (kept as an invariant). Next probe: the final `mixed` buffer and its
magnitudes; the sparse attention may leave a huge but finite hidden that overflows the mixer.
QSA is back to `false`; the dense 4096 logits are finite (`220 22.657631`).

Second QSA probe (same 4096-row prefill, QSA on) read `hidden nonfinite=1 row=0 col=0`,
`mixed nonfinite=1 row=0 col=0`, `logits nonfinite=248320` and an all-zero score row, while
the first probe on the same build had finite hidden and scores around 10. Two different
allocations of the same plan give different results, so the probe is not yet a stable reading:
either the debug reads a plan buffer that the rebuild replaced, or the prefill's plan state
differs between the two runs. QSA is off again; the dense 4096 logits are finite. The next step
must make the probe read the executing plan deterministically (capture after the same
`forward_batch` call) before concluding where the NaN enters; the finite-logit gate stays.

Deterministic QSA probe follow-up: the example now refuses a host fallback (the earlier zeros
and row-0 NaN were uninitialized plan buffers from that fallback). With the fallback excluded,
the 4096-row QSA prefill is finite at every probed stage on some runs (scores, bitmap, merged,
hidden max 73, mixed max 95, logits finite) but **NaN on others**; two consecutive
`qwen4_logits batch 4096` runs read `22.744764` and `22.764353`, and after removing the
empty-bitmap fallback the NaN became deterministic until the bitmap write was made atomic-free.
The atomics were replaced with a single-thread serial bitmap write per row (no device atomics),
but the run-to-run NaN persists. So the remaining race is in the sparse attention tile or the
per-batch buffer reuse, not the select atomics. QSA stays off; the dense 4096 logits are finite
(`220 22.653927`). Static inspection is no longer enough; the next step is a compute-debugger
capture of the sparse kernel's inputs on a NaN run (Xcode GPU capture or a per-tile finite
guard that writes the first offending row/tile).

### 1.23 The 128K dense PP row (2026-12-13, sixth block)

`qwen4_pp <ckpt> 131072 0 prompt=<pinned b128591 corpus>` with QSA off, one pass:
**495.907 s = 264.3 tok/s** at 131,072 prompt tokens (`gpu_bytes=19.40 GB`). This is the
missing 128K row and it decides the route: the dense prefill is 4x slower than splash's 1043.4
at 113,216 tokens and 5.7x below the 1500 target. The dense curve is now complete:

| tokens | dense PP |
|--------|----------|
| 4K | 1140-1158 |
| 8K | 1098 |
| 32K | 611 |
| 128K | 264 |

The quadratic dense attention dominates the long rows (the 4K-to-128K drop is 4.4x while the
GEMM work grows 32x linearly), so the QSA prefill is not optional for the 128K row: it must be
made deterministic and NaN-free, or the 128K objective is unreachable. Dropping the route is
therefore rejected on evidence; the next step is a trustworthy QSA probe.

Run-id probe result: `mark_u32` writes `0x51A7E` into a dedicated buffer at the start of the QSA
branch, in the same encoder as the guard clear. The probe read the magic, so it is reading the
plan the prefill executed and the early steps ran. The guard still reads `0xFFFFFFFF` and
`merged`/`hidden`/logits are uninitialized NaN, so the batch loop's compute steps after the mark
do not write those buffers. The probe is now trustworthy in the sense that it distinguishes an
executed plan from a stale one; the defect is that the QSA compute steps are not executing (or
are encoded into a later command buffer that fails without surfacing). Next: inspect the
`forward_batch` step split/error path for the QSA steps (the attention binds buffer 9 and 8448 B
of threadgroup memory) and assert every encoded command buffer completed. QSA is off; dense
4096 logits are finite.

Guard-identity probe: at plan build `idx_guard=17686`, `idx_run=17687`, pool 18084, guard bytes
all zero and run bytes zero. After the 4096-row prefill the run bytes are `7e 1a 05 00`
(`0x51A7E`, so the mark executed) but the guard's first 16 bytes are all `0xFF`: some step in
the prefill writes `-1` over the guard after the clear. The guard is therefore not being read
from a stale plan, and the QSA NaN is not the select/attention math alone; a write alias or a
kernel that stores `0xFFFFFFFF` lands on the guard buffer. The next step is to find the
`0xFFFFFFFF` writer (grep the shaders for device stores of `0xFFFFFFFF`/`-1u`) and check its
pool index and bind offset against 17686. QSA off; dense 4096 logits finite.

Canary split: with QSA off the 4096-row prefill leaves `idx_guard` at zeros (pre and post
both 16 zero bytes) and the dense logits finite. With QSA on the guard's first 16 bytes become
`0xFF` and `merged`/logits are uninitialized. The writer is therefore in the QSA branch
(mark, clear, score, select, group or the sparse attention), not a shared MoE/router kernel.
The branch's kernels were individually checked: mark writes `0x51A7E` to `idx_run`; the clear
writes zeros; score/select/group write their own buffers; the attention's guard store is a
small `(head, dim, kind)` tuple. None writes `0xFFFFFFFF` to the guard by construction, so the
next step is a stage bisect inside the QSA branch (run the steps up to the clear, then score,
then select, then group, then attention, reading the guard after each) to find where the
binding diverges. QSA off; dense 4096 logits finite.

QSA after the group-mask overflow fix (finite-logit gate active on every pass):

| tokens | QSA fixed | dense | splash |
|--------|-----------|-------|--------|
| 4K | 3710.85 ms = 1103.8 | 3537-3592 = 1140-1158 | n/a |
| 8K | 8069.41 ms = 1015.2 | 7460 = 1098 | 1604.8 |
| 32K | 52,314.62 ms = 626.4 | 53,615 = 611 | 1353.6 |
| 128K | 334.261 s = 392.1 (single pass) | 495.907 s = 264.3 | 1043.4 |

The 128K QSA row is the only win against dense (1.48x) but is 2.66x behind splash; 4K/8K
lose 3-7% and 32K is +2.5%. The earlier QSA 1115/1177.9/1766/1739 rows were the NaN path.
The sparse path is correct (two finite 4096 runs, `qwen4_verify 4096 check` match) but its
16-row/top-512 selection still processes too many tiles at short and mid contexts and the
128K sparse attention is far from splash's efficiency. Next performance work: the union/tile
geometry (splash uses 8-row tiles) or a per-row gather, not more correctness debugging.

128K budget after the QSA fix, from the measured rows:

- 4K dense profile: GEMM 1463 ms + MoE 1326 ms + reduce/aux ~700 ms ~= 3.5 s/chunk.
- 128K = 32 chunks: GEMM/MoE work ~= 112 s.
- 128K dense 495.9 s -> dense attention ~= 384 s.
- 128K QSA 334.3 s -> sparse attention + indexer ~= 222 s.
- splash 128K 126 s (1043.4 tok/s).

A perfect attention still leaves ~112 s of GEMM/MoE, so beating splash at 128K needs the
sparse attention down to roughly 15-40 s (6-14x). The 16-row tile selects ~22% of blocks at
128K and cannot get there. The per-row gather (512 blocks x 4 tokens = 2048 keys per row,
about 14x fewer QK/PV products than the union tile) is the required design; its cost moves to
the K/V gather traffic (2048 x 512 floats per row), which the current KV layout serves
contiguously per selected block.

Next implementation: `qsa_attn_gather_rows` - for each row, walk its bitmap blocks, stage the
selected K/V rows and run the 2048-key attention against the query, then the gate epilogue.
The finite-logit gate (`qwen4_logits batch 4096` twice plus `qwen4_verify 4096 check`) and the
128K `pass` are the acceptance tests.

Per-row gather oracle: `qwen4_qsa::gather_attention(query, k, v, dim, keys)` computes one row's
attention over an explicit absolute-key list in float32 (QK dot, scaled softmax, PV), with the
gate left to the caller. Three unit tests pin a single key returning its value, two-key softmax
weighting, and key-order independence; `cargo test --release -p oxide-engine --lib gather_tests`
passes 3/3. This is the numeric reference the `qsa_attn_gather_rows` Metal kernel will be checked
against before it replaces the 16-row union tile on the 128K row.

Batch tap capture landed: `batch::plan` takes the tapped layer list, allocates a per-slot
`cpad * slots * hidden` buffer and emits `copy_rows` of `mixed` after each tapped layer's
attention hyper rows. `Qwen4Gpu::forward_batch_taps` returns the captured rows per token and
`prefill_taps` routes a tap model through the batch prefill instead of the per-token loop. The
default (no-tap) 4096 logits are unchanged (`220 22.744549`).

DFlash2 on the batch path (`qwen4_dflash2 <4bit> <RadixArk DFlash2> 64`):

```text
dflash2 49.3 tok/s, 45 cycles, 315 drafted, 19 accepted, 45 rejected, 1.42 tok/cycle
greedy head  [271, 4639, 11316, 369, 279, 27502, 13, 1049]
draft head   [271, 4639, 11316, 369, 279, 27502, 13, 1049]
sequences identical: true
```

The per-token tap prefill was the reason the 131K prompt took an hour; the batch path makes the
DFlash2 prefill the 84 s batch prefill. Acceptance is 1.42 tok/cycle (the per-token path read
1.76 on the same 48-token prompt), so the captured taps are close but not identical to the
token-plan taps. Next: stream the taps per chunk to the proposer (the 131K host tap vector is
5.4 GB if fully materialized) and run the real 128K/75K protocol.

### DFlash2 taps and block verify (2026-12-13, digest `1d3502dc7b58c340`)

The tap was wrong and it was the whole acceptance gap. Three defects, all fixed:

1. The capture copied `mixed` (the layer's attention input) instead of the draft's declared
   tensor. splash `runtime/model/Qwen4ExpTarget.cpp` captures a layer's output as the mean of
   its hyper streams, normalized by the **next** layer's mixer norm
   (`addDraftCapture(step, index - 1, b.normalized)`), so `batch::plan` now emits
   `hyper_stream_mean` over `tiles.normed` inside the next layer's attention hyper rows.
2. The capture kernel's parameter block was one `u32` where the kernel reads three
   (hidden, copies, rows), so every tap row was zero. That is why earlier tap A/B runs were
   insensitive to the tap layers.
3. `Dflash2Proposer::observe_taps` dropped the last tap row, a rule that fits `run` (the anchor
   is the last tapped token) but not `run_block` (the anchor is the freshly sampled pending
   token). `run_block` also never fed verified rows back, so the draft's context had a one-row
   hole and stopped at the prompt end. It now reads `forward_verify_taps` and appends the
   accepted prefix each cycle.

Position-by-position probe (`qwen4_draft_probe`, 64-token prose prompt), draft top-1 agreement
with the target:

```text
taps [19, 23, 27, 31, 35]  top1 25/64 = 0.391, in path 28/64 = 0.438
taps [20, 24, 28, 32, 36]  top1 27/64 = 0.422, in path 30/64 = 0.469
```

Both slots are close, so the checkpoint's tap semantics are covered by either; the plan keeps
the declared ids.

Block verify (`qwen4_spec ... <gen> <block> draft=<dir>`), exact greedy match is asserted in the
example (`greedy_match=true` in every row):

| prompt | block | cycles | drafted | accepted | tok/cycle | tps | decode s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4,160 (pattern) | 7 | 9 | 63 | 55 | 7.00 | 53.2 | 1.204 |
| 32,832 corpus | 7 | 20 | 119 | 47 | 2.82 | 11.4 | 5.625 |
| 32,832 corpus | 31 | 19 | 112 | 48 | 3.06 | 10.1 | 6.313 |
| 131,136 corpus | 7 | 24 | 161 | 105 | 4.91 | 11.3 | 11.355 |

Ratio column: pattern 0.87, 32K 0.39, 128K 0.65. This is the first real 128K-corpus acceptance
measurement: 4.91 tokens per verify step, in line with the checkpoint card (coding AL 3.88-3.94
at 4K output, 4.93 HumanEval greedy).

The rate is unchanged because one verify step costs what 4.9 plain decodes cost. Measured cycle
cost: 88.7 ms at 4K, 250 ms at 32K, 437 ms at 128K. Plain decode is 12.3 ms/token at 4K and
88.5 ms/token at 128K, so the 8-row step is running at roughly one decode row per row, not one
weight pass for eight rows. Segment tests:

- verify block 7 vs 31 at 32K: 5.625 s vs 6.313 s. Twenty-four extra verify rows cost 12%, so
  the step is **not** attention-bound at 32K.
- `cargo xtask bench matrix` 4-bit GEMM at batch 32: 6.1 GB/s, 698.9 GFLOP/s, "simdgroup
  fallback"; 8-bit 11.6 GB/s.
- Raising `SMALL_BATCH` to 7 so the 8-row verify takes the M=64 MPP tile was neutral (4K 53.2
  vs 55.5 tps; 32K 11.4 vs 11.1) and was reverted.

The fixed cost is the MoE gather's per-expert row padding: `moe_pad(8)` pads every touched expert
to 16 rows, and a verify step touches up to 64 experts instead of 8, so it pays 8x the padded
expert rows of a decode for 8x the useful tokens. The context-dependent term is the QSA index
scan plus the 16-row union tile, which is ~12% of all 128-key tiles for 16 rows, not the 1.5% a
per-row gather would read. Both are kernel work, not driver work.

The draft itself is not the cost: `qwen4_draft_probe` (proposal plus one target forward per
step) times the draft at **8.88 ms/step** including its block and selector, against a 4K verify
step of 88.7 ms. The probe's target leg reads 59 ms because `prefill_taps` rebuilds a one-row
batch plan every call; the verify loop's warm 8-row plan is the 88.7 ms figure.

For reference, plain decode at 4K is 81 tok/s (12.3 ms/token) on the same build, so the fixed
per-token cost is already below splash's 4K rate before any speculation. The 55 GB/s effective
weight rate is the same small-batch GEMM/MoE-pad problem in the single-row plan.

Gates on the touched path: `qwen4_logits batch 4096` twice reads `220 22.744549` / `198
14.273636` (identical), `qwen4_verify 4096 200 30 check` reads `last_token=77 match=true`,
`cargo clippy -p oxide-engine --all-targets -D warnings` clean, `cargo xtask ci` exit 0.

### Per-row QSA gather (2026-12-13, digest `88a74330f389126e`)

`qsa_attn_gather_rows` replaces the 16-row union tile for chunks of 64 rows or fewer and keeps
the tile for prefill. The kernel compacts a row's selected blocks in bitmap order (no atomics, a
threadgroup prefix over 256 word ranges), then runs QK, softmax and PV over the row's 2048 keys
with 256 threads, one threadgroup per (row, head). Prior attempts failed on three defects, all
found and fixed:

1. The warp collectives sat inside `if (lane == 0)`, so `simd_max`/`simd_sum` only saw lane 0.
   They now run on every lane and only the store is lane 0's.
2. The bitmap row is batch-local while `lengths`, `q`, `gate` and the output are chunk-local;
   the kernel used one index for both.
3. `red[0]` was rewritten by the sum phase before every thread had read the max; a barrier now
   separates them.

Audit against the tile on identical inputs (`qwen4_gather_audit`, which runs both into separate
buffers when `QSA_GATHER_AUDIT` is on):

| rows | batch plan worst | verify plan worst |
|---:|---:|---:|
| 1,024 | 2.3e-6 | 1.1e-6 |
| 2,048 | 3.2e-6 | 2.7e-6 |
| 4,096 | 5.0e-6 | 1.9e-6 |
| 8,192 | 6.0e-6 | 2.5e-6 |
| 16,384 | 4.3e-6 | 1.9e-6 |
| 32,768 | 4.8e-6 | 1.7e-6 |

Two processes read identical logits through the gather (`220 22.858662`, `198 14.373174`), so
the deterministic compaction holds. With the tile back on for wide chunks the 4096 gate returns
the original `220 22.744549` / `198 14.273636` twice, and `qwen4_verify 4096 200 30 check` reads
`last_token=77 match=true`.

End to end (`qwen4_spec ... draft=<DFlash2>`, greedy-exact in every row):

| prompt | block | tok/cycle | tps | decode s | step ms |
|---|---:|---:|---:|---:|---:|
| 4,160 pattern | 7 | 7.00 | 41.8 | 1.531 | 170 |
| 32,832 corpus | 7 | 2.82 | 11.9 | 5.385 | 237 |
| 131,136 corpus | 7 | 4.67 | 13.7 | 9.358 | 347 |

The same 32K prompt on the tile-only build reads 3.06 tok/cycle at 9.8 tps (6.514 s), so the
gather buys 21% at 32K and 21% at 128K (tile 437 ms/step, gather 347 ms/step). The 128K token
stream is identical to the tile build (`last_token=285`).

`qwen4_verify_profile` at 32K with the tile showed the step split: qsa attention 100.0 ms of
157 ms, MoE gather 35.1, small GEMM 13.2 + reduce 4.0, router 7.9, head 5.6. With the gather the
attention term collapses and the remaining step is MoE-pad and narrow-GEMM bound.

Small-batch split-K was tried and rejected: `gemm8_split` with 4-16 slices cut the GEMM profile
row from 41.2 to 13.0 ms but changed verify logits from ~24 to ~11 and dropped 32K acceptance
from 2.82 to 0.73 without moving the 128K step, so the dispatch is back to unsplit `gemm8`.

The block-verify step now splits in half: `qwen4_spec` reports `split draft=0ms verify=2799ms
other=2744ms` at 32K, so the verify pass is 123 ms/cycle and the same again goes to proposal,
tap append and the rewind plus kept-prefill that a partial accept needs.

### Spec cycle split and the kept replay (2026-12-13, digest `88a74330f389126e`)

`SpecStats` now records `replay_ns` and `run_block` times its proposal, so a cycle reports all
three legs. At 32,832 prompt tokens and block 7:

```text
block verify prompt=32832 tokens=64 seconds=56.642 decode_seconds=5.482 tps=11.7
acceptance per_cycle=2.82 drafted=119 accepted=47 rejected=16 bonus=1 ratio=0.39
split draft=299ms verify=2743ms replay=2409ms other=31ms
greedy_match=true
```

So the forward is 50% of the decode and the **rewind plus kept-prefill is 44%** (2,409 ms over
16 rejects = 150 ms each).

`qwen4_replay_cost` prices that replay at 4,096 prompt tokens:

```text
prefill 4096 rows in 6.39s
kept 4 rows 124.4ms / 107.4ms      kept 3 rows 112.9 / 103.4
kept 1 rows 105.8ms /  96.5ms      kept 7 rows 129.3 / 118.5
```

Warm versus cold differs by ~15 ms, so caching a plan per kept length would recover only 15%;
the pass itself is ~96 ms even for one row. Per-name filtering of a one-row batch pass:

```text
profile gemm_q4_row8 75.2ms count=474     profile router_rows 7.8ms count=40
profile moe_gather_q4_16 7.6ms count=120  (every other knee at 0.4-1.1 ms)
```

474 dispatches at 75 ms is 6.6 GB/s effective, versus 352 GB/s for the `gemv_q4` microbench and
the 12.3 ms the dedicated per-token decode plan takes for the same row. The small-batch GEMM is
threadgroup starved: `ld/128` tiles with `batch/8 = 1`, so 8-32 threadgroups for the whole GPU.

Small-batch split-K was retried with the packing fixed (`count = batch*ld`) and profiled at
41.2 -> 13.0 ms for the GEMM row, but it is not shippable:

- standalone probe of `gemm_q4_row8` + `gemm_q4_reduce` at the engine shape (8192x2048, batch 8,
  slices 2/4/8) matches the unsplit run to 6e-3 on values of 2,100 (3e-6 relative), so the kernel
  and span arithmetic are right in isolation;
- in the engine the same dispatch changes verify logits from `23.870663` to `12.429391` and is
  **nondeterministic**: two runs of one binary read `10.293436` then `12.768538` for the same row.

That is a partial-buffer hazard rather than arithmetic; the dispatch stays off until the write
and reduce are proven ordered. `qwen4_verify_logits` is the gate used for the check (it prints
the top three logits of a verify chunk, so a build can be compared to the last good values).

Current measured rates are unchanged from the gather entry: 41.8 tps at 4K, 11.9 at 32K, 13.7 at
128K, all greedy-exact. `cargo xtask ci` exit 0, digest `88a74330f389126e`.

### Small-batch split-K fixed (2026-12-14, digest `88a74330f389126e` + Rust)

The earlier "split-K is nondeterministic" note was a measurement error: the A/B compared runs with
different verify row counts, and the real defect was in the partial layout. `gemm_q4_row8` always
stores a whole 8-row tile, so packing slice partials at `batch * ld` let a batch of 1-7 rows write
its zero rows into the next slice's first rows. Two changes fix it:

- slices now pack at `round8(batch) * ld`, so a tile never crosses a slice boundary;
- `gemm_q4_reduce_rows` takes `[slices, rows, ld, stride]` and walks rows inside each slice,
  instead of the flat `[slices, count]` reduce.

A/B on the same row count, `qwen4_verify_logits 4096`:

| plan rows | split off | split on | determinism |
|---:|---:|---:|---|
| 8 | 23.830879 | 23.831512 | identical across two runs each |
| 4 | 23.871941 | 23.871941 | identical |

The 6e-4 gap at 8 rows is summation order, not a different function. Scope: split-K is only a win
when the row tile is under-filled. Profile at 4,096 prompt tokens:

```text
verify (8 rows): gemm_q4_row8 41.2 -> 53.2 ms with split   (slower)
replay (1 row):  gemm_q4_row8 75.2 -> 57.7 ms with split   (reduce 2.0 ms)
```

So the dispatch is gated to `batch < 8`. Block verify at 32,832 prompt tokens then reads:

```text
block verify prompt=32832 tokens=64 decode_seconds=5.245 tps=12.2
acceptance per_cycle=2.82 drafted=119 accepted=47 rejected=16 bonus=1 ratio=0.39
split draft=289ms verify=2827ms replay=2097ms other=32ms
greedy_match=true
```

Replay 2,409 -> 2,097 ms, decode 5.482 -> 5.245 s, acceptance unchanged, tokens identical.
`SMALL_BATCH` is back to 64 (the earlier M=64 threshold experiment left it at 7).

### 8-row expert tile (2026-12-14, digest `1628c0f2ead297d8`)

`moe_gather_q4_16` became `moe_gather_tile<kM>`, instantiated as `moe_gather_q4_16` and
`moe_gather_q4_8`; a plan with 8 rows or fewer takes the 8-row tile, so the four parallel
kernels keep their declarations and only the tile height changes (`zstride`, `valid`, the
activation slice, the MMA fragment count and the store). The 8-row verify profiles:

```text
moe_gather_q4_16 33.8 ms (120 dispatches, 4096 prompt)
moe_gather_q4_8  26.3 / 25.2 ms (two runs, same prompt)
```

Block verify on the same builds (greedy-exact in every row):

| prompt | tok/cycle | tps | decode s | verify ms | replay ms |
|---|---:|---:|---:|---:|---:|
| 4,160 pattern | 7.00 | 45.9 | 1.395 | 1,136 | 97 |
| 32,832 corpus | 2.82 | 12.6 | 5.085 | 2,726 | 2,030 |
| 131,136 corpus | 4.62 | 13.9 | 9.227 | 4,020 | 4,736 |

4K decode 1.531 -> 1.395 s and 32K 5.245 -> 5.085 s against the M=16 tile; the 128K build reads
13.9 tps (previous build 13.7) with `last_token=285`, the same stream.

Gates: `qwen4_verify_logits 4096 8` = `23.831339` twice (M=16 build: `23.831512`, ordering only),
`qwen4_logits batch 4096` = `220 22.744549` / `198 14.273636`, `qwen4_verify 4096 200 30 check` =
`match=true` (that path keeps the 16-row tile), spec `greedy_match=true` at all three prompts,
clippy `-D warnings` clean, `cargo xtask ci` exit 0.

### Where the 128K cycle now goes

```text
split draft=422ms verify=4020ms replay=4736ms other=50ms
```

The replay is now the largest leg at 128K (51%). A replay prefill has 1-8 rows, and `plan_attn`
only takes the QSA indexer when `rows >= 8`, so those rows run dense attention over the whole
context: about two thirds of the replay. Enabling QSA there needs absolute-block indexing first,
because a chunk that starts mid-block (a replay of 1-3 rows after a partial accept) would pool
its indexer keys into the wrong block; the current `qsa_pool_keys` counts blocks from the chunk
start. That is the next workstream, and it also covers single-token decode, which pays the same
dense 86 ms/token at 128K (measured `plain decode 128 tokens at 86.98ms each = 11.5 tok/s`).

### Absolute-block QSA pooling and sparse replay (2026-12-15, digest `1ca8251dd576ad34`)

`qsa_pool_keys` now pools **absolute** blocks. Before, a chunk wrote its block keys at
`positions[0] / ratio + block` while pooling tokens from the chunk start, so any chunk that began
mid-block (every replay, and therefore every verify after a partial accept) wrote the wrong
block keys: a replay of a few rows overwrote the sequence's first blocks with recent tokens.

The rewrite:
- blocks are addressed by absolute id; `b0 = first / ratio`, `b_end = (first + rows) / ratio`;
- a block whose earlier tokens came from the previous chunk reads them from a new per-layer
  `qsa_open` ring, `ratio - 1` slots keyed by `position % ratio`;
- the RoPE angle uses the block's first position (`b * ratio`), not the chunk's;
- the ring joins the recurrent snapshot/restore set, so a rollback after a rejected draft
  restores it with the conv/GDN state.

Grid is `rows.div_ceil(ratio) + 1` groups, computed from the plan's row count, so any row count
pools correctly at run time.

Aligned chunks are unchanged, element for element:

```text
qwen4_verify_logits 4096 8  -> 23.831339 (twice)
qwen4_logits batch 4096     -> 220 22.744549 / 198 14.273636
qwen4_verify ... 30 check   -> match=true
```

With pooling correct the QSA gate widened from `rows >= 8` to `rows >= 1`, so a replayed row
sees the same selection as a verified one instead of dense attention over the whole context. All
three prompts stay greedy-exact:

| prompt | tok/cycle | tps before -> after | decode s | verify ms | replay ms |
|---|---:|---:|---:|---:|---:|
| 4,160 pattern | 7.00 | 45.9 -> 46.5 | 1.388 | 1,117 | 107 |
| 32,832 corpus | 2.82 | 12.6 -> 14.3 | 4.476 | 2,518 | 1,629 |
| 131,136 corpus | 4.62 | 13.9 -> 19.5 | 6.569 | 4,035 | 2,068 |

128K decode 9.227 -> 6.569 s, replay 4,736 -> 2,068 ms, `last_token=285` unchanged. Acceptance is
unchanged (2.82 and 4.62), so the gain is rate, not quality; the pooling fix is what makes the
sparse replay expressible at all.

The verify leg is now 61% of the 128K decode. Single-token decode still reads the dense steps
plan (`plain decode 128 tokens at 87.49ms each = 11.4 tok/s`), which is the next target.

## 2. Current acceptance protocol

This section is the binding protocol for the gates in section 3. It supersedes the earlier harness
description that gated PP at 4,096 tokens and ran TG past 206,072 positions.

### 2.1 Workload identity

| Item | Required value |
|---|---|
| Artifact | upstream `mlx-community/Qwen4-35B-A3B-4bit`, read directly |
| Revision | `8f55c0174eea7d6ee46ccaefdc1b59b219800209` |
| Quantization | affine 4-bit, group 64, original codes/scales/biases |
| Tokenizer | from the same revision directory |
| Prompt | pinned coding/repository corpus, at least 131,072 tokens, no cycling for the gate row |
| PP length | exactly 131,072 tokens |
| TG length | at least 16,384 generated tokens or 60 s, whichever is longer |
| KV window | explicit, at least 147,456 positions; `ctx=262144` is the shape the 1.19 run used |
| Sequence count | 1 |
| Sampling | greedy, exact target argmax |

The corpus in section 1.5 is 4,096 tokens after encode and is cycled to reach 128K rows. That is
recorded as shape evidence only. A gate row needs a corpus that encodes past 131,072 tokens.

### 2.2 Cache state and warm-up

- Primary PP must process the prompt; a prefix-cache or KV reuse hit is not prompt processing.
- Report cold and warm PP separately. Cold means a fresh process with expert weights not yet in the
  page cache; warm means the same process after at least one discarded pass.
- Warm-up passes are timed and reported, and are never included in steady-state tok/s.
- Record whether the checkpoint shards were in the page cache at process start.

### 2.3 Repetitions and statistics

- At least three paired runs against Splash, interleaved ABBA or randomized.
- Report every run, the median, and the spread (min/max or p10/p90).
- Report the rolling 10-second decode-rate series for TG, its p10, and the first and last 60-second
  means.
- A run may be excluded only with a documented cause (crash, refusal, wrong artifact hash), and the
  exclusion is recorded.

### 2.4 Engine phases to report separately

1. process startup;
2. model read/load;
3. runtime preparation and layout build;
4. pipeline compilation;
5. warm-up;
6. steady-state PP at 131,072 tokens;
7. TTFT;
8. steady-state TG;
9. correctness and floor results;
10. microbenchmarks and per-kernel profiles.

Splash's one-time preparation is reported as an operational metric and never charged to steady
state. A cold Oxide run is never compared against a warm Splash run.

### 2.5 Metadata required in every record

- repository commit, dirty-tree state, binary sha256, metallib digest and shader count;
- artifact repository, revision, artifact type, per-shard hashes, tokenizer revision;
- device identifier, GPU core count as reported by the hardware, unified memory, macOS build, Xcode
  and Rust toolchain, power mode;
- corpus recipe, bytes, sha256 and exact token count, plus the generated token count and final
  absolute position;
- PP, TTFT and TG boundaries;
- cache state, warm-up policy, residency/streaming mode;
- KV and recurrent precision, QSA configuration, proposer/verifier settings, acceptance statistics;
- memory pressure, thermal state, run order and any throttling;
- raw timing series per run.

Do not commit private repositories or user code. The fixture must be redistributable or locally
provisioned with a stable hash and setup instructions.

### 2.6 Commands

Existing entry points (these are smoke and profiling tools, not the gate harness):

```bash
# Resident prefill plus greedy decode at a fixed row count.
cargo run --release -p oxide-engine --example qwen4_pp -- <CKPT> 131072 0 pass

# Same, on a text file, with an explicit KV window.
cargo run --release -p oxide-engine --example qwen4_pp -- <CKPT> 131072 0 pass prompt=coding.txt ctx=131072

# Per-kernel profile of one warm pass.
cargo run --release -p oxide-engine --example qwen4_pp -- <CKPT> 131072 0 profile prompt=coding.txt

# Block verify against sequential greedy.
cargo run --release -p oxide-engine --example qwen4_verify -- <CKPT> 131072 200 30 check

# Production speculative cycle (SpecDecoder) on the corpus tail, explicit KV window.
cargo run --release -p oxide-engine --example qwen4_spec -- <CKPT> 131072 1 2000 30 prompt=coding.txt ctx=262144 check

# Same, with the DFlash2 draft instead of the ngram proposer.
cargo run --release -p oxide-engine --example qwen4_spec -- <CKPT> 131072 1 2000 30 prompt=coding.txt ctx=262144 draft=<DFLASH2_DIR> check

# Target Q4 floor (needs the real checkpoint and a Metal machine).
cargo test --release -p oxide-engine --test qwen4_floor -- --ignored --nocapture

# Quality and manifest checks.
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo xtask ci
```

The gate harness does not exist yet. When it does, its exact spelling goes here; the required shape
is a single command that runs both engines in ABBA order on one artifact path and writes raw JSON.
Do not add an ambient environment-variable mode.

### 2.7 Required `tests/bench/1.0.6.json` changes

The existing file stays as recorded. New gate rows are appended, not substituted, and must add:

```json
{
  "protocol": "2026-12-14-131072",
  "artifact": {
    "repo": "mlx-community/Qwen4-35B-A3B-4bit",
    "revision": "8f55c0174eea7d6ee46ccaefdc1b59b219800209",
    "shards": [{"name": "<file>", "sha256": "<hash>"}]
  },
  "phases": {
    "startup_s": null,
    "load_s": null,
    "prepare_s": null,
    "pipeline_compile_s": null,
    "warmup_s": null
  },
  "pp": {"prompt_tokens": 131072, "runs": [], "median_tps": null, "gate_tps": 1501},
  "tg": {
    "continuation_from_pp": true,
    "generated_tokens": null,
    "final_position": null,
    "runs": [],
    "median_tps": null,
    "rolling_10s_p10_tps": null,
    "gate_tps": 251
  },
  "splash": {
    "same_artifact": null,
    "interleave": "ABBA",
    "pp_runs": [],
    "tg_runs": [],
    "artifact_revision": "<revision>"
  }
}
```

`null` marks "not measured". Do not commit the sketch above as if it were data.

## 3. Gate status

| ID | Metric | Required result | Status |
|---|---|---|---|
| G-01 | PP at exactly 131,072 uncached tokens | median >1,500 tok/s | `[ ]` not measured under this protocol. Best recorded: 392.1 tok/s at 128K sparse, 264.3 dense |
| G-02 | PP vs Splash | Oxide ahead on the same artifact, revision and prompt | `[ ]` not measured. The 1043.4 tok/s Splash row is a different artifact and prompt length |
| G-03 | Sustained TG after that prompt | median >250 tok/s, one sequence | `[ ]` not measured. Best recorded block-verify row: 19.5 tok/s at 131,136 tokens |
| G-04 | TG p10 of rolling 10 s windows | >250 tok/s | `[ ]` not measured |
| G-05 | TG vs Splash | Oxide ahead on the same state | `[ ]` not measured |
| G-06 | Greedy exactness | token-identical to sequential Q4 greedy on the correctness corpus | `[~]` exact on 4,160 / 32,832 / 131,136 prompts; long sustained corpus still open |
| G-07 | Q4 floor | thresholds in 1.4 unchanged | `[x]` mean KL `5.296e-11`, p99 `3.861e-10`, top-1 1.000000, 0 flips (bench 1.0.6) |
| G-08 | QSA floor | independent reference plus long-context floor | `[ ]` `qsa_floor_passed` is false in the committed bench record |
| G-09 | Rollback correctness | state, PLE and QSA ring restored, stale KV invisible | `[~]` device snapshots exist; full accept-length matrix open |
| G-10 | Memory ledger | closes within 2%, no uncharged scratch | `[~]` batch scratch still untracked (T04.7) |
| G-11 | Paired harness | startup, load, prepare, compile, warm-up reported per engine | `[ ]` does not exist (T00.1) |
| G-12 | CI | `cargo xtask ci` green, digests current | `[ ]` to run on the release candidate |

A benchmark can be valid and still miss. Record the value, keep the gate open, and do not redefine
the threshold afterwards.

## 4. Release decision

1. Run correctness tests and floors first; a performance run on an inexact path is not evidence.
2. Confirm the artifact directory and revision hash match the gate identity in 2.1.
3. Run PP and TG on the same release candidate commit, with the same binary and metallib.
4. Run the paired Splash comparison and record all phases.
5. Review the raw data, diff, memory ledger and thermal trace.
6. Close a task or gate only with evidence, then update the index and changelog.
7. If a gate misses, record the miss and do not tag.
