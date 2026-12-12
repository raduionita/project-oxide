# 1.0.6 - Qwen4-35B-A3B 4bit: batched prefill, grouped MoE

**Status:** in progress | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Result: PP missed, TG met by block verify

PP 519 to 598 tok/s on the keeper, 52 to 60% of the 1000 floor and 26 to 30% of the 2000 target. Plain decode is 98 tok/s, 49% of the gate; block verify reaches 210 to 285 tok/s at depth 30 to 126 with acceptance 1.00.

Numbers from the release binary, `qwen4_pp <ckpt> <prompt> 32`, back to back on a warm machine:
- 1.0.5 baseline: PP 83.8 tok/s (512 tokens, 6.106 s), TG 93.0 tok/s.
- batched, 512-row chunk: PP 473.2 to 496.8 tok/s (1.082 to 1.189 s), TG 91.2 to 94.3.
- batched, 1024-row chunk: PP 518.9 and 597.5 tok/s (1.973 and 1.714 s), TG 90.7 and 89.8, same last token 220 both runs.
- batched, 2048-row chunk: PP 552.0 tok/s (3.710 s), TG 71.1. 1024 is the keeper: 2048 buys 2% for twice the scratch.

## Where the decode step goes (GPU ms, one token)

Measured with one step per command buffer, so small kernels pay their launch tax twice:
`q4_gemv` 1.972 (41 calls, `lm_head` alone is about 0.73), `q4_gemv_batch` 1.908,
`q4_moe_gateup_act` 1.705, `q4_moe_down` 1.359, `q4_rmsnorm` 0.989 (81),
`q4_hyper_down` 0.909, `q4_hyper_up_mix` 0.836 (81), `q4_gdn_conv_norm` 0.568,
`q4_router_gemv` 0.411, `q4_gdn_delta` 0.404, `q4_gated_norm` 0.131, `q4_attn_qkv` 0.067,
`q4_attn_decode` 0.070, PLE 0.022. Those numbers predate the last three kernel fixes;
the current step is 0.22 ms of encode and 9.11 ms of GPU wait over the same 557
dispatches, 93.0 to 98 tok/s.

## Where the 512-row chunk time went (GPU ms, 40 layers)

Measured with per-block command-buffer marks before the marks were removed: branch 361.5, gate 137.9, up 135.3, hyper 197.4, down 99.3, shared 40.2, router 19.0, ple 10.1, reduce 8.6, head 3.2, act 1.9, sort 1.1. Total 1015 ms, about 3.4 TFLOP/s. After split-K, pad-64 MoE and row-batched attention the same chunk runs at 1.08 to 1.19 s wall, 473 to 497 tok/s.

## Where the verify pass went (GPU ms, one block, 512-token prompt)

Before the small-batch tiles a five-row pass cost 167.8 ms and ran at 29.5 tok/s: `gemm_q4_simd` 98.1, `moe_gather_q4` 57.2, `router_rows` 6.9, `head_rows` 4.5. The 128-row M tile and the 64-row expert pad did the work of a full chunk for five rows.
After the tiles the same pass is 81 to 85 ms, and the cost grows sublinearly while accepted tokens grow linearly:

| depth | rows | ms per pass | tok/s |
|-------|------|-------------|-------|
| 2 | 3 | 81.2 | 48.4 |
| 4 | 5 | 87.9 | 66.6 |
| 8 | 9 | 95.6 | 100.8 |
| 16 | 17 | 115.2 | 148.6 |
| 24 | 25 | 130.4 | 185.1 |
| 30 | 32 | 141.2 | 210.1 |
| 60 | 61 | 257.2 | 222.3 |
| 126 | 129 | 405.1 | 285.0 |

Depth 30 is the last block that keeps 16-row expert pads; 33 rows cross into the 128-row GEMM path and drop to 131 tok/s, which is why the table jumps. Rows 3 to 17 were measured before `head_rows8`, so they are 4 to 5 ms pessimistic.

## Where the prefill chunk goes (GPU ms, one warm chunk)

A warm 512-row chunk costs 763 ms (671 tok/s) and a warm 1024-row chunk 1334 ms (767 tok/s); the 461 to 598 figures in the table above are cold passes. Two kernels own three quarters of the chunk:

| kernel | 512 rows | 1024 rows | note |
|--------|----------|-----------|------|
| `gemm_q4_simd_m64` | 317 | 519 | dense weights, fp16 matrix units, 6.4 to 6.6 TFLOP/s |
| `moe_gather_q4_n128` | 291 | 490 | gathered experts, 512 rows makes all 256 active |
| `q4_gdn_scan` | 49 | 99 | recurrent scan |
| `moe_reduce` | 35 | 71 | slot reduce |
| `q4_attn_decode_rows` | 21 | 42 | 10 layers |
| `router_rows` | 20 | 39 | 256x2048 fp32 rows |
| rest | 4 to 9 each | | |

Dense GEMMs also take a split-K pass now: `gemm_n` counts output tiles and doubles the slice count until the grid reaches 128 threadgroups or the split scratch runs out of rows (`ld * slices <= 10240`), which is a 2.4% chunk win at 512 rows (730 to 713 ms, three runs each, tight spread) and inside the noise band at 1024 rows (1343 against 1355); the reason the gain is small is that only the 512-column and 256-column outputs are short of tiles, and the wide ones already launch 256 to 1024 threadgroups.

A three-stage pipeline on the dense tile was built and lost: `gemm_q4_m64n128_p3` rotates three 8-wide K stages and prefetches two ahead of the multiply, which read 662.8 to 664.6 ms at 512 rows against 648.5 to 649.8 for the two-stage kernel and 1279.8 to 1282.5 against 1260.3 to 1263.7 at 1024 rows, so the bands do not overlap and it is 1.5 to 2.2% worse. Halving the K step halves the math per stage while adding a barrier per stage, so the deeper queue pays twice the barrier rate for the same work; the kernel and its flag were deleted. That leaves the two-stage 64x128 tile as the shape to beat, and it is also what the per-stage barrier count says is the real limit.

With the dense GEMM at 238 ms the MoE gather is the biggest single cost, and `q4_gdn_scan` is next at 49. The gather is not activation bound: a 256-column variant that halved the activation re-reads read 723 to 725 ms per 512-row chunk against 649 to 652 and was deleted, because widening the tile also halves the threadgroups and the math per stage. What it does report is 56 GB/s of expert weights against 6.9 TFLOP/s of padded math, which is the same quarter-of-peak ceiling the dense kernel sits at, so the two kernels are limited by the same thing: per-stage barriers and one MMA issue stream per warp. The gather then got the same treatment as the dense tile but in the other direction: `moe_gather_q4_m32` halves the group pad to 32 rows for chunks up to 512 rows, on 128 threads and 4 warps of 32x32, which takes the 512-row chunk from 666.7-668.7 to 648.6-651.7 ms. At 1024 rows the average group is already 32 rows deep, so halving the pad only costs occupancy and the wide path keeps the 64-row tile on 256 threads. Two K stages in flight also lost there (670.7-673.5 at 512 rows against 648.6-651.7) because the gather is bound by the staged weight traffic, not by the unpack latency, so it stays single-buffered at `kstep = 32` with one 16-byte load per row.

The MoE gather now stages each 32-wide weight slice as one 16-byte load per row instead of four scalar word loads, which is what took it from 311 to 291 ms at 512 rows and 563 to 490 ms at 1024 rows; the 128-wide tile alone bought 2%, and doubling the group pad down to 16 rows lost 30% because the stage then carries four times less math for the same loads. Halving the dense GEMM row tile to 64 to double its grid came out within noise (724 against 763 ms at 512 rows, 1347 against 1364 at 1024) and was reverted.

The batch GEMM is already half-precision (`simdgroup_half8x8` with fp32 accumulators, 128x64 tiles), so converting it to fp16 MMA is not the lever. Double buffering the K stage (two 16-wide stages, same 12.4 KB of threadgroup memory) took the chunk from 774 to 754 ms and left the logits bit-identical; padding the weight tile to a 16-byte row stride made it worse (798 ms) and was reverted. At 6.5 TFLOP/s the dense kernel sits at 24% of the fp16 matrix peak, so the remaining gap is tile shape and per-stage issue rate, not precision.

## Long-context prefill after the four-row attention kernel

At 32k context the chunk profile is not about weights any more: of a 232.12 s pass,
`q4_attn_decode_rows` took 194.16 s (83.6%), against 14.03 s for `moe_gather_q4_n128`,
13.46 s for `gemm_q4_m64n128_k32d` and 3.26 s for `q4_gdn_scan`. Attention is the only
context-scaling term, so the kernel now runs four rows per threadgroup (grid
`[rows.div_ceil(4), heads]`, the row count in `p[7]`) and loads each key and value row once
per position as two `float4`, which lets four queries share one read. Each row keeps the
position stride of 8 and the reference dot and merge order.

| arm (512 rows) | 8192 ctx | 32768 ctx | output vs old kernel |
|----------------|----------|-----------|----------------------|
| old `q4_attn_decode_rows` | 65.8-68.2 ms | 836.4-869.9 ms | reference |
| loads vectorized only | 66.4-92.0 | 843-878 | bitwise equal, no win |
| two positions in flight | 58.2-58.8 | 557-601 | `diff worst 4.4e-8` |
| four rows per group | 34.4-54.8 | 215-240 | `diff worst 1.5e-10` |

That moves the whole curve. `qwen4_pp <ckpt> <len> 8` on the release binary read
4096/8192/16384/32768 tokens at 675.6/591.7/425.5/216.8 tok/s (6.063/13.844/38.509/151.160 s);
the kernel before it measured 638.1/527.4/282.3/103.6 on the same command, so the gain grows
with context: 6% at 4k, 12% at 8k, 51% at 16k, 109% at 32k.

Two things had to be measured rather than assumed. Keeping the query in a register array
(`float q[4][8]`) before the scan silently changed results once a warp covered two positions,
and reading it through a device pointer per row fixed it. The value operand is the sensitive
one: hoisting it into registers lets MSL pick a different FMA contraction for
`acc = acc*correction + weight*v`, which is exactly 1 ulp (`diff 342 worst 9.313e-10` at 9
positions, 1.49 M elements at 512 rows). `#pragma clang fp contract(off)` made it 2 ulp, and
reading values through the device pointer keeps bit equality but re-issues four loads per
position, which ran 531.85 ms at 32k and 111.43 ms at 8k, slower than the kernel it replaces
below ~24k, so it was not kept.

The visible cost is that prefill logits move: `qwen4_logits batch 16` now prints
`220 14.831436` where it printed `220 14.923889`, same top-1, and `batch 512` keeps `220` on
top with the value 20.43 to 20.55. That is 1 ulp of attention output turned into a few percent
after 40 layers of discrete routing, not a logic difference. `qwen4_verify 512 200 30 check`
still matches over 224 tokens (tps 216.7) and spec acceptance is 252/252, so no generated
token changes. The floor cannot arbitrate this: `tests/floors/qwen4-35b-a3b.json` is measured
through `model.forward` one token at a time, so it never dispatches more than one attention
row and is byte-identical for both arms. A batched prefill floor, which needs a batched CPU
reference arm, is still open.

## Exit gates

- [ ] PP >= 1000 tok/s on a 512-token prompt: measured 473 to 497 at 512 rows, 519 to 598 at 1024 rows; long context 675.6 at 4096, 591.7 at 8192, 425.5 at 16384, 216.8 at 32768
- [ ] PP >= 2000 tok/s: needs 91% of the measured 13.48 TFLOP/s pipe, not reachable
- [ ] TG >= 200 tok/s plain decode: measured 95.8 to 100.4, kernel-time bound at 1.89 GB per token, 185 tok/s even at the 350 GB/s microbench rate
- [x] TG >= 200 tok/s block verify: measured 210.1 at depth 30, 222.3 at 60 and 285.0 at 126 on the keeper prompt, exact match to sequential greedy, draft acceptance 1.00 on the repeating prompt
- [ ] The same at realistic acceptance: at depth 30 the gate needs 91% acceptance, at depth 126 it needs 65%
- [ ] Block verify output identical to sequential verification over 200 cycles, zero top-1 flips
- [ ] Rollback under 0.5 ms per cycle and block verify strictly cheaper than sequential forwards at the measured AL
- [x] `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo xtask ci` green at digest ed2c865464d423f6 (20 shaders, 473427-byte metallib)
