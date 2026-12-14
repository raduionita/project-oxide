# Changelog

All notable changes to Oxide are recorded here. The format is intentionally plain: each entry says what changed and, where a gate exists, the measurement that passed it.

## 1.0.6 - 2026-12-12

Batched prefill update. The resident Qwen4-35B-A3B path now forwards a whole chunk
through one command buffer instead of one token at a time. Prefill went from 83.8 to
473-598 tok/s cold and 680-707 tok/s warm; plain decode went from 93.0 to 98 tok/s, which is kernel-time bound on the
1.89 GB of weights it streams per token. Block verify reaches 210 to 285 tok/s at depth 30
to 126 on the repeating pattern, which is a best-case probe and not a gate row. The
1.0.6 target is `tests/bench/goal.json`: median PP above 1,526 tok/s on 502 prompt
tokens and median TG above 156 tok/s on 9,218 generated tokens. Both gates are open.

### Changed

- `crates/oxide-engine/src/qwen4_gpu/batch.rs` (new): the chunk plan, its own pool, params and step list, so the per-token decode plan is untouched. `BatchTiles` owns every chunk buffer; `plan()` emits PLE, hyper, GDN or attention, router, sort, grouped MoE, shared expert, final mixer and last-row `lm_head`.
- `crates/oxide-engine/src/qwen4_gpu.rs`: `forward_batch(tokens)`, `rebuild_batch(rows)`, `prepare_ple_rows`, `PREFILL_BATCH = 1024`, and `Builder::resume` to rebuild the plan over an existing pool for a new chunk width.
- `crates/oxide-engine/src/qwen4.rs`: `Qwen4Model::prefill` chunks resident checkpoints through `forward_batch`; the streamed and host paths keep the per-token loop.
- `metal/gemm/gemm_q4.metal`: deterministic split-K. `gemm_q4_simd` takes `kspan`/`kstride` and slices on grid.z, and `gemm_q4_reduce` sums the slices in ascending order. The 260-row hyper down projection was starved at 20 threadgroups (1.34 TFLOP/s) and is now spread over 8 K slices.
- `metal/qwen4/qwen4_batch.metal` (new): chunk kernels for row norms, hyper post and mix, gated norm, router logits and top-k, shared logit, swiglu, counting sort (`moe_count`, `moe_prefix`, `moe_scatter`), slot activations, fixed-order reduce, the grouped gathers, and row-batched attention (`q4_attn_qkv_rows`, `q4_attn_decode_rows`).
- `metal/qwen4/qwen4.metal`: chunked `q4_gdn_conv_scan`, `q4_gdn_conv_advance` and `q4_gdn_scan`; the scan takes the a/b row stride as `p[6]`.
- `crates/oxide-ops/src/quant_kernels.rs`: `gemm_simd_strided` takes span and stride, `MoeGroups` moves to 64-row pads, `moe_gather` takes `x_is_pad` and the z-tile count.
- `metal/qwen4/qwen4.metal`: `q4_moe_down` keeps the nine expert partials in one lane-local accumulator and issues a single `simd_sum`, so the routed and shared loads overlap instead of nine reductions serializing them; 1.946 to 1.358 ms per token. The same kernel then put two rows on each warp, since the 512-wide down row leaves 16 lanes idle, and `q4_gemv` keeps four row accumulators open per lane so its `simd_sum` no longer serializes the row loads.
- `crates/oxide-engine/examples/qwen4_logits.rs` (new): prints ranked logits for the `token`, `batch` and `host` paths, which is how the chunk path was validated.
- `crates/oxide-engine/src/spec/mod.rs`: `BlockModel` gives a target model `forward_block`, `mark` and `rewind` (defaults: one `forward` per row, no rewind) and `SpecDecoder::run_block` drives greedy decoding through block verification, padding short proposals so the verify plan keeps one row count; `ReferenceModel` and `Qwen4Model` implement it, the latter over `forward_verify` and the recurrent snapshot. Tested for exactness against plain greedy with a wrong drafter and with an oracle.
- Block verify for TG: `Qwen4Model::forward_verify` forwards a `d`-row block through a per-row plan and returns `d * vocab` logits, and `snapshot_recurrent`/`restore_recurrent` copy conv, gdn and ple state to a device-side backup with a blit, 0.1 to 0.2 ms per cycle.
- `metal/gemm/gemm_q4.metal`: `gemm_q4_simd` stages two 16-wide K slices so the next load overlaps the multiply, 512-row chunk 774 to 754 ms with identical logits.
- `crates/oxide-metal/src/queue.rs`, `crates/oxide-engine/src/qwen4_gpu.rs`: dynamic threadgroup memory (`ComputeEncoder::set_threadgroup_memory`, a `tgmem` field on every step, `Builder::tgmem`), so a kernel can stage more than the 16 KiB static cap.
- `metal/gemm/gemm_q4.metal`: `gemm_q4_m64n128_k32d` stages 32 K values per barrier in 24.1 KiB of dynamic tile, 8 ms off the 512-row chunk and 16 ms off the 1024-row one (640 against 648, 1245 against 1262).
- `crates/oxide-ops/src/quant_kernels.rs`: the registered default is now the fastest candidate within five percent, breaking toward fewer split dispatches, because the bandwidth bench moves q4 and its split twin by more than the difference between them run to run; the registry numbers follow the artifact.
- `metal/gemm/gemm_q4.metal`: `gemm_q4_m64n128` halves the dense tile's rows and doubles its columns, so one staged 128-row activation tile feeds twice the weights at the same `acc[4][4]` per warp, and the weight stage takes one 8-byte load per row instead of two 4-byte ones. The 512-row chunk went from 710-713 to 667-669 ms and the 1024-row chunk from 1334-1343 to 1264-1270.
- `metal/qwen4/qwen4_batch.metal`: `moe_gather_q4_m32` pads expert groups to 32 rows on 128 threads for chunks up to 512 rows, which cuts the padded gather math in half and takes the 512-row chunk from 667 to 650 ms; wider chunks keep the 64-row tile because their groups are already that deep. A two-stage K pipeline in the same kernel lost 3%, so the load stays single-buffered.
- `crates/oxide-engine/src/qwen4_gpu/batch.rs`: every dense GEMM now picks a split-K slice count from its output tile count, doubling slices until the grid reaches 128 threadgroups or the partial scratch is full; `gemm`/`gemm_n` take the tile set and route to the sliced path, which is 2.4% off the 512-row chunk and a wash at 1024 rows.
- `metal/qwen4/qwen4_batch.metal`: `moe_gather_q4_n128` widens the gathered expert tile to 128 columns on 256 threads and stages each 32-wide weight slice as one 16-byte load per row, so a 1024-row chunk spends 490 ms in the gather instead of 563.
- `metal/qwen4/qwen4_batch.metal`: `head_rows8` gives one logits row per token row and reads `lm_head` once per eight rows, since `gemm_q4_simd` stores whole 128-row tiles and cannot serve a five-row block.
- `metal/gemm/gemm_q4.metal`: `gemm_q4_row8`, an eight-row M tile with 128 columns and split-K up to 32 slices. A chunk-width tile spent 128 rows of work on a five-row verify pass; the row tile cut that pass from 167.8 to 84.7 ms.
- `crates/oxide-engine/src/qwen4_gpu/batch.rs`: small-batch routing (`SMALL_TILE = 8`, `SMALL_BATCH = 64`, adaptive K slices, 16-row expert pads under 32 rows); `gemm_n` and `gemm_split` pick the eight-row path.
- `crates/oxide-engine/examples/qwen4_verify.rs` (new): drafts from an order-2 table, verifies a block, accepts the longest matching prefix, restores and replays on a short accept, and reports tps, acceptance, per-phase times and a `check` mode that replays plain greedy.
- `metal/qwen4/qwen4_batch.metal`: `q4_attn_decode_rows` takes four rows per threadgroup (grid `[rows.div_ceil(4), heads]`, row count in `p[7]`) and loads each key and value row once per position as two `float4`, so four queries share one read. 512 rows measure 65.8-68.2 to 34.4-54.8 ms at 8k context and 836-870 to 215-240 ms at 32k. A version that vectorized the loads only was bitwise equal and no faster; one that kept two positions in flight was 1.3x but 4.4e-8 off; one that read the values through the device pointer per row stayed bitwise but ran 531.85 ms at 32k and 111.43 ms at 8k, so none were kept.
- `crates/oxide-engine/src/qwen4_gpu/batch.rs`: the attention emit now passes the row count and divides the grid by four. Prefill logits move by up to 0.6% because hoisting the value operand changes one FMA contraction, worth 1 ulp of attention output; the top-1 token is unchanged (`qwen4_logits batch 16` prints `220 14.831436`), `qwen4_verify 512 200 30 check` still matches over 224 tokens, and spec acceptance stays 252/252.
- `crates/oxide-engine/examples/qwen4_pp.rs`: a trailing `only=kernel,...` argument profiles a named subset of steps with one rep, which is how the 32k chunk profile was made affordable.

### Measurements

- `qwen4_pp <ckpt> 1024 32`, release: PP 518.9 and 597.5 tok/s (1.973 and 1.714 s), TG 90.7 and 89.8, same last token both runs. At 512 rows PP is 473.2-496.8, at 2048 rows 552.0.
- Long-context PP with the four-row attention kernel, `qwen4_pp <ckpt> <len> 8`, release: 4096 675.6 tok/s (6.063 s), 8192 591.7 (13.844 s), 16384 425.5 (38.509 s), 32768 216.8 (151.160 s). The kernel before it measured 638.1, 527.4, 282.3 and 103.6 on the same command, so the gain grows with context: 6% at 4k, 12% at 8k, 51% at 16k, 109% at 32k. At 32k, attention was 194.16 s of the 232.12 s chunk pass before the change.
- Block verify on the keeper prompt (512 tokens generated, release): depth 30 (32 rows) 210.1 tok/s at 141.2 ms per pass, depth 60 (61 rows) 222.3 at 257.2 ms, depth 126 (129 rows) 285.0 at 405.1 ms. Draft acceptance is 1.00 on the repeating prompt, and plain greedy replay matches exactly (`check match=true`).
- The same pass cost 167.8 ms at 5 rows before the small-batch tiles, and 84.7 ms after. Cost grows sublinearly with rows while accepted tokens grow linearly, so depth 30 and 60 beat depth 4 by 3.2x.
- Acceptance is the gate now: at 32-row blocks TG 200 needs 91% acceptance, at 129-row blocks it needs 65%.
- Decode after the three kernel fixes: 95.8, 97.9 and 97.9 tok/s over three 256-token runs (2.614-2.673 s), same last token 220; 557 dispatches, encode 0.219 ms, GPU wait 9.208 ms, GPU 9.111 ms. Short 64-token runs read 98.2-100.4. Decode is kernel-time bound, not launch bound: the earlier 1380-dispatch / 7.4 us estimate was wrong and is withdrawn.
- Decode GPU time per token by kernel (ms, calls): `q4_gemv` 1.972 (41, `lm_head` about 0.73), `q4_gemv_batch` 1.908 (41), `q4_moe_gateup_act` 1.705 (40), `q4_moe_down` 1.359 (40), `q4_rmsnorm` 0.989 (81), `q4_hyper_down` 0.909 (81), `q4_hyper_up_mix` 0.836 (81), `q4_gdn_conv_norm` 0.568 (30), `q4_router_gemv` 0.411 (40), `q4_gdn_delta` 0.404 (30), `q4_gated_norm` 0.131 (30), `q4_attn_qkv` 0.067 (10), `q4_attn_decode` 0.070 (10), PLE 0.022.
- Decode traffic is 1.89 GB per token, counted from the safetensors headers with the routed experts at top-8 of 256 (dense 633 MB GDN, 187 MB hyper, 161 MB attention, 286 MB `lm_head`, 533 MB routed MoE at 8 of 256, plus shared). At 400 GB/s that is 4.7 ms (212 tok/s) and at the measured 350 GB/s `gemv_q4` rate 5.4 ms (185 tok/s), so plain single-token decode cannot reach TG 200 on this part.
- Block verify through `SpecDecoder` on self-generated text (a 512-token prompt of the model's own output, n-gram drafter): 256 tokens in 1191 ms of decode at 64 rows, 220 tok/s with acceptance 1.00 against 98.6 plain, and the stream equals a greedy replay exactly. At 32 rows it reads 190 tok/s and at 16 rows 146, so the pass cost per row is what decides the gate, not the drafter.
- Warm chunk after the gather pad change: 648.6-651.7 ms at 512 rows (786 tok/s) and 1265.2-1268.4 ms at 1024 rows, where the 64-row gather tile is kept because the groups are already 32 rows deep on average.
- Warm chunk with the two-stage 64x128 dense tile: 647.1 to 650.6 ms at 512 rows and 1260.3 to 1263.7 ms at 1024 rows. A three-stage variant of the same tile measured 662.8 to 664.6 and 1279.8 to 1282.5, worse on both widths because halving the K step doubles the barrier rate, and was deleted.
- Warm chunk after the 32-wide K stage: 640.25-640.62 ms at 512 rows (800 tok/s) and 1244.27-1245.20 ms at 1024 (823), against 647.74-648.70 and 1259.16-1262.92 for the 16-wide stage in the same session.
- A persistent-in-M variant of the dense tile (`gemm_q4_m64n128_k32p`, 128 rows by 64 columns, one weight stage per two row tiles) read 702.1-704.7 ms at 512 rows and 1352.4-1357.4 at 1024 against 639.5-640.6 and 1245.5-1246.2, so halving staged bytes per output lost 10% and 8.6% and it was deleted.
- The half cache loses on a direct A/B: `gemm_half_m64n128_k32` fed pre-dequantized weights, with outputs identical to the packed tile, reads in_qkv 1808.4 vs 1771.8 us, in_z 945.9 vs 1009.3, out_proj 1194.1 vs 1291.6, hyper_down 1104.0 vs 1134.5, hyper_up 231.9 vs 245.9 and lm_head 49625.5 vs 53466.2 at batch 512, so packing 9.6 GB of halves buys nothing and the route is dropped.
- The zero-fill probe from the previous entry was measuring a poisoned model, not the weight stage: with constant weights the activations go non-finite, router counts collapse to zero and the MoE gather is skipped. The filtered profile puts `moe_gather_q4_m32` at 290.05 ms and 640.37 minus 290.05 is 350.32, which is exactly what the probes read, so the 32 scalar threadgroup stores are not 290 ms of work.
- Vectorized threadgroup stores in the dense tile (`gemm_q4_m64n128_k32v`, four 16-byte stores per weight column and a transposed fragment load) read 618.4-622.4 ms at 512 rows against 638.6-641.4 in the same session, but produced NaN for every batch above 64, so it was deleted rather than kept for 3%.
- 512-row chunk composition from the filtered profile: `moe_gather_q4_m32` 290.05 ms, `gemm_q4_m64n128_k32d` 228.37, `q4_gdn_scan` 48.66, `moe_reduce` 29.68, `q4_attn_decode_rows` 21.44, `router_rows` 19.83, `rmsnorm_rows` 9.39, PLE 13.46, hyper 10.33, everything else under 6. MoE gather and the dense GEMM are 518 ms of the 640 ms pass, so PP has two levers, not a long tail of small kernels.
- A two-chain accumulator variant of the dense tile (`gemm_q4_m64n128_k32i`, both K halves staged before a 32-MMA window) read 645.6-664.9 ms at 512 rows and 1247.1-1253.8 at 1024 against 640.3-640.6 and 1244.3-1245.2, and a literal two-accumulator-set version does not compile because `simdgroup_matrix` cannot be subscripted or added elementwise.
- Warm chunk with the gather on a 32-row pad at 512 rows: 649 to 652 ms in the tightest run, but back-to-back runs in one session spread 605 to 671 ms, so that 2% is inside the session noise. The robust number is the dense tile, 317 to 238 ms.
- Warm chunk after the 64x128 dense tile: 666.7-668.7 ms at 512 rows (768 tok/s) and 1263.7-1269.6 ms at 1024 rows (810), with the dense family down from 317 to 238 ms at 512 rows and the MoE gather, at 282 ms, now the largest single cost.
- Warm chunk after the dense split-K: 713 ms at 512 rows (718 tok/s) and 1343 ms at 1024 rows against 730 and 1355 without it; the split adds 100 reduce dispatches at 1024 rows, so the win only shows where the output tile is narrow.
- Warm chunk after the gather retile: 763 ms at 512 rows (671 tok/s) and 1334 ms at 1024 rows (767 tok/s, from 1448), with the gather at 488-498 ms and the dense GEMM at 519-523. The gather reaches about 14.6 TFLOP/s of padded math while the dense GEMM sits near 2.9, so the remaining prefill cost is in the dense tile shape. Doubling the gather group pad down to 16 rows lost 30% and a 64-row dense tile came out within noise, both reverted.
- Re-measured after the decode fixes on an idle machine: PP 371.5 on the first run, then 477.3 and 488.1 tok/s at 512 rows on the same binary, so the prefill table needs a declared cache and thermal state to be comparable.
- 512-row chunk profile before the last three fixes: 1015 ms of GPU time, 3.4 TFLOP/s, with branch 361.5 ms, gate 137.9, up 135.3, hyper 197.4, down 99.3, shared 40.2. MoE was 375 ms before the z-split and pad-64 retile.
- `simd_peak` ceiling: 13.46-13.48 TFLOP/s. The plan is 6.15 GFLOP/token, so PP 2000 needs 12.3 TFLOP/s, 91% of the pipe; the measured arm runs at 3.7 TFLOP/s and the dense kernel alone tops out at 9.0, so the prefill gate is not reachable by tuning.

### Verification

- Batched logits match the host reference at 1 token; at 128 tokens the batch and per-token paths agree to 0.4%.
- Batch output is bit-identical across runs. The pre-fix drift was `q4_attn_decode_rows` reading the normalized query with the gated-query stride (8192 against 4096), which row 0 hid.
- The reworked `q4_moe_down` reproduces the one-row-per-warp decode logits: top-2 220 14.922135 and 198 12.855050 against host 220 14.922138 and 198 12.855058.
- `chunked_gdn_kernels_match_sequential_dispatches` is bitwise over 3 tokens; `grouped_moe_gemm_matches_the_reference` covers the 16-row pad against the CPU reference.
- `qwen4_logits verify 16` returns the same top-2 as the `batch` path (220 14.92, 198 12.86), and `qwen4_verify ... check` is exact over 224 tokens at depth 12 and 650 at depth 30.
- `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo xtask ci` green at digest 55d9f3aaabbc7ded.
- `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo xtask ci` green at digest `55d9f3aaabbc7ded`; `tests/bench/0.3.0.json` regenerated.
- Both gates stay open: PP 473-598 against 1000 (and 2000 as restated), TG 98 against 200. Block verify and the recurrent rollback did not land in this update, and the decode arithmetic says the TG gate needs them.

### Changed (2026-12-13 pass)

- `metal/qwen4/qwen4_batch.metal`: `moe_gather_q4_n128_k32d` is the 64x128 gathered expert tile with a double-buffered 32-wide K stage in 24704 B of dynamic threadgroup memory, the same shape the dense tile already used. The MoE gather reads 1941.89 ms per 4096-row pass down to 1738-1786, with the arithmetic order unchanged.
- `metal/qwen4/qwen4.metal`: `q4_gdn_scan_reg` keeps the 128x128 recurrent state in `float rows[32]` across the whole chunk and writes it back once, instead of re-reading and re-writing 2 MB per layer per token. 407.16 to 241.35 ms, same arithmetic order.
- `metal/qwen4/qwen4_batch.metal`: `moe_reduce` walks the row in `float4` with 512 threads and drops the `routed` store nothing reads, since the next layer's projection overwrites it before the mlp-side norm folds it. 194.97 to 77-82 ms.
- `crates/oxide-engine/examples/qwen4_pp.rs`: `prompt=<file>` encodes a text file with the checkpoint tokenizer and cycles it to the row count, so prefill is measured on real code instead of the internal eight-token pattern; `profile` and `only=` keep working unchanged.
- `crates/oxide-engine/src/qwen4_gpu/batch.rs`: sixteen dispatches that had drifted to `[512, 1, 1]` while their kernels still index by 256 threads are back to `[256, 1, 1]`. The width mismatch corrupted the sort and prefix path, which collapsed routing and made `qwen4_pp` decode a garbage token while `qwen4_logits` and `qwen4_verify` stayed correct.

### Measurements (2026-12-13 pass)

- The pinned 4K coding corpus (`crates/oxide-engine/src/qwen4_gpu/batch.rs`, `qwen4.rs`, `qwen4_gpu.rs` and `metal/gemm/gemm_q4.metal`, 337,819 bytes, sha256 `2942cd43...ba18`) reads 263.2, 304.8, 276.6, 266.7, 345.6 and 278.6 tok/s cold over six `qwen4_pp <ckpt> 4096 8 prompt=<corpus>` runs, median 278.6, last token 309 every time. The same process reads 5570.08 ms on its second pass, 735 tok/s. The gap is about 12 GB of expert weights paged in on the first pass of a fresh process, which a broad-routing prompt touches and the pattern prompt does not.
- The same binary on the repeated pattern reads 711.0 tok/s cold and 5213.50 ms warm (786 tok/s), so the pattern flattered cold PP by 2.6x. Every earlier 1.0.6 PP number was measured on that pattern and is kept as a shape, not as a gate figure.
- Warm 4096-row profile: `moe_gather_q4_n128_k32d` 2206.54 ms, `gemm_q4_m64n128_k32d` 1709.74, `q4_attn_decode_rows` 944.43, `q4_gdn_scan_reg` 245.39, `router_rows` 174.61, `q4_attn_qkv_rows` 154.76, `moe_act_slots` 121.34, `rmsnorm_rows` 103.13, `hyper_mix` 83.31, `moe_reduce` 81.81. The two GEMM families are 6.3 to 7.0 TFLOP/s against a 13.45 TFLOP/s pure-MMA pipe.
- Rejected with numbers, all at 4096 rows: 32-row MoE tiles at 2203.22 (single buffered), 2698.05 (512 threads, dynamic tile) and 2344.00 ms (kstep 16, double buffered); `moe_pad` 128 at 1766.63 (no change, padding rows are never read); `PREFILL_BATCH` 2048 at 1769.90 (no gain); dense kstep 16 static at 1750.83; dense 128x128 512-thread at 2584.06; `moe_act_slots` at 153.32 (per row) and 150.51 (float4). The MMA density `M*N/(M+N)` is 42.7 for 64x128 against 25.6 for 32x128, and 512-thread threadgroups with 16 KB of threadgroup memory drop to one resident threadgroup, so 256 threads over 64x128 with 24704 B dynamic is where both curves cross.
- The TG protocol was blocked at the time: it needed 206,072 logical positions and `MAX_CONTEXT` was 131,072. `MAX_CONTEXT` is now 524,288, so the blocker is gone. Plain decode on the coding corpus reads 60.5 to 66.8 tok/s.
- `tests/bench/1.0.6.json` records all six PP runs, the warm profile, the corpus hash and digest `4247b5b4dad4bc61`, with the absolute PP/TG gates of that build marked as missed and blocked. Those absolute thresholds are superseded by the 502-token PP and 9,218-token TG targets in `tests/bench/goal.json`. `qwen4_verify ... check` matches over 224 tokens, `qwen4_spec ... check` accepts 252/252, the floor reads mean KL 5.296e-11 and zero flips, and `cargo xtask ci` is green.


## 1.0.5 - 2026-12-12

DFlash2 draft update. Oxide can load the 395M-parameter block draft, project the
target's attention taps into context KV, run the 8-token block on Metal and walk the
selector lattice; `oxide run --draft dflash2` wires it into speculative decode.

### Changed

- `crates/oxide-engine/src/dflash2.rs`: typed config from `dflash_config`, a loader over all 81 BF16 tensors with the 790,317,568-byte assert, host 8-bit group-64 quantization for every 2D weight, and BF16 codebooks kept host-side.
- `crates/oxide-engine/src/qwen4_gpu.rs`: tap copies land right after the first `plan_hyper` of layers 19, 23, 27, 31 and 35, so the draft reads the 2048-wide attention input instead of the 8192-wide hyper stream. The MTP taps are untouched.
- `metal/dflash2/dflash2.metal` and `metal/gemm/gemm_q8.metal`: seven draft kernels (rmsnorm, conv, attention, swiglu, copy, gather, and the 8-bit 32x32 tile).
- `metal/gemm/gemm_rows.metal`: `gemm_rows_q4` and `gemm_rows_q8` replace the 32x32 tile for blocks of 8 rows or fewer; each lane holds four weight rows and eight accumulators, so one weight load feeds every activation row.
- `crates/oxide-engine/src/spec/mod.rs`: `SpecStats` carries `draft_ns` and `verify_ns`, so a cycle can be attributed to the draft or the verifier.
- `crates/oxide-cli/src/main.rs`: `--draft <ngram|dflash2>` with `--draft-dir`, and `model plan --draft` charges the draft against the same budget.
- `cargo xtask bench matrix` now measures the tiled GEMM at both widths; `tests/bench/0.3.0.json` is refreshed with `gemm_q8` at 11.5 GB/s beside `gemm_q4` at 6.2 GB/s.
- `Dflash2Config::resident_bytes`: the plan's model of the loaded draft, measured at 301.3 MiB against 299.93 MiB live.

### Measurements

- Keeper, 48 tokens, prose prompt: greedy 92.3-100.8 tok/s, dflash2 38.5-39.5 tok/s, 28 cycles, 196 drafted, 20 accepted, 1.71 tokens per cycle, `sequences identical: true` in all three runs. Draft 10.0-11.5 ms per cycle (block 4.5 ms, selector 4.5 ms), verify 17.0-17.3 ms.
- Cycle split after the batched draft GEMM: the draft fell from 82.5 to 10.0 ms per cycle, so the arm rose from 14.8 to 38.8 tok/s. `cargo xtask bench matrix` still puts the 32x32 tiles at 6.2 GB/s for 4-bit and 11.6 GB/s for 8-bit; the row kernel is only used for the block, where the tile was padding rows.
- Why the speed gate is still open: sequential verification spends one target forward per emitted token, and AL is 1.71, so 28 cycles pay 20 verifies. A seven-row block verify needs a cheap GDN rollback on short accepts; that plus the combined ngram+DFlash2 arm moves to 1.0.6.
- Tap stage check: the GPU draft block and the host reference agree to 9.8e-5 absolute on a fixed 8-token block, and an independent MLX draft matches the same hidden rows at cosine 0.9999.
- CLI equivalence on `The capital of France is`, `def fib(n):` and the odd-numbers prompt: `--spec 7 --draft dflash2` and `--spec 0` produce byte-identical output.
- `oxide model plan <target> --ram 32G --ctx 32K --draft <draft>`: `draft dflash2 block 8 · 5 layer(s) · taps [19, 23, 27, 31, 35] · 301.3 MiB`, `resident 19.9 GiB with draft against 27.2 GiB budget`. At `--ram 20G --ctx 8K` it refuses with `draft does not fit: 17.3 GiB over 17.0 GiB`.

### Verification

- `cargo test -p oxide-engine --lib dflash2`: both lattice walk tests pass.
- `cargo xtask ci` green; `tests/floors/qwen4-dflash2.json` records the measured 1.71 tokens per cycle.
- The 1.0.5 exit bar of AL >= 3.0 was not met: the floor records 1.71 and the model card's MT-Bench 3.008 is the reference for the next pass.
- Step 6 (block verify and recurrent rollback) moves to 1.0.6, together with the speed gate; the hand-off is recorded in `plans/UPDATE.1.0.6.md` with the measured cycle split.

## 1.0.4 - 2026-12-11

Context and KV tiering update. The runtime sizes for 128K by policy, the memory plan charges the
cache the engine actually allocates, and a live re-plan spills the filled KV prefix through disk
before growing into a larger cache.

### Changed

- Typed context policy in `crates/oxide-engine/src/qwen4.rs`: `DEFAULT_CONTEXT` and `MAX_CONTEXT` are both 131,072, and a checkpoint that advertises less caps the value. `qwen4_gpu` no longer carries its own 32K constant.
- `crates/oxide-io/src/estimate.rs` charges fp32 per KV element on Qwen4 through `kv_element_bytes`, because the decode plan allocates `kv_dim * 4` bytes. At 32K the old estimate was 2x low; at 128K the plan now reports `kv @ 128K 5.0 GiB`.
- `Qwen4Gpu::spill_kv`/`restore_kv`: the live prefix of every attention layer's keys and values goes through `SpillStore` under `kv_key(layer*2+plane, 0)`, with the row count and payload length checked on the way back.
- `Qwen4Gpu::replan_context`: a live context change clears the host `ExpertCache` and slot tables first, spills the prefix, allocates replacement buffers into the same pool slots so the encoded plan stays valid, swaps them in, then restores the prefix. It refuses to shrink below the live token count and refuses a spill cache smaller than the live bytes.
- `Qwen4Model::replan_context` exposes the same call on the model, and `ExpertCache::clear` returns the bytes it frees.

### Measurements

- `oxide model plan <snapshot> --ram 64G --ctx 128K`: `kv @ 128K 5.0 GiB`, `scratch 25.9 MiB`, `budget 54.4 GiB`, verdict resident, `TTFT@128K 101.9-203.9s`. At `--ram 32G` the same plan shows `23.4 GiB used of 27.2 GiB (86%)`, so 128K fits the 32 GB floor with 3.8 GiB spare.
- `oxide run <snapshot> --prompt "Name three metals." --max-tokens 8` at the 128K policy allocates the cache and decodes at 108.9 tok/s, so the tier is live rather than estimate-only.
- `qwen4_replan` on 4,096 prompt tokens: 47.06 s prefill at 32K with `weight 18.07 GiB, kv 1.25 GiB, scratch 0.24 GiB`; re-plan to 128K took 0.76 s, spilled and restored 160.00 MiB, 20 writes, 20 reads, 0 evictions, and moved `kv` from 1.25 GiB to 5.00 GiB. A 256-token smoke run moved 10.00 MiB in 0.33 s.
- Continuation after the re-plan is exact against a snapshot captured before it: 16 greedy tokens, `max_abs_logit_delta 0.000000`, 0 argmax mismatches.
- Prefill is unchanged at 11.1 ms per prompt token: a 401-token prompt reports `PP TPS 89.8 (401 tok / 4464.4 ms)` and `TTFT 5131.5 ms`. At 128K the same 11.1 ms becomes 102-204 s of TTFT, which is the honest cost of an O(context) attention step per prompt token.
- The re-plan clears the host expert cache before touching KV (0 bytes in these runs because the resident checkpoint keeps no host expert records), so experts are the first tier to go and KV only moves through the spill store.

### Verification

- `cargo xtask ci` green, digest `cbc9e019858025f1` unchanged (no shader was touched by this update).
- Oracle and floor: `layers 40: max 0.000056 mean 0.000009 cos 1.000000`, 24/24 greedy, mean KL 5.490e-11.

## 1.0.3 - 2026-12-11

PLE and slab pass. The n-gram tables now read from row-packed slab records, the slab tier labels tell the
truth about the copied bytes, the dead f16 buffers are gone, and prefill dedupes chunk rows. Full numbers
in `tests/bench/1.0.3.json`; the perf table at the end is the long-prompt report.

### Changed

- Slab tier fix in `crates/oxide-io/src/pack.rs`: streamed verbatim tensors (PLE) keep their checkpoint tier instead of the cold tier. The pack printout now shows the PLE tables as tier 4, which is what the copied bytes are.
- Row-packed PLE records: the packer appends one interleaved record per table (packed words, scales, biases per row, 72-byte stride at group 64) and the manifest carries `ple_packed` regions plus tensor shapes. Additive serde fields, format version stays 1, old slabs still parse. The Qwen4 loader reads PLE from the slab when one is present and can now run slab-only (config, tokenizer, slab; no checkpoint shards).
- Cache sizing comes from the manifest `PleCachePlan` (4096-row cap over 16 heads, 256 per table), and the estimate charges the 2 MiB row cache and prints it in `model plan`.
- Dead code dropped: the never-written `gated_half` shader parameter, the `emb_h` and `ple_gated_h` f16 mirrors, and the per-token allocs in the embed path. Digest moved to `cbc9e019858025f1`; logits are bitwise unchanged.
- `oxide model pack` verifies the written slab by streaming (`verify_with`) instead of loading the whole payload into RAM.
- Prefill dedupe: chunk n-gram ids are computed first, unique rows are read once, and the token loop consults the chunk map. Unit tests pin chunk ids and packed rows against the sequential path.

### Measurements

- PLE arm (72 tokens): 96 hits, 1056 misses, 44.0 preads/token, 1056 bytes/token, host encode 0.227 ms/token. Packed rows cost 1 pread per miss against 3 before.
- Ablation: bypassing the PLE add entirely changes decode by less than the run-to-run noise (normal 101.6/100.6 tok/s vs ablated 101.4/102.0/101.0), so the GPU arena was not built; host gather stays.
- Slab-only run from the repacked slab produces identical tokens to the checkpoint run, and the old slab still loads through the verbatim fallback with identical tokens.
- Dedupe on the 128-token pattern chunk: 152 unique rows of 2048 lookups, 1896 row reads saved; chunked output stays bitwise against sequential. The pattern repeats every 8 tokens, so prose dedupes less.
- Long-prompt perf (resident S=1 prefill, pattern tokens, decode right after prefill): 1024 tokens at PP 93.7 tok/s (10.672 ms/token) with decode 87.6 tok/s; 4096 at PP 87.9 (11.380 ms/token) with decode 78.4; 16384 at PP 63.3 (15.803 ms/token) with decode 49.8. The marginal token barely moves from 1K to 4K, then the attention term takes over by 16K and decode at position roughly halves. A second run on the same digest reported 76.4, 88.6 and 64.9 tok/s PP with decode 91.1, 78.0 and 49.3, so the 1K row carries a fixed startup cost and is a range rather than a point.
- Floor unchanged: 24/24 greedy, mean KL 5.490e-11, `cargo xtask ci` green.

## 1.0.2 - 2026-12-11

Speculative wiring plus the learned MTP head. The head ships in
`mlx-community/Qwen4-35B-A3B-oQ4e-mtp` as 76 `mtp.*` tensors (0.510 GB at 4.74 effective bits); it loads
with its per-tensor widths and groups and drafts against the target's layer-39 tap. The target side keeps
the existing exact verification, n-gram proposer and GPU state snapshot. Numbers in
`tests/bench/1.0.2.json`, floor in `tests/floors/qwen4-spec.json`.

### Added

- `LanguageModel` implementation for `Qwen4Model` on the pre-existing `crates/oxide-engine/src/spec/` framework (`SpecDecoder`, exact verifier, `NgramProposer`). Depth 0 is the plain greedy loop inside the same driver, so `--spec 0` is byte-identical by construction.
- GPU state snapshot/restore (`snapshot_state`/`restore_state`): recurrent layer buffers, the KV prefix actually written, PLE history and position round-trip into one blob; replay after restore is bitwise.
- `Checkpoint::from_layers`/`layers()` constructors in oxide-models so a Metal model can carry its snapshot in the shared checkpoint type.
- `--spec N` on `oxide run` for Qwen4 checkpoints (other checkpoints still refuse). The serve HTTP path is unchanged.
- `MtpHead` in `crates/oxide-engine/src/mtp.rs`: reads all `mtp.*` tensors across shards, infers 2/4/6/8-bit widths with their group sizes, builds `GpuAffine` views per expert, decodes BF16/F16 norms and router to host f32, and runs the one-layer forward (embedding and hidden pre-norms, shared `fc_embedding`/`fc_hidden`, hyper mix with a separate embedding injection, indexed attention, MoE, final mixer, shared lm_head). `advance`/`truncate`/`draft` keep the head KV in lockstep with the target.
- `Qwen4Model::forward_tapped` now also feeds the head test path; `forward_host`, `last_hidden`, `embed_row`, `head_logits` and `device` expose the pieces a proposer needs.

### Measurements

- Depth 0 vs depth 3 on 64 tokens (repetitive pattern prompt): sequences identical, 54.0 vs 61.8 tok/s in run 1 and 59.6 vs 60.2 in run 2. Depth 3 stats: 39 cycles, 42 drafted, 26 accepted (61.9%), 9 rejected, 1.41 tokens/cycle. The pattern prompt inflates the accept rate.
- CLI prose check (`Name three metals.`, 16 tokens): `--spec 0` and `--spec 3` output is byte-identical; the proposer drafts 0 on prose this short because no n-gram repeats yet.
- Snapshot replay: 66,325,960-byte blob, forward/snapshot/forward/restore/forward reproduces the same tokens and logits bitwise.
- MTP head: 507,549,824 bytes, 856,754,176 values, 4.74 effective bits, one layer. Depth 1 agreement with the target's greedy next token is prose 20/44 (45.5%) and pattern 44/83 (53.0%); depth 2 chain is 16.7% and 37.0%; depth 3 chain is 14.6% and 28.8%. Head step is 6.3-7.0 ms.
- The head needs the Gemma `(1 + weight)` norm scale; raw weights agree 0% of the time. At the last prompt position its top-1 is the target's next token at rank 0 of 248,320 on both prompts.

## 1.0.1 - 2026-12-11

Optimization pass on the 4-bit path, measured against 1.0.0 with an interleaved ABBA and the
result reported as it came out.

### Measurements

- ABBA, 12 runs of `qwen4_rate`, alternating arms, 64 tokens each: 1.0.0 median 104.2 tok/s, this release median 103.6 tok/s. **The 1.2x TG target was not met; the pass is 1.00x.** The numbers above are the same build with one kernel variant toggled, so the honest conclusion is that the decode loop is at its bandwidth wall, not that it regressed.
- Prefill against the 1.5x target: 401-token prompt at 89.8 tok/s (11.1 ms per prompt token), i.e. prefill already runs at decode speed because it is the same S=1 plan. **The 1.5x PP target was not met** and needs batched prefill, which is a different plan, not a tuning change.
- Bandwidth evidence: the gemv class moves 1,737 MB in 8.45 ms (205 GB/s, 51% of the 400 GB/s peak) and the single `lm_head` dispatch reaches 196 GB/s inside the plan against 350 GB/s on a private buffer in the microbench, so the in-plan ceiling is the shard stream, not any kernel body.
- Chunked prefill re-run against the 1.5x PP target: 128 tokens through the layer-major chunked path run at 33.7 tok/s with 256 expert slots and 32.0 tok/s with 32 slots, both bitwise against sequential streamed. Neither beats resident S=1 prefill at 89.8 tok/s, so **the 1.5x PP target is still not met** and moves to 1.3.0. Chunked prefill is 4.9x sequential streamed at 32 slots (6.6 tok/s), which is the win that matters under memory pressure.
- PLE n-gram row cache: the 256-row direct-mapped host cache is now 4096 rows in 4-way sets, and the GPU embed path reuses scratch buffers instead of cloning a row and allocating a fresh embedding vector per token. Hit rate over 72 greedy tokens went from 7.6% (88 of 1152 lookups) to 8.3% (96 of 1152), and an interleaved ABBA of this change alone is 1.00x on decode (91.55 vs 91.9 tok/s median over 6 rounds each), so the change removes allocations without moving speed. The floor re-run is bitwise unchanged: 24/24 greedy, mean KL 5.490e-11.
- Quality per byte against the 0.8.0 ladder: 4-bit g64 at 0.625 B/w holds KL 0.000598 and top-1 1.0 on the real arm, while 2-bit at 0.375 B/w fails at KL 0.025174 with top-1 0.0. The cold default stays 4-bit until a new ladder says otherwise.
- Bench matrix `tests/bench/1.0.1.json`: the 32 GB and 64 GB candidate matrix, quality per byte, and the expert streaming report. At a simulated 32 GB with 8 expert slots and an 8 GiB cache budget, decode runs at 4.4 tok/s median (p99 350 ms) reading 280 MB of SSD per token, host hit 42.6%, GPU slot hit 54.5%. At 32 slots it is 11.8 tok/s (p99 161 ms), 122 MB per token, host hit 49.2%, slot hit 79.3%. The 512-expert scale of this report stays with 1.2.0 Step 3.

### Tried and reverted

- Paired-block prefetch in `q4_row`: `q4_gemv_batch` 1.90 to 1.81 ms, but `q4_moe_gateup_act` 1.57 to 1.98 ms and `q4_moe_down` 1.20 to 1.61 ms, so the net was a wash. Reverted after ABBA showed no win.

## 1.0.0 - 2026-12-11

First model update. Qwen4-35B-A3B runs end to end on its own code path: 40 layers of
hyper-connections, gated DeltaNet and 256-expert MoE plus PLE, straight from the
published 4-bit checkpoint, at a measured 103 tok/s decode on an M3 Max, 107 on a quiet machine.

### Added

- `crates/oxide-engine/src/qwen4.rs`: the Qwen4 host runtime. Config fingerprint, 4-bit weight loading from the safetensors shards, hyper-connection streams, gated DeltaNet step, PLE n-gram hashing over the host side table, MoE routing and a full fp32 reference forward that the GPU path is checked against.
- `crates/oxide-engine/src/qwen4_gpu.rs`: the decode plan. One command buffer per token, every buffer allocated once, a typed `Step` list built at load time with a bound pipeline and a fixed binding set per step, and a `Builder` that dedups weight buffers by pointer and packs kernel params into one buffer.
- `metal/qwen4/qwen4.metal`: the Qwen4 kernel set, `q4_rmsnorm`, `q4_hyper_down`, `q4_hyper_up_mix`, `q4_gemv`, `q4_gemv_batch`, `q4_gdn_conv_norm`, `q4_gdn_delta`, `q4_gated_norm`, `q4_attn_qkv`, `q4_attn_decode`, `q4_router_gemv`, `q4_moe_gateup_act`, `q4_moe_down`, `q4_ple_gate` and `q4_ple_conv`.
- Profiling on the plan itself instead of the environment: `Step` carries a name and a gemv class, `set_mask`/`set_filter` select what gets encoded, and `gpu_names`, `step_counts` and `timing` are passed through `Qwen4Model`.
- `Qwen4Model::force_cpu`, so the same weights serve as a reference arm without reloading.
- Examples `qwen4_smoke`, `qwen4_trace`, `qwen4_ab` (CPU oracle), `qwen4_split` (per-kernel and per-class medians), `qwen4_rate` (encode versus submit versus device split of the token cadence) and `qwen4_soak` (2,048-token greedy run with memory reporting).
- `tests/floors/qwen4-35b-a3b.json` and `crates/oxide-engine/tests/qwen4_floor.rs`, an `--ignored` test that scores 24 positions on three prose prompts against the CPU reference, checks a 24-token greedy continuation and asserts the gate.
- Unit tests for the Qwen4 geometry fingerprint, nibble dequantization, bf16 conversion and the PLE multipliers.
- `tests/bench/1.0.0.json`: dispatch counts, decode medians, bandwidth fractions, soak and quality.

### Changed

- `Builder::emit` takes `exact` so a step is either grid-in-threadgroups or grid-in-threads; every threadgroup-indexed Qwen4 kernel passes `exact=false`.
- Every 4-bit GEMV input is f32. The host reference used to upload its GEMV inputs as f16 while the plan fed f32, which seeded the reference arm with 5e-4 of error per matvec and made the two arms disagree. Feeding both arms f32 collapsed the drift from 4.3e-3 to 5.5e-11 mean KL and took the greedy match from 6/24 to 24/24.
- `q4_router_topk` folded into `q4_moe_gateup_act`, which picks the top-8 in one warp and hands it to the other threadgroups through threadgroup memory, so 40 dispatches per token disappear.
- `q4_hyper_down` runs two rows per threadgroup as two independent 128-lane halves, which halves the waves for the 260-row projections and drops the step from 18 us to 9.4 us.
- `q4_hyper_up_mix` splits each row across four lanes and folds them with two shuffles instead of one thread walking the whole row.
- Each token is submitted as two command buffers. The first 40 steps are committed as soon as they are encoded, so the GPU wakes and starts running while the remaining 517 steps are still being encoded on the CPU. The second buffer waits on the first through the queue, so ordering and numerics are unchanged; the step saves about 0.5 ms per token.
- `ComputeEncoder::set_buffers` binds a whole run of step buffers in one driver call instead of one call per slot, which replaces roughly 5500 messages per token with 557. `Step::binds` are kept in slot order so the run is contiguous.
- `q4_gemv_batch` runs eight rows per threadgroup, and the dead f16 mirrors (`normed_h`, `mixed_h`, `gated_h`, `merged_h`, `ple_gated_h`) are no longer written, because nothing reads them now that GEMV inputs are f32.
- `q4_attn_decode` runs eight warps per head with strided positions and one fixed-order combine, because the one-barrier-per-position form decayed to 28 tok/s at 2,048 tokens.
- 4-bit GEMV decode no longer goes through the CPU orchestration path; the graph is GPU-resident and each token is a single submit.
- Workspace version is `1.0.0`.

### Measurements

- Decode, 557 dispatches per token (364 gemv class, 193 elementwise) in one submission across two command buffers. Five consecutive runs: cadence 9.37-9.84 ms (median **9.72 ms, 102.9 tok/s**), device time 9.09-9.43 ms (**106-110 tok/s**), CPU encode 0.25-0.32 ms. A quiet machine measured 9.37 ms and 106.8 tok/s. Cadence is what a request sees, because the next token cannot start before encode and wait both finish.
- About 1,737 MB of weights move per token, so 9.4 ms of device time is ~185 GB/s effective, **46% of the 400 GB/s peak**, and the gemv class alone is ~204 GB/s (51%). The token now spends ~95% of its wall time inside GPU work, so what is left to win is bandwidth, not overhead. The same `lm_head` dispatch runs at 320 GB/s in the microbench and 196 GB/s inside the plan, which is the honest picture: 557 dependent 2-6 MB steps never reach the 350 GB/s one large GEMV does. The bandwidth floor is 4.34 ms.
- 2,048-token soak: best 92.7, median 88.1, worst 82.8 tok/s, resident 21.1 GB with 21.8 GB still available. Attention cost grows with context, so this is the sustained number rather than the short-context one, and it is the only number that was ever below 100.
- Quality against the CPU reference over 24 positions on three prose prompts: mean KL 5.5e-11, p99 KL 5.5e-10, NLL delta -9.2e-7, zero top-1 flips, worst logit difference 9.2e-5. A 24-token greedy continuation matches the reference token for token.
- `model plan` predicted 19.0 GiB (20.4 GB) and the soak measured 21.1 GB resident, 3% over the estimate.

### Verification

- `cargo test -p oxide-engine --lib qwen4::tests`: 6 tests pass.
- `cargo test --release -p oxide-engine --test qwen4_floor -- --ignored --nocapture`: gate clean on the real snapshot, 24 rows and 24/24 greedy agreement.
- `cargo xtask floors` accepts `tests/floors/qwen4-35b-a3b.json`.
- `cargo xtask digest`: 15 shaders, `4c51aaa04b636991`.
- `cargo xtask bench matrix` refreshes `tests/bench/0.3.0.json`; the GEMM arm now warms up once and keeps the best of three passes, so a cold clock no longer halves the reported number.
- `target/release/examples/qwen4_rate <snapshot> 64`: median cadence 9.72 ms, 102.9 tok/s end to end, 106-110 tok/s device.
- `cargo xtask ci` green after the split-commit change, with the same digest `4c51aaa04b636991`.
- `cargo xtask ci` is green.

## 0.8.3 - 2026-12-10

Pre-1.0 base patch. This closes the gaps the 1.0.0 audit found without changing the slab format or the registered code path.

### Added

- Fingerprint switches for the Qwen4 graph: `hc_count`/`hc_lowrank`, partial rotary, MRoPE section, output gate, MTP layers, indexer geometry, GDN head geometry and the PLE schedule. Extended fields serialize only when present, so existing Qwen3 keys stay stable.
- `ModelConfig` reads `vision_config`, `language_model_only` and `image_token_id`, and unions top-level and `text_config` stop ids. Qwen4 now reports both `248044` and `248046`.
- `is_vision_tensor`, a vision class in the estimator, and vision counters in `TensorCensus` and `PackPlan`. Vision and audio weights are excluded from the text-only engine instead of packing as dense resident weights.
- `SlabReader`: `pread`-backed random access with bounds checks. `SlabIndex::open`, `verify_with`, `read_tensor` and `read_expert` read from the file; `SlabIndex::load` no longer reads the payload twice.
- `ReferenceModel` keeps immutable weights in `Arc<Weights>` and mints fresh caches with `share()`. `oxide serve` loads weights once at startup and shares them with every request, including drafts.
- `oxide serve` accepts a directory containing `model.slab`; `oxide model pack` now bundles `config.json` and the tokenizer files next to the slab so the output directory is self-contained.
- `MemoryLimits { max_process, max_metal }`, `EstimateInput.limits`, `LoadEstimate::refusal`, and `--max-memory`/`--max-metal` on `model plan` and `serve`. A cap that cannot hold the resident state refuses before load with exact byte counts.
- Stop tokens come from the checkpoint config, with the tokenizer's `<|im_end|>` as the fallback.
- `ChatTemplate::detect` reads `chat_template.jinja` first and the `chat_template` string in `tokenizer_config.json` second, and classifies ChatML or Llama 3 by the markers the template emits. `oxide serve` selects this template for a real checkpoint and refuses when neither file provides one; the synthetic reference model keeps the plain template.
- `Event::Done` carries the visible token ids, so `oxide model generate` can keep its raw id dump while running on the shared slot engine.
- `ModelEntry` discovery reads one namespace level, so `model list` finds `~/.oxide/models/qvonyx/<model>/` and reports the name as `qvonyx/model`.
- `docs/qwen4-downloads.md` lists the Hugging Face artifacts 1.0.0 needs and their sizes; the multimodal 4-bit export is the single source and the 6-bit multimodal export is the optional 1.0.1 arm.

### Changed

- `EngineConfig` gained `slab`, `stop_tokens` and `shared`; `eos` is replaced by the `stop_tokens` list.
- `oxide run` and `oxide model generate` now submit to the shared slot engine instead of running their own loops; `model conform` stays on `ReferenceModel` because it inspects every logit row.
- A packed directory also bundles `chat_template.jinja` when the checkpoint ships one.
- The model store mirrors the publisher layout `organization/model`: `model pack` defaults to `~/.oxide/models/qvonyx/<name>-oxide/`, and the publisher is qvonyx.
- `cargo xtask bench check` validates every matrix file in `tests/bench`, not only `0.3.0.json`.
- Workspace version is `0.8.3`. PLAN gains 0.8.1 and 0.8.3 sections, `[DONE]` markers and the patch chain; AGENTS and PLAN no longer claim miri, proptest or insta.

### Measurements

- Qwen4-35B-A3B config now keys graph `b0cd2df66c5701a0` with hc 4, lowrank 256, partial rotary 0.25, sigmoid output gate, MTP 1, indexer `2048/4/4/1/128`, GDN `16/32/128/128/4`, MRoPE `[11,11,10]` and PLE ngram 3.
- Qwen3-0.6B keeps model key `9c8f00d19c95b003` and graph `b789080796db87fe`, so 0.8.0 artifacts still resolve.
- `oxide model plan tests/fixtures/qwen4-35b-a3b --max-memory 24G --max-metal 20G`: 19.9 GiB used, 4.1 GiB headroom, vision exclusion reported. `--max-memory 1G` on Qwen3 refuses: `resident state 3.8 GiB exceeds max_process 1.0 GiB`.
- Packing Qwen3-0.6B to `/tmp/oxide-slab-test` wrote 316,879,833 bytes, verified 704 tensors and bundled 3 metadata files.
- The real multimodal Qwen4 snapshot reports 2,604 tensors with 333 vision tensors / 851.8 MiB excluded, keys graph `b0cd2df66c5701a0`, and plans at 19.0 GiB used of a 24.0 GiB cap with 5.0 GiB headroom.
- Packing that snapshot to `~/.oxide/models/qvonyx/Qwen4-35B-A3B-oxide` wrote 31,261,949,251 bytes, verified 2,271 tensors and 31,261,491,568 payload bytes, and bundled 5 metadata files including `chat_template.jinja`.
- Serving that slab: consecutive requests reported TTFT 3977.5 ms and 3918.0 ms with no reload between them, and both appended to `session-slab-test.jsonl`.
- `oxide model generate --slab` reports stop id `151645` read from the config, emits ids `12095 13 576` for a three-token run, and reports engine PP/TG/TTFT stats.
- `oxide serve /tmp/oxide-slab-test` prints `template chatml (tokenizer_config.json)`; the Qwen4 fixture selects ChatML from `chat_template.jinja`.

### Verification

- `cargo test -p oxide-io`: 74 unit tests plus shard-map and slab-tier suites, including the new config, fingerprint, estimate, reader and store-layout tests.
- `cargo test -p oxide-serve`: 5 wire tests and 6 gate tests pass.
- `cargo clippy --workspace --all-targets -- -D warnings` is clean.
- `cargo xtask ci` is green: 365 workspace tests across 38 suites, kernel digest unchanged at `3b11480adbcf54a3`, both floor files valid, bench matrix `0.3.0.json` (6 candidates), fuzz 40,000 parser and 20,002 fingerprint cases clean, TUI at 4496.8 fps with 0.68% overhead.

## 0.8.2 - 2026-12-10

Stats and run-log patch. Generation output now reports prefill and decode timing next to the content, and every completed turn is appended to a per-session JSONL log.

### Added

- `oxide-engine::stats` with `GenerationStats`, `PhaseTimings`, `RunRecord`, `RunLog`, request and session id helpers, and `hash_tokens`. Rates are zero-safe, and TG TPS counts visible output tokens only, never EOS.
- `GraphSession::stream_with_timing` and `SpecDecoder::timings`, so prefill, decode, time to first token and total time come from the loop that does the work.
- `oxide run`, `oxide run --spec` and `oxide model generate` print `PP TPS`, `TG TPS`, prefill, decode, TTFT, total, finish reason and the log file after the generated text.
- Per-session logs under `~/.oxide/logs/session-<session>.jsonl`. `oxide run` and `model generate` use `cli-<pid>-<counter>` unless `--session` is given; `oxide serve` reads `x-oxide-session` and mints a fallback id when the header is absent.
- `--log-dir` and `--no-log` on `run`, `model generate` and `serve`.
- OpenAI, Anthropic and Ollama responses carry an `oxide` object with `request_id`, `session_id`, `pp_tps`, `tg_tps`, `prefill_ms`, `decode_ms`, `ttft_ms`, `total_ms`, `finish_reason` and `log_file`. OpenAI SSE carries it on the terminal chunk with `usage`; Ollama also gets native nanosecond duration fields.
- `/metrics` counters for prompt tokens, completion tokens, prefill seconds and decode seconds.

### Changed

- `Event::Done` carries optional stats; `EngineConfig` gained `model_name` and `run_log`; `Generate` gained request id, session id, transport and a streamed flag.
- Completion token counts now exclude the EOS token, so streamed and non-streamed usage agree.

### Verification

- `cargo test -p oxide-engine`: 136 unit tests plus integration suites, including `rates_are_zero_safe`, `tg_tps_counts_visible_tokens_only`, `the_input_hash_is_deterministic_and_token_sensitive`, `a_record_has_no_prompt_text` and `a_session_name_is_safe_for_a_file_name`.
- `cargo test -p oxide-serve`: `eos_ends_the_turn_without_counting_as_output`, `stats_ride_next_to_usage_and_never_inside_content`, and the existing routing and isolation gates pass.
- `cargo test -p oxide-cli`: 6 tests, including `a_cli_run_appends_one_log_line` and `no_log_skips_the_run_log`.
- Live SSE on the Qwen3-0.6B fixture with `x-oxide-session: chat-test` ended with `finish_reason: "length"` in the terminal chunk, `oxide.request_id` `14777-000001`, `oxide.session_id` `chat-test`, usage 17 prompt and 8 completion tokens, and wrote `session-chat-test.jsonl`.
- Non-stream OpenAI, Anthropic and Ollama each returned `oxide` and their native usage; Ollama reported `prompt_eval_duration`, `eval_duration` and `total_duration`.
- `oxide model generate` from the packed slab wrote one line to `session-cli-13444-000001.jsonl` with prompt 17 and output 8, and printed the matching stats block.
- No throughput claim is made from the fixture. The Qwen3-0.6B run uses the CPU reference path over dequantized weights, so its rates describe that path only.

## 0.8.1 - 2026-12-10

CLI patch release. Slab v1, the quant ladder and every model path are unchanged.

### Fixed

- `oxide model pack` now defaults to `~/.oxide/models/<name>-oxide/model.slab` instead of writing `model.slab` beside the source checkpoint, which could write into the read-only Hugging Face cache.
- `--out` now behaves as documented: a directory receives `model.slab`, while a path ending in `.slab` is used as the file itself. Missing parent directories are created.
- The resolved output path is printed on dry runs as well as real writes.

### Changed

- The package still builds with `cargo build -p oxide-cli`, but the installed binary is now `oxide`, matching every command in the docs and the app bundle. `cargo run -p oxide-cli -- ...` continues to work.

### Verification

- `cargo test -p oxide-cli`: 4 tests cover the pack target rules.
- `cargo fmt --all --check` and `cargo clippy -p oxide-cli --all-targets -- -D warnings` are clean.
- `cargo xtask ci` passes with the kernel digest unchanged at `3b11480adbcf54a3` and both floor files valid.
- `oxide model pack ~/.omlx/models/Qwen/Qwen3-0.6B-MLX-4bit` wrote `~/.oxide/models/Qwen3-0.6B-MLX-4bit-oxide/model.slab` (316,879,833 bytes), and read-back verified 704 tensors and 316,747,776 payload bytes.
- A slab-loaded generation from that default path runs and ends normally.

## 0.8.0 - 2026-12-10

Format freeze and quant ladder. This is the last generic update and the only `0.x` release
allowed to change the packed slab. The container is proved on a real published checkpoint, not
only on a two-layer fixture.

### Added

- Slab v1 is frozen: `OXSLAB01` magic, `format_version` 1, per-tensor `(dtype, bits, group_size, packing, byte_offset, byte_length, checksum)`, per-slot bits, residency class and a reserved capability map. Unknown versions, sections and packings refuse with a field-level report.
- Expert record layout: one contiguous 16 KiB-aligned record per expert with one checksum over the whole record. Validation refuses a record that starts off a page, holds a tensor outside its bounds, or overlaps another record.
- 6-bit packing with per-tensor tail rules, `Affine::new` group constraints (a multiple of five values per word) and fuzz coverage; 2, 4 and 8-bit stay word-compatible with MLX.
- `oxide model generate --slab <path> --config <dir>`: loads through `ReferenceModel::from_slab`, which parses and verifies the slab before dequantizing, and generates greedily to EOS or a token cap.
- `oxide serve` can load a real checkpoint, tokenize with its `tokenizer.json`, apply the Qwen chat template and stop on `<|im_end|>`. SSE `/v1/chat/completions` streams decoded deltas instead of token ids.
- `oxide_io::Tokenizer` now supports NFC/NFD/NFKC/NFKD normalizers, and a test asserts that a tokenizer with a special BOS token never prepends it.
- `cargo xtask stream` measures a synthetic 256-expert set at 2-bit and 4-bit cold with page-aligned records, skewed top-8 routing and a fixed cache budget.
- `cargo xtask ladder --checkpoint <dir>` runs the same five tiers on a real quantized matrix; the committed file carries fixture and real arms.

### Changed

- `EngineConfig` gained `checkpoint` and `eos`; `decode` is now `Fn(&[u32]) -> String`, and the engine emits the suffix delta, so a byte-level tokenizer can finish a multi-byte character across tokens.
- `ServeConfig` gained `ChatTemplate::{Plain, Qwen}`; the reference model keeps the plain role-prefixed prompt.
- `ReferenceConfig` gained `qk_norm`; `ReferenceModel` loads from safetensors shards or a packed slab through one `Source`, with tied embeddings reusing the embedding matrix as the head.
- `Packing::for_bits` is public so a checkpoint config can describe its fallback tier without duplicating the mapping.

### Measurements

- Pack: `Qwen/Qwen3-0.6B-MLX-4bit` packs to a 316,879,820-byte slab, 704 tensors, 316,747,776 payload bytes at group 128, byte-identical to the source on 704 of 704 tensors.
- Conformance: 192 rows x 3 prompts against `mlx-lm` give top-1 190/192 (0.9896), mean KL 0.000984, p99 KL 0.007803, max KL 0.011292.
- Ladder on the real `down_proj` matrix (1024x3072): 2-bit mean KL 0.0252 and top-1 0.0, 4-bit 0.00060 and 1.0, 6-bit 0.00006, 8-bit 0.000002, mixed 2/4 0.0129. Cold stays 4-bit; the file records the two MoE models that must ship 4-bit cold.
- Streaming on the synthetic set: 2-bit reads 355,200 bytes per token at a 0.5483 hit rate with a 13.9 us p99 stall; 4-bit reads 867,520 bytes per token at 0.3381 with an 11.5 us p99 stall. The 4-bit arm is kept because quality, not I/O, wins the ladder.
- Generation from the packed slab: 17 greedy tokens from a 17-token Qwen chat prompt, ending on EOS 151645, text identical to `mlx-lm`.
- No throughput claim: the checkpoint is 313 MiB and is cache-resident, so the run reports tokens and wall time, never tok/s.

### Verification

- `cargo xtask ci`: exit 0, **340 tests passed**, kernel digest `3b11480adbcf54a3` (14 shaders), both floor files validated, bench matrix matches the digest.
- `tests/bench/0.8.0.json` indexes the format, conformance, ladder, streaming, generation, serve and edge-case evidence.

## 0.7.0 — 2026-12-10

Hardening release: crash-safe storage, resource accounting, cooperative cancellation, thermal and memory-pressure response, and the fuzz/soak/CI machinery that keeps those guarantees measurable.

### Added

- Crash-safe spill cache in `oxide-io::Cache`: payloads are written to a temporary file, synced, and renamed before the index is replaced; `load` audits the cache and discards missing, short, checksum-mismatched, unsafe-path, orphaned, and stale-temp entries; a corrupt index is quarantined instead of trusted.
- Slab manifest reader/writer in `oxide-io::SlabIndex`, with `OXSLAB01` magic, a 64 MiB manifest cap, per-tensor offsets, and FNV-1a checksums.
- KV spill store and lease table in `oxide-engine::SpillStore` / `LeaseTable`: insert/read/evict with an explicit capacity, generation revocation, double-release detection, leak and stale-lease reporting, page/byte accounting, and recovery-discard counters.
- Thermal and memory-pressure governor in `oxide-engine::Governor`: hotter thermal states are adopted immediately, cooler states step down after `COOL_STREAK = 3`, and the resulting policy is monotone across depth, batch, pause, and background shedding. Pressure buckets drive `JetsamPlan`: warn evicts a slice of experts, critical also spills KV, and jetsam evicts all experts, spills half the KV pages, and refuses admission.
- `MemoryAccount` with commit/release/reconcile and drift reporting, so the ledger can be checked against measured usage rather than trusted by construction.
- Cooperative cancellation via `CancelToken`: checked at speculative-cycle and decode-pass boundaries; cancellation returns `EngineError::Cancelled` with the KV holding exactly the tokens that were produced. `SpecDecoder::history` exposes that prefix.
- Fuzz harness in `oxide-io::fuzz` for `config.json`, safetensors headers, slab manifests, and model fingerprints, with deterministic seeds and structured accepted/rejected accounting.
- Soak harness in `oxide-engine::soak` cycling generations, leases, spill insert/read/evict, ledger reconciliation, and RSS sampling. `cargo xtask soak` drives it.
- `xtask` commands `fuzz`, `soak`, `tui-bench`, `package`, and `bench check`; `package` builds an `.app`, ad-hoc signs it with the hardened runtime, creates a DMG, and generates a Homebrew cask.
- Golden reference and floor enforcement: `golden_reference.rs` requires bitwise-equal graph/reference logits and rejects a deliberate 1% perturbation; `kv_floors.rs` enforces the per-codec ceilings in `tests/floors/kv-codecs.json`.

### Changed

- `cargo xtask ci` now runs formatting, clippy with `-D warnings`, the full workspace test suite, the kernel digest check, floor schema validation, bench-matrix freshness, a 20k-iteration fuzz pass, and the release TUI gate.
- `EngineError` gained `Cancelled`; exhaustive matches need one new arm.
- Model configuration and fingerprint parsing gained slice-based entry points (`ModelConfig::from_slice`, `ModelFingerprint::from_config_slice`) so the parsers can be fuzzed without files.
- The 0.6.0 interfaces are now exercised against the hardening path: cancellation, cache recovery, jetsam, and ledger reconciliation.

### Security

- Cache keys may not escape the cache directory; unsafe names are discarded and reported.
- Payload checksums are verified on read, and truncated or corrupted payloads are removed instead of being served.
- Interrupted writes cannot leave a half-updated index; stale temporary files are cleaned on the next open.

### Verification

- `cargo xtask ci`: exit 0, **306 tests passed**, kernel digest `3b11480adbcf54a3` (14 shaders), both floor files validated, bench matrix matches the digest, 20k fuzz iterations clean, release TUI gate passing.
- Fuzz gate: `cargo xtask fuzz --iterations 1000000 --seed 20261209` produced **2,000,000 parser cases** (40,076 accepted / 1,959,924 rejected) and **1,000,002 fingerprint cases** (70,738 accepted / 929,264 rejected) with zero panics. The release profile uses `panic = "abort"`, so a panic would abort the process and fail the command.
- Short soak proof: a 72 s run completed 2,564 cycles and 160 generations with 2,308 evictions, and a 600 s run completed 17,784 cycles and 1,111 generations with 17,528 evictions. Both report zero leaked leases, zero stale leases, zero ledger drift, zero recovery discards, and a flat RSS profile (about 6.0 to 6.9 MiB).
- The 24 h soak is the release gate. The run is `target/release/soak --hours 24 --interval-ms 1000`, started 2026-12-09 18:06 EET; its final JSON is recorded in `plans/UPDATE.0.7.0.md` before the 0.7.0 commit.

## 0.6.0 — 2026-12-09

Interfaces release: the engine gets a terminal frontend, a Tauri desktop frontend, and a reproducible packaging path.

### Added

- `oxide-tui`, a ratatui/crossterm terminal interface with:
  - a stream pane with collapsible reasoning;
  - tok/s and inter-token-latency sparklines;
  - acceptance per speculative depth;
  - MoE hot/cold expert hit rate and SSD bytes per token;
  - stall time, GPU busy percentage, thermal state, and KV tier placement;
  - a memory widget driven by `oxide_engine::metrics::MemorySnapshot`;
  - a 4K–128K context slider, model picker, and prompt editor.
- Viewport-bounded rendering: transcript rows are wrapped once on append, and a frame reads only the tail rows its rectangle can show, so frame cost does not grow with conversation length.
- `oxide-gui`, a Tauri 2 desktop frontend with typed serde IPC (`Command` / `Event` / `Snapshot`), a chat pane, model manager, memory and expert dashboards, acceptance table, KV tiers, spec-tree visualizer, 32K/128K context slider, and a first-run warning for downloads at or above 20 GB.
- The GUI builds without Tauri by default (`default = []`); the window and native commands live behind the `tauri-shell` feature, so protocol tests run headless.
- `cargo xtask package`: release binary, `.app` bundle with `Info.plist`, icon conversion, ad-hoc codesign with the hardened runtime, DMG creation, SHA-256 calculation, and Homebrew cask generation.

### Changed

- The TUI and GUI both consume the same metrics and planning types as the CLI, so the three frontends cannot disagree about memory, acceptance, or context limits.
- Context requests snap to the supported stops: a machine offering 32K and 128K rounds a request up to the first stop that can hold it, rather than silently shrinking it.

### Deferred

- Developer ID signing, notarization/stapling, and a published Homebrew cask are deferred because no Apple Developer ID is available. The packaging pipeline and ad-hoc DMG remain implemented; the `--notarize --keychain-profile <profile> --team-id <team-id>` path is ready when credentials exist. Tracked in `plans/UPDATE.0.6.0.md`.

### Verification

- TUI gate: `oxide-tui --headless --tokens 20000 --frames 240 --width 160 --height 48` in release produced **0.2235 ms/frame**, **4,473.9 fps**, and **0.67% of one core** while streaming at 30 tok/s.
- Fresh install to first token: **0.20 s** from a fresh DMG install (attach, copy `Oxide.app`, fresh `HOME`) to the first token on `tests/fixtures/reference-tiny`.
- GUI IPC: six serde round-trip tests cover commands/events, the two context stops, the large-download warning, the spec tree, prompt/cancel/reasoning rules, and snapshot projection. `cargo build -p oxide-gui --features tauri-shell` succeeds.
- Ad-hoc DMG: `target/package/Oxide-0.7.0.dmg`, SHA-256 `1be45f5c87fbed2d36bf894f0d3fc18497d316e9241d512e7a56faa89e5ea6e6`, valid hardened-runtime signature; cask at `target/package/oxide.rb`.

## 0.5.0 — 2026-12-09

Speculative decoding framework, gated on exactness rather than speedup.

### Added

- `Proposer` pipeline with four draft sources:
  - NGram suffix-tree proposals with minimum match, backoff, and bounded capacity;
  - a draft-model proposer that keeps its own checkpoint and prefills only the unseen tail;
  - MTP heads at depths 1–3, quantized separately from the target model;
  - DFlash/DFlash2/DSpark block proposers with per-position and transition scores.
- KFlash-style best-first draft tree with deterministic tie-breaking, ancestor masks, packed tree attention, and a budget controller driven by a measured per-row cost table.
- Device-side speculative accept (`metal/spec/spec_accept.metal`) with greedy and sampled variants and no host synchronization inside a cycle.
- Greedy tail mode, taking the bonus token from logits the verification pass already produced.
- `--spec <depth>` CLI control; `--spec 0` selects the plain decode path.
- Exact verifier as the default and the only mode that claims distributional equality; Typical and TokenV3 acceptance policies are opt-in and validate their parameters.

### Verification

- Exact-mode total-variation distance: **3.89e-4** against the analytic target over **1e6** speculative steps.
- `--spec 0` is byte-identical to plain decoding on `tests/fixtures/reference-tiny`, and the engine test proves depths 1–6 change no token.
- A synthetic MoE tree accepts only verified paths: 0 of 17 paths from the wrong expert, 1 of 17 from the routed expert, with 16 rejected siblings.
- `spec_accept` records exactly one wait per cycle at depths 1–8 and zero waits between an encode and its commit over 500 cycles per depth.
- Kernel digest moved to `3b11480adbcf54a3` (14 shaders); `cargo xtask ci` was green at 261 tests when this release landed.
- Speedup is reported, not gated, on the random tiny fixture: the n-gram arm accepts nothing there because there is no repetition to find, and the repeated-phrase arm reports its own proposal rather than a fabricated rate.

Earlier releases (0.1.0–0.4.0) predate this changelog; their scopes and gates are recorded in `plans/UPDATE.0.1.0.md` to `plans/UPDATE.0.4.0.md`.
