# 1.0.6 - Qwen4-35B-A3B 4bit: batched prefill, grouped MoE

**Status:** in progress | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Decode - bandwidth pass

- [x] `q4_moe_down` holds the nine expert partials in one lane-local accumulator and closes them with a single `simd_sum`, so the routed and shared weight loads overlap instead of being serialized by nine reductions: 1.946 to 1.358 ms per token
- [x] Two rows per warp for `q4_moe_down`: the 512-wide down row leaves half a warp idle, so each warp now runs two rows on 16-lane halves and closes both with four `simd_shuffle_xor` steps
- [x] `q4_gemv` keeps four row accumulators open per lane and reduces after the loop, so the `simd_sum` no longer serializes the row loads
- [ ] Fuse the hyper chain (norm, down, up mix, post) into one kernel per mixer; the three dispatches cost about 2.7 ms of the step for under 2 MB of weights
- [ ] The MoE decode passes run at 156 to 235 GB/s against the 350 GB/s `gemv_q4` microbench; the down pass was the low one and now needs a re-measure after the two-row retile
- [ ] Block verify depth 3 with per-row logits and a device-side recurrent snapshot is the only route past the 1.89 GB per-token wall

## Batched forward

- [x] `gemm_q4_simd` in `metal/gemm/gemm_q4.metal`: 128 M x 64 N tile, 8 simdgroups, 16 accumulators, K step 32, transposed weight staging, `ld` output stride and `x_ld` input stride
- [x] Deterministic split-K: `kspan`/`kstride` on grid.z (8 slices) plus `gemm_q4_reduce` summing slices in ascending order; `hyper_down` at 260 rows went from 1.34 TFLOP/s to the region budget below
- [x] `simd_peak` shader and `gemm_simd` / `gemm_simd_repeat` / `simd_peak` in `oxide-ops`, with a partial-tile test against the CPU reference
- [x] `crates/oxide-engine/src/qwen4_gpu/batch.rs` owns the chunk plan, its pool, params and steps, so the decode plan is untouched; `Builder::resume` rebuilds it for a new chunk width
- [x] `Qwen4Gpu::forward_batch` encodes the whole chunk in one command buffer and returns the last row's logits
- [ ] Charge the chunk scratch (about 400 MB at 1024 rows) to the ledger and show it in `model plan`

## Prefill - batched resident path

- [x] `Qwen4Model::prefill` chunks resident checkpoints through `forward_batch` at 1024 rows and keeps the per-token loop for the streamed path
- [x] Dense projections batched through `gemm_q4_simd`: in_qkv, in_z, in_a/in_b, out_proj, q/k/v, o, hyper down/up, shared expert
- [x] `rmsnorm_rows`, `hyper_post`, `hyper_mix`, `gated_norm_rows` in `metal/qwen4/qwen4_batch.metal` carry a row stride and one threadgroup per (row, copy)
- [x] `q4_gdn_conv_scan`, `q4_gdn_conv_advance` and `q4_gdn_scan` run the whole chunk; the scan walks tokens with threadgroup barriers and takes the a/b row stride as `p[6]`
- [x] Hyper mix stays per copy: `mixed[i] = mean_c sigmoid(W_c . up) * normed_c`, one output element per thread
- [x] Row-batched attention: `q4_attn_qkv_rows` and `q4_attn_decode_rows` take row and head from the grid, so an attention layer is two dispatches instead of `2 * rows` (10240 dispatches removed at 512 rows)
- [x] `lm_head` only for the last chunk row
- [x] Batched logits match the host reference at 1 token and agree with the per-token path within 0.4% at 128 tokens
- [x] Batch output is bit-identical across runs; the earlier drift was `q4_attn_decode_rows` reading the normalized query with the gated-query stride, which only row 0 escaped
- [x] `q4_attn_decode_rows` runs four rows per threadgroup and loads each key and value row once per position, which is 2x at 8k and 4x at 32k context (A/B in `VALIDATION.md`)

## MoE - grouped projections

- [x] Router GEMM over the chunk (`router_rows`, f32 256x2048 weights), top-k and renormalized weights per row (`router_topk`)
- [x] Counting sort of the `(row, expert)` assignments on the GPU (`moe_count`, `moe_prefix`, `moe_scatter`) into expert-major order, 64-row pad
- [x] One grouped gate, up and down dispatch per layer over the sorted assignments (`moe_gather_q4`, 64 rows), with `x_is_pad` so the down pass reads activations by slot instead of by token
- [x] Strided `grid.z` split over each expert's row groups, because the 16-row kernel serialized all groups inside one threadgroup and the makespan followed the busiest expert
- [x] Reduce partials with a fixed order (no atomics): `moe_reduce` walks slots in ascending `j` and adds the shared expert at its own scale
- [ ] Mixed-precision activation: the gathered GEMM stages `x` as `half`, which costs about 0.4% on logits against the fp32 path

## Step 6 carry-over - Block verify and recurrent rollback

The verify half landed: `Qwen4Model::forward_verify` runs a `d`-row chunk through a per-row plan and returns `d * vocab` logits, and the recurrent state snapshots and restores on device.
- [x] `snapshot_recurrent` / `restore_recurrent` copy conv, gdn and ple state plus position only; KV rows past the accept point are overwritten, never rolled back
- [x] Recurrent snapshot stays on device and restores with a blit, no per-cycle host copy (0.1 to 0.2 ms per cycle)
- [x] Per-row logits from a block forward: `head_rows8` gives one logits row per token row and reads the head once per eight rows, replacing `gemm` because `gemm_q4_simd` stores whole 128-row tiles
- [x] Small-batch tiles: `gemm_q4_row8` (M tile 8, split-K up to 32 slices), `moe_gather_q4_16` and 16-row expert pads under 32 rows
- [x] `SpecDecoder` block-verify mode for DFlash2: `BlockModel` adds `forward_block`, `mark` and `rewind`, and `SpecDecoder::run_block` does one `d`-row forward, takes the longest matching prefix, rewinds and replays on a short accept, and commits `k+1` tokens. Measured on self-generated text with an n-gram drafter: 220 tok/s at 64 rows (256 tokens in 1191 ms), 190 at 32 rows, against 98.6 plain, and the output matches a greedy replay exactly
- [ ] Draft depth is chosen from the measured AL per prompt class, not fixed, because every extra row pays full MoE traffic
- [ ] Test: identical output to sequential verification over 200 cycles, rollback under 0.5 ms per cycle; `qwen4_verify ... check` is exact over 224 and 650 tokens at depth 12 and 30

## Acceptance length

- [ ] Audit the tap capture against the reference DFlash2 recipe: layer set, shift 0 versus 1, and pre/post the first `plan_hyper`; pick by measured AL on prose and code
- [ ] Compare the lattice walk against plain unary and a top-k margin variant, keep the higher AL
- [ ] Keep scoring on the target's own 4-bit head so no extra quantization enters acceptance
- [ ] Re-measure AL on three prompts x three runs; 1.0.5 records 1.71 and the model card reports 3.008
- [ ] Combined ngram + DFlash2 proposer: run both on the same history, return the longer draft, report the winner per cycle; `--draft auto` selects it

## Speed

- [x] 512 and 1024-token prompts measured for PP and TG on a pinned binary
- [ ] ABBA interleaved, three runs per arm, with thermal state recorded: the PP spread of 519 to 598 on identical binaries, and 371.5 on a cold first run against 477 to 488 after it, needs a declared state before this counts as a number
- [ ] Report achieved GB/s and % of the 400 GB/s peak next to every tok/s

## Tests, bench, docs

- [x] `grouped_moe_gemm_matches_the_reference` covers pad 16 against the CPU reference; `chunked_gdn_kernels_match_sequential_dispatches` is bitwise over 3 tokens
- [ ] `tests/bench/1.0.6.json` with the prefill and decode tables at 512 tokens; `tests/bench/0.3.0.json` is regenerated at the current digest
- [x] Docs: this section and `CHANGELOG.md`
