# 1.0.5 - DFlash2 implementation + compatibility

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Step 0 - Loader and typed config

- [x] `Dflash2Config` from `config.json`, including the `dflash_config` block; every required field is read explicitly and a missing one fails the load
- [x] `Dflash2Weights` over the BF16 safetensors: all 81 tensors by explicit name, every shape checked against a manifest constant, unknown or missing keys fail the load
- [x] Loader asserts 790,317,568 bytes and 395,158,784 values, so a repack or a wrong revision cannot pass silently
- [x] Host quantize every 2D weight to 8-bit affine group 64 at load (`Affine::new(8, 64)?.quantize`); keep norms and conv base kernels at load precision
- [x] Codebooks stay host-side, BF16 at 254 MB; measured acceptance picked BF16 over an 8-bit chart, not size
- [x] No cache directory in v1: quantize on every load, timed by the keeper

## Step 1 - Target tap path

- [x] Record `tap_steps: Vec<(layer, step)>` at the first `plan_hyper` of layers 19/23/27/31/35, before `plan_attn` or `plan_gdn` runs
- [x] `forward_attn_taps(token) -> (logits, taps)` stops at those steps and copies `temps.mixed` (2048 f32) right after the first `plan_hyper`; the existing 8192-wide `forward_tapped` stays untouched for the MTP arm
- [x] The same copies inside `plan_prefill` per chunk token, 128 x 5 x 2048 f32 of chunk buffers (5 MiB)
- [x] Block rows embed from the target table through the same gather (`embed_row_into`), so the anchor row and the mask rows come from one table
- [x] Test: taps are finite and 2048 wide, layer 19 differs from layer 23, and chunk rows are byte-identical to the prefill dump

## Step 2 - Kernels

- [x] `gemm_q8` adds the 8-bit tile beside `gemm_q4`, sharing the 32x32 shape and the group-size function constant; 5/6-bit packing lands with 1.0.7. `cargo xtask bench matrix` measures 6.2 GB/s for `gemm_q4` and 11.5 GB/s for `gemm_q8` at 8192 x 2048, batch 32
- [x] The 8-bit tile matches the host reference on 8-bit rows (`tiled_gemm_serves_eight_bit_rows`); the 4-bit head keeps `gemm_q4`
- [x] `dflash2_rmsnorm`: batched rows, one shared weight, optional residual add (`q4_rmsnorm` reads per-row weights)
- [x] `dflash2_conv`: grouped 2-tap block-local conv, group 16, block 8, `base + delta`, fp32
- [x] `dflash2_attn`: head_dim 128, 16 q heads over 2 kv heads, ungated, context plus in-block causal rows, sliding window (`q4_attn_decode` assumes head_dim 256 and gates its output)
- [x] `dflash2_swiglu` with fp32 output, since the shared `swiglu` writes f16
- [x] Manifest entries and `kernels.lock` digests for every new kernel, with batch 1 and batch 7 both covered

## Step 3 - Draft forward and context KV

- [x] `project_target_hidden` = `hidden_norm(fc(concat 5 taps))` in f32, batched over the block
- [x] Draft ctx KV per layer from `kv_proj_only(projected)`, then `k_norm` and RoPE at absolute positions, fp32, bounded by the 2048 window
- [x] Block inputs `[anchor, MASK x7]` embedded from the target 4-bit group-64 table at positions `m-1..m+6`, own qkv rows appended after ctx
- [x] Accounting rule: ctx covers committed positions below the anchor, and the anchor row is appended at cycle end with the accepted drafts, so no position is written twice
- [x] Host f32 reference of the same forward; the GPU plan agrees to 9.8e-5 absolute (1e-3 relative gate) on a fixed 8-token block

## Step 4 - Selector

- [x] 7 prediction rows through the 4-bit head in one batched pass, padded to the 32-row tile
- [x] Top-16 per row on host from the 7 x 248,320 logits; readback measured 1.40 ms and the walk 1.6 ms
- [x] Lattice score `unary + <pred_codebook[pred] * proj(h), succ_codebook[cand]>` with `proj` the rank-256 `hidden_projection`
- [x] Greedy walk: argmax at slot 0, then per-transition argmax, giving 7 ids
- [x] Test: `walk_lattice` takes the unary winner with a zero projection, and stays inside each row's top-k when the codebooks are zeroed

## Step 5 - Proposer and spec plumbing

- [x] `Dflash2Proposer` implements `Proposer`, returns one `Draft` of 7 tokens with `DraftSource::Block`, truncated to `SpecConfig.depth`
- [x] Taps reach the proposer through `Proposer::observe_taps` instead of `ProposalState`, so n-gram and MTP pay nothing for them
- [x] `SpecDecoder` accumulates taps from what it forwarded since the last propose and hands them over, so the proposer stays stateless about model internals
- [x] Test: `--spec 7` with DFlash2 and `--spec 0` produce byte-identical output on three prompts

## Step 6 - Block verify and recurrent rollback (moved to 1.0.6)

Tracked under `Update 1.0.6 - Step 6 carry-over` and still open there: `forward_block`, `snapshot_recurrent`/`restore_recurrent`, block-verify mode and the rollback test.

The dense GEMM now stages 32 K values per barrier instead of 16, which needs 24.1 KiB of threadgroup memory and therefore the dynamic path: `crates/oxide-metal/src/queue.rs` grew `set_threadgroup_memory`, `Step` and `Builder` carry the request, and `gemm_q4_m64n128_k32d` declares `threadgroup half *tile [[threadgroup(0)]]`. It is 8 ms faster at 512 rows (640.3-640.6 against 647.7-648.7) and 16 ms at 1024 (1244.3-1245.2 against 1259.2-1262.9), bands that do not overlap. A three-stage kstep-8 variant had already lost (662.8-664.6 and 1279.8-1282.5), so the win is fewer barriers at the same stage size rather than deeper prefetch.

The fp16 weight cache is off, and the measurement is a direct kernel A/B rather than an inference from a poisoned model. Feeding a new `gemm_half_m64n128_k32` pre-dequantized half weights, with outputs identical to the packed kernel on every shape, is equal or slower everywhere: in_qkv 1808.4 vs 1771.8 us, in_z 945.9 vs 1009.3, out_proj 1194.1 vs 1291.6, hyper_down 1104.0 vs 1134.5, hyper_up 231.9 vs 245.9, lm_head 49625.5 vs 53466.2 at batch 512. The packed path already runs at 9.5 TFLOP/s of the 13.45 TFLOP/s matrix-unit ceiling this harness measures, so dequantization is not what limits it and 9.6 GB of cache buys nothing. The earlier probe kernels that zero-filled the weight stage and read 348 to 351 ms against 639.5 to 640.6 were measuring something else: the filtered profile puts `moe_gather_q4_m32` at 290.05 ms, and 640.37 minus 290.05 is 350.32, so constant weights drove the activations non-finite, the router counts collapsed to zero and the MoE gather dispatched no groups. Vectorized threadgroup stores on the same tile read 618 to 622 ms at 512 rows but needed a transposed fragment load that returned NaN, so that route is closed too.

Splitting each warp's accumulators into two chains over disjoint K halves is not expressible in MSL: `simdgroup_matrix` has no subscript and no elementwise add, so two accumulator sets cannot be summed without a trip through device or threadgroup memory. The nearest thing that does compile, issuing both K halves' fragment loads before a 32-MMA window (`gemm_q4_m64n128_k32i`), read 645.6 to 664.9 ms at 512 rows and 1247.1 to 1253.8 at 1024 against 640.3 to 640.6 and 1244.3 to 1245.2 for the two-round version, so it was deleted. The fragment loads were already covered by the compiler's schedule, and the wider issue window only added register pressure.

Staging each weight slice once for two row tiles is the last structural idea that looked promising on paper and failed in practice: `gemm_q4_m64n128_k32p` (128 rows by 64 columns, one weight stage feeding a 64x64 warp grid) halves staged bytes per output from 0.0664K to 0.0391K, and read 702.1 to 704.7 ms at 512 rows and 1352.4 to 1357.4 at 1024 against 639.5 to 640.6 and 1245.5 to 1246.2 for the 64x128 tile, so it lost 10% and 8.6% and was deleted. Halving the column tile halves the threadgroup count, and that costs more than the staged traffic saves, which says the kernel is bound by how much math each staged value feeds rather than by how much it stages.

The dense GEMM tile is 64 rows by 128 columns, which is the shape that finally moved the chunk: 710.1 to 713.6 ms at 512 rows became 666.7 to 668.7, and 1334 to 1343 ms at 1024 rows became 1263.7 to 1269.6. The dense family itself dropped from 317 to 238 ms at 512 rows. Two earlier shapes had failed: 128 columns on 128 rows with 512 threads was 741.5 to 743.0 against 710.1 to 713.6 because halving the threadgroup count halves the blocks the 40-core GPU balances, and a 256-thread version of it needed `acc[4][8]` and spilled registers. Halving the rows instead doubles the column tile without growing the per-warp accumulator: eight warps sit on a 2x4 grid of 32x32 corners exactly as before, the staged activation tile is half the size, and each output column is read half as often. The weight stage also takes one 8-byte `uint2` load per row instead of two 4-byte ones, which is the widest vector the 16-value K step allows, since a 16-byte load would need `k0 / 8` to be a multiple of four and it is only a multiple of two.

The batching half of the deferral is done, the verify half is not. `gemm_rows_q4` and `gemm_rows_q8` give each lane four weight rows and eight accumulators, so one weight load feeds every block row instead of one per row. The draft fell from 82.5 to 10.0 ms per cycle (block 4.5 ms, selector 4.5 ms) and the arm rose from 14.8 to 38.5-39.5 tok/s against 92-101 tok/s greedy. It still loses because sequential verification spends one target forward per emitted token at AL 1.71, and a seven-row block verify buys little: a chunked GDN scan keeps only the final state, so a short accept pays for a restore plus a `k+1`-row fixup pass. 1.0.6 spent its budget on batched prefill and grouped MoE instead, so the block verify, the cheaper rollback, the combined ngram+DFlash2 proposer and the acceptance pass stay open, and the speed gate stays open with them.

## Step 7 - CLI, memory, measurement, docs

- [x] `--draft <ngram|dflash2>` typed enum; `dflash2` defaults depth to 7 and resolves the draft directory
- [x] Print draft ms and verify ms per cycle, acceptance length and tokens per cycle per run (head and lattice share one timer, reported as draft)
- [x] Charge draft weights, codebook residency, ctx KV (5 x 2 x 128 x 2048 x 4 B = 10.5 MiB per slot) and tap buffers to the ledger; `model plan --draft` includes the draft and refuses when it does not fit
- [x] `qwen4_dflash2` example mirrors `qwen4_mtp`; wrote `tests/bench/1.0.5.json` and `tests/floors/qwen4-dflash2.json`
- [x] Docs: this section and `CHANGELOG.md`
