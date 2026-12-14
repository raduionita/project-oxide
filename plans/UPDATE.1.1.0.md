# Update 1.1.0 - Qwen3.8-27B dense hybrid

**Status:** planned. Second model family, report-only until its baseline exists.

## Specs

**Family.** Qwen3.8 dense hybrid (attention plus GDN). Path id `dense-gdn/affine{2,4,6,8}@apple{9,10}/vN`.

**Known structure.** 64 layers as 16 attention and 48 recurrent, GQA 24Q/4KV, head_dim 256, about 25.9B parameters, 17.0 GiB at 4-bit.

**Variants covered.** MLX 2/4/6/8-bit releases; fine-tunes, abliterated and re-uploads with the same architecture and vocab; MTP checkpoints ([1.1.1](UPDATE.1.1.1.md)); Looped-Qwen3.8-27B as the separate `dense-gdn-loop` variant ([1.1.3](UPDATE.1.1.3.md)).

**Why second.** It adds no new machinery: the same GDN path on a 64-layer dense schedule with no experts, no PLE and no routing. Landing it second gives the memory contract and the streaming scheduler a simpler second consumer before Flash-Next adds 512-expert scale, and keeps a dense reference arm for later comparisons.

**Builds on.** 1.0.0's GDN kernels, memory contract and streaming scheduler, with no expert stores.

**Speed policy.** Correctness, tests, leaks and no harmful changes gate this update. Performance is measured and reported, not gated, until this path has its own baseline. Qwen4 is gated in [1.0.6](UPDATE.1.0.6.md) and that does not move.

## Decisions

No update-specific decisions. Inherits the artifact policy: read upstream distributions directly, never convert or repack.

## Tasks

1. **Fingerprint and variant matrix.** Verify 64 layers as 16 attention and 48 recurrent, GQA 24Q/4KV, head_dim 256, hidden size and vocab. Run a per-module quant census for 2/4/6/8-bit and mixed releases. Detect `mtp.*` heads, loop fields, tied embeddings and fine-tune vocab changes. Register a path id and fixture per supported variant.
2. **Correctness.** Embedding, GQA, QK-Norm, RoPE/YaRN and SwiGLU. GDN as depthwise conv1d plus a delta-rule chunked scan for prefill and a recurrent step for decode, fp32 state. Tokenizer and sampler wired so `oxide run` streams. Golden logits against `mlx-lm` on 192 rows across 3 prompts.
3. **Execution, KV and long context.** Paged KV at 64-token pages with per-layer K/V planes, block table, prefix hash and refcounts. KV codec selection (affine 4/8, INT8) with floors at 16K/32K/128K. Deterministic host and GPU RNG plus the full sampler set. 128K default, tighter contexts opt-in, RAM/context trade-off visible before load. Checkpoint/restore and cancellation with no torn KV.
4. **Performance, reported until the baseline is recorded.** Fusions: `rmsnorm_linear`, `rmsnorm_qk`, `qkv_fused_gemv`, `rope_kv_quant_write`, `swiglu`. Split-K GEMV and prefill GEMM tuning for the 27B shapes. Measured candidate ranking. `tests/bench/1.1.0.json` with decode tok/s, prefill tok/s, TTFT and RSS for 32 and 64 GB.

## Validation

Step gates:

- Every supported release resolves to a registered path; anything else refuses with a mismatch report.
- Quality: top-1 at least 99.5%, mean KL at most 1e-3, 200-token greedy byte-identical on 8 prompts, every sampler mode covered.
- Cached and uncached prefix logits identical; a 128K run completes with correct logits; ledger closes within 2%; no stale leases or KV pages; over-budget models refuse.
- Speed: matrix committed and the correct path selected. Fastest-path and no-regression gates activate once this path has a recorded baseline.

Exit gates:

- [ ] All supported variants pass their floors; `tests/bench/1.1.0.json` committed.
- [ ] `model plan` within 15% of measured for 32 and 64 GB.
- [ ] Correct path selected with no fallback on M3 Max and M5.
- [ ] Leak checks: RSS stable over 2,048 decode tokens; KV and buffer refcounts balance.
- [ ] No harmful changes: Qwen4 tests, floors and streaming metrics stay green.
- [ ] `cargo xtask ci` green.
