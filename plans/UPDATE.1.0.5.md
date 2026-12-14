# Update 1.0.5 - DFlash2 draft head

**Status:** done. The head loads and is exact; acceptance is 1.71 tokens per cycle, short of the 3.0 bar.

## Specs

**Goal.** Load and run the DFlash2 block-drafting head for Qwen4: 81 tensors, a tap path, its own kernels, and block verification that stays greedy-exact.

**Head.** `RadixArk/Qwen4-35B-A3B-Dflash2`, 0.74 GiB BF16, 395,158,784 params in 81 tensors, 790,317,568 bytes. Five causal GQA layers at hidden 2048, 16Q/2KV, head_dim 128, intermediate 6,144, sliding window 2,048, RoPE neox theta 1e7, eps 1e-6, block width 8 with mask token 248,077, taps `[19,23,27,31,35]`, selector rank 256 with top-k 16. No embedding and no `lm_head`; both come from the target.

**Scope.** Typed config, explicit tensor names, host quantize to 8-bit group 64, tap capture between the two hyper plans, `gemm_q8`, `dflash2_rmsnorm|conv|attn|swiglu`, block verify.

## Decisions

**Acceptance floor is the measured 1.71, not the card's 3.0.** The card reports 3.008 on MT-Bench and 4.664 pooled for its NVFP4 target. Shipping a floor the arm does not meet would hide the gap.

**Tap identity is inferred** from the SGLang stage capture; a wrong tap lands near AL 1, so the floor is the backstop.

**Lattice edge term stays** even though it is weak on prose (1.71 against 1.50 unary-only), because the head quality is the limiter and the speed work moves to 1.0.6.

## Tasks

All shipped: config, loader, 8-bit weights, tap path, kernels, block verify, floor and bench files.

## Validation

- Loader maps all 81 tensors and 790,317,568 bytes; missing or unknown keys fail.
- Draft forward matches the host reference within 1e-3 relative (9.8e-5 absolute).
- Output identical to plain greedy on three prompts, zero top-1 flips.
- Acceptance 1.71 tokens per cycle on a 48-token prose prompt, three identical runs.
- Draft and context charged to the ledger; admission refuses over budget.
- `cargo xtask ci` green; `tests/bench/1.0.5.json` and `tests/floors/qwen4-dflash2.json` written.

Gates: passed except the 3.0 acceptance bar, recorded as unmet.
