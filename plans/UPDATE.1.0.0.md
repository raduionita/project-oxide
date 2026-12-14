# Update 1.0.0 - Qwen4-35B-A3B base path

**Status:** done. First real model on the native path.

## Specs

**Goal.** Run Qwen4-35B-A3B correctly on the project's own GPU path: memory contract, fingerprint, attention plus GDN recurrence, MoE routing, PLE, hyper-connections and golden logits.

**Structure.** 40 layers as ten repetitions of three GDN layers and one attention layer, 256 experts with top-8 routing plus a shared expert, head_dim 256, hidden 2048, vocab 248,320, PLE about 10.7 GiB, hyper-connections. Path id `moe256x8-gdn/hc4+ple/affine{2,4,6,8}-mixed@apple{9,10}/vN`; this update validates `affine4` only.

**Scope.** Per-family residency strategy; typed `MemoryLimits`; `model plan` floors, caps and refusal; fingerprint and quant plan; router, grouped MoE, hyper mix, GQA attention, GDN recurrence and chunked scan; PLE streaming; expert store, arena, host cache, prefetch and slot tables; two-command-buffer submission.

## Decisions

**[S] Slab framing.** This update streamed experts from a slab manifest. The current objective reads the upstream artifact directly and prohibits a repacked copy (root `ARCHITECTURE.md` section 2). The streaming machinery is still the shipped mechanism; the artifact source is not.

## Tasks

All shipped. Highlights:

- Memory contract: `ResidencyStrategy` per family, each store with a floor and cap; dense fallback streamed at bitwise-equal logits; `max_process` and optional `max_metal` from `os_proc_available_memory` and Metal's recommendation, less a typed reserve; refuse before load.
- Correctness: deterministic `moe_plan`, grouped gather and reduce, hyper mix, attention stack, GDN recurrence and chunked scan, PLE host cache, golden logits.
- Expert streaming: 16 KiB pages, `slot_of` tables, per-expert slices, 32 `pread` readers with `F_NOCACHE`, 3-slot dense ring, event-ordered uploads, ARC host cache, streamed loader, router-aware prefetch, EMA and Markov predictor, expert-aware prefill chunking, admission control.
- Submission: two command buffers per token, first 40 steps committed early; one `set_buffers` per run of steps.

## Validation

M3 Max 40c / 64 GB, 4-bit, 32K context:

- Decode: 557 dispatches per token (364 GEMV, 193 elementwise) in one submission across two command buffers. Five runs 9.37-9.84 ms, median 9.72 ms = **102.9 tok/s**; device 9.09-9.43 ms; CPU encode 0.25-0.32 ms.
- 1,737 MB of weights per token, 185 GB/s effective (46% of peak); GEMV class about 204 GB/s (51%); in-plan `lm_head` 196 GB/s against 320 GB/s microbench. Bandwidth floor 4.34 ms.
- Quality: mean KL 5.5e-11, p99 5.5e-10, NLL delta -9.2e-7, zero top-1 flips over 24 positions on three prose prompts, 24-token greedy continuation token-identical, worst logit difference 9.2e-5.
- Soak: 2,048 tokens, best 92.7, median 88.1, worst 82.8 tok/s; resident 21.1 GB with 21.8 GB available.
- Expert streaming: 8-slot arm derives a 1,029 MiB ARC cache, 2880/2880 second-round hits, zero evictions, decode 314.4 to 31.3 ms; 4-slot load 6.97 GB peak against about 21 GB resident; predictor 16.1% top-1 against a 0.4% random baseline; 420 prefill groups at 32 slots; a refused read leaves the in-flight counter at zero.
- Ledger closes: weights 1,763 + KV 1,280 + scratch 151 + cache 540 = 3,734 MiB against a 4,258,729,560-byte peak under an 8 GiB cap.
- `cargo xtask ci` green.

Gates: all passed. Plan within 15% of measured, leak checks clean, correct path selected with no fallback.
