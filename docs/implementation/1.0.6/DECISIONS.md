# 1.0.6 - Qwen4-35B-A3B 4bit: batched prefill, grouped MoE

**Status:** in progress | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Why the gates do not close

`simd_peak` (pure fp16 MMA, no traffic) measures 13.46 to 13.48 TFLOP/s at 640 threadgroups. The plan is about 154 MFLOP per token per layer over 40 layers, 6.15 GFLOP/token: hyper 25.4, GDN 69 at 0.75 of the layers, attention 18.9, routed MoE 50.3, shared 6.3, router 1.0. PP 1000 needs 6.15 TFLOP/s, 46% of the pipe; PP 2000 needs 12.3 TFLOP/s, 91% of it, with no budget left for traffic or launch cost. The measured arm runs at 3.7 TFLOP/s, 27% of the pipe, and the dense kernel alone tops out at 9.0 TFLOP/s, so 2000 is not reachable on this GPU at any tuning level.

TG is kernel-time bound, not launch bound. Decode streams about 1.89 GB of weights per
token, counted from the safetensors headers with the routed experts at top-8 of 256. At
the 400 GB/s hardware peak that is 4.7 ms, 212 tok/s; at the best measured kernel rate of
350 GB/s it is 5.4 ms, 185 tok/s. The step is 9.1 ms of GPU time against 0.22 ms of
encode, so the work left is bandwidth and per-dispatch tax, not the command buffer. TG
200 needs either fewer bytes per token or several tokens per weight read; only block
verify does the second, and it is the Step 6 carry-over.

## Attention reads one key and value row for four queries

At 32k context the chunk profile is no longer about weights: of a 232.12 s pass,
`q4_attn_decode_rows` took 194.16 s (83.6%), against 14.03 s for `moe_gather_q4_n128`,
13.46 s for `gemm_q4_m64n128_k32d` and 3.26 s for `q4_gdn_scan`. Attention is the only
context-scaling term, so it was the only lever left. The kernel now runs four rows per
threadgroup (grid `[rows.div_ceil(4), heads]`, `p[7]` carries the row count) and loads the
key and value row once per position as two `float4` each, then every live row reuses those
registers for its own dot and online-softmax update. Each row keeps the position stride of
8 and the reference's dot and merge order, so the only change is where the value operand
comes from.

| arm (512 rows) | 8192 ctx | 32768 ctx | output vs old kernel |
|----------------|----------|-----------|----------------------|
| old `q4_attn_decode_rows` | 65.8-68.2 ms | 836.4-869.9 ms | reference |
| loads vectorized only (`_v2`) | 66.4-92.0 | 843-878 | bitwise equal, no win |
| two positions in flight (`_v3`) | 58.2-58.8 | 557-601 | `diff worst 4.4e-8` |
| four rows per group (`_v4`) | 34.4-54.8 | 215-240 | `diff worst 1.5e-10` |

The four-row kernel halves the 8k figure and takes a quarter off 32k, which moves the whole
curve: `qwen4_pp` at 4096/8192/16384/32768 tokens went 638.1/527.4/282.3/103.6 to
675.6/591.7/425.5/216.8 tok/s (6.06/13.84/38.51/151.16 s), and 32k is 2.1x faster than
the same box measured the run before.

Two things had to be measured rather than assumed. First, keeping the query in a register
array (`float q[4][8]`) before the scan silently changed results once a warp covered two
positions, and reading the query back through a device pointer per row fixed it. Second,
the value operand is the sensitive one: hoisting it into registers lets MSL pick a
different FMA contraction for `acc = acc*correction + weight*v`, which is exactly 1 ulp
(`diff 342 worst 9.313e-10` at 9 positions, 1.49 M elements at 512 rows). Every source
trick to keep the hoist and the old rounding failed, including `#pragma clang fp
contract(off)`, which made it 2 ulp. Reading the values through the device pointer inside
each row keeps bit equality but re-issues four loads per position and is 531.85 ms at 32k
(1.6x) and 111.43 ms at 8k, slower than the kernel it replaces below ~24k, so it was not
kept.

The visible cost is that prefill logits move: `qwen4_logits batch 16` now prints
`220 14.831436` where it printed `220 14.923889`, same top-1, and `batch 512` keeps
`220` as top-1 with the value 20.43 to 20.55. That is 1 ulp of attention output turned
into a few percent after 40 layers of discrete routing, not a logic difference.
`qwen4_verify 512 200 30 check` still matches over 224 tokens (tps 216.7) and spec
acceptance is 252/252, so no generated token changes. The floor cannot arbitrate this:
`tests/floors/qwen4-35b-a3b.json` is measured through `model.forward` one token at a time,
so it never dispatches more than one attention row and is bit-identical for both arms. A
batched prefill floor, which needs a batched CPU reference arm, is still open.
