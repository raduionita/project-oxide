# 1.0.1 - Qwen4-35B-A3B 4-bit

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Tasks

- [x] 4-bit per-slot kernels and dequant paths ranked by measurement
- [x] `q4_hyper_down` runs two rows per threadgroup as two 128-lane halves, 18.0 to 9.4 us per step
- [x] Fold `q4_router_topk` into `q4_moe_gateup_act`, delete `q4_gemv_inject` and four dead kernels, drop the f16 mirrors
- [x] GEMM microbench warms up once and keeps the best of three, so a cold clock cannot halve the number
- [x] Report quality per byte for the 4-bit arm against the `0.8.0` ladder; the cold default stays 4-bit until a new ladder says otherwise
- [x] PLE n-gram table row cache
- [x] Prefill and decode candidate matrix for 32 GB and 64 GB
- [x] Expert streaming report: SSD bytes/token, host-RAM hit rate, GPU-slot hit rate, eviction churn and p99 stall (Qwen4 256-expert scale measured here; the 512-expert arm stays with `1.2.0` Step 3)
