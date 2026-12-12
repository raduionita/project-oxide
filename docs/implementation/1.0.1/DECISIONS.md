# 1.0.1 - Qwen4-35B-A3B 4-bit

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Tried and reverted

- Paired-block prefetch in `q4_row`: `q4_gemv_batch` 1.90 to 1.81 ms, but `q4_moe_gateup_act` 1.57 to 1.98 ms and `q4_moe_down` 1.20 to 1.61 ms, a net wash. Reverted after ABBA showed no win.
