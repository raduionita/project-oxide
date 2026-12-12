# 1.0.6 - Qwen4-35B-A3B 4bit: batched prefill, grouped MoE

**Status:** in progress | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Hard gates

PP >= 1000 tok/s and TG >= 200 tok/s on the 35B A3B 4-bit checkpoint, measured on M3 Max 64 GB. The prefill target was later restated at 2000 tok/s, so 1000 is the floor and 2000 the target. Both are user-set and are not softened; a miss is recorded as a miss with the measured number.
