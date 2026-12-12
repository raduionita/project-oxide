# 1.0.4 - 128K context and KV tiering

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Tasks

- [x] Typed context policy: `DEFAULT_CONTEXT` and `MAX_CONTEXT` are 131,072, and a checkpoint that advertises less caps the value
- [x] Remove the private 32K constant from `qwen4_gpu`
- [x] Charge fp32 per KV element on Qwen4 through `kv_element_bytes`, matching the `kv_dim * 4` the plan allocates
- [x] `model plan --ctx 128K` reports the real KV and fits the 32 GB floor
- [x] KV spill to disk for the Qwen4 GPU cache: `spill_kv` writes each live plane prefix through `SpillStore`, `restore_kv` copies it back with a length check
- [x] Live 32K to 128K re-plan that clears the host expert cache first, allocates new KV buffers, swaps them into the same pool slots and restores the prefix
