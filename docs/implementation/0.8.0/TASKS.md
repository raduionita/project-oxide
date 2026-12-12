# 0.8.0 - Format freeze, quant ladder and conformance run (3 weeks)

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Steps

- [x] Slab v1: `manifest.json` with `format_version`, per-tensor `(dtype, bits, group_size, packing, byte_offset, byte_length, checksum)`, the per-slot bits descriptor, residency class, and a reserved `capabilities` map (`apple9: row-major f16/bf16 + simdgroup`; `apple10: reserved, unwritten`)
- [x] Encode/parse/verify for every tier; an unknown `format_version`, unknown section or unknown packing refuses with a field-level report, never "ignore and continue"
- [x] Expert record layout: one contiguous page-aligned record per expert with its own checksum and no cross-expert interleave, so a cold read is exactly one `pread` per expert (`ExpertRecord` in `oxide-io::slab`, page/containment/overlap checks, `one_page_aligned_record_holds_each_expert`, `expert_records_hold_their_tensors`, `a_tensor_outside_its_expert_record_is_refused`)
- [x] 6-bit packing finalized with per-tensor tail rules and fuzz coverage: the only tier without an MLX word layout
- [x] Quant quality ladder on a pinned reference layer set: per tier (2/4/6/8 and mixed 2/4) record bytes/weight, unpack cost, top-1, mean KL and NLL delta; commit `tests/bench/quant-ladder.json` (`cargo xtask ladder`)
- [x] Cold-tier policy derived from the ladder: 2-bit cold is the default only where the ladder says the floor survives; the file records which models must ship 4-bit cold (`tests/bench/quant-ladder.json` picks 4-bit cold on both arms: 2-bit mean KL 0.0252 and top-1 loss 1.0000 on the real matrix; `four_bit_cold` lists the two MoE checkpoints)
- [x] `oxide model pack --dry-run` prints the plan, byte totals per tier, the manifest it would write and where each byte lands (`--manifest` prints the body, the record table prints every offset)
- [x] `oxide model import` is **not** part of this update; no foreign container reader is added (backlog in `1.7.x+`)
- [x] Structural fingerprint and registry key cover the execution switches: `use_qk_norm`, attention bias, `hidden_act`, attention window, shared experts, hyper-connection streams, loop count and `rope_theta`; `model_type` stays a recorded label (`GraphFlags` digests into both, and the Qwen3-0.6B checkpoint reports `qk_norm true, act silu, theta 1000000`; a path that omits the digest is refused)
- [x] Fuzz the slab reader at the same 1e6 budget as the existing parsers: 2,000,000 parser cases and 1,000,002 fingerprint cases at seed 20261210, no panic
