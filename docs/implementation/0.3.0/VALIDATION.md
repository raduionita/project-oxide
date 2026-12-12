# 0.3.0 - Quantization and kernel framework (4-5 weeks)

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Exit gates (functional; throughput is reported)

- [x] Every quant is functionally correct and its measured throughput is recorded in the matrix (`crates/oxide-ops/tests/quant_kernels.rs`, 10 tests; `tests/bench/0.3.0.json`)
- [x] Claimed-bitwise kernels verified bitwise; reassociated paths gated by a floor file (no kernel claims bitwise equality with the f32 reference; the packing tests assert word-exact codes, and both reassociated paths - KV codecs and golden logits - are gated by `tests/floors/*.json`)
- [x] KV codecs pass their KL floors at 16K/32K/128K (`tests/floors/kv-codecs.json`)
- [x] Default kernel is the registered candidate; speed ranking is reported (gated from 1.3.0) (`tests/bench_registry.rs`: the default is the fastest measured candidate and must match the artifact)
- [x] PSO archive round-trip verified; cold and warm start times reported (1.2 ms → 0.2 ms)
