# 0.2.0 - Execution core (4 weeks)

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Steps

- [x] Graph IR + executor with static schedules and explicit buffer roles
- [x] Model loader/index over `~/.cache/huggingface/hub` and `~/.oxide/models` (one buffer per shard)
- [x] `ModelFingerprint`: config parse + tensor-header census + quant plan + canonical hash
- [x] Code-path registry, selection report, refusal report (`oxide model plan` integration)
- [x] Generic transformer reference path (dense attention, no GDN/MoE) for tests
- [x] Tokenizer (HF `tokenizer.json`)
- [x] Sampler: greedy, temperature, top-k, top-p, min-p, repetition penalty
- [x] Stop sequences
- [x] Paged KV block table: 64-token pages, prefix hash + refcounts (host)
- [x] Paged KV per-layer K/V planes on GPU
- [x] Deterministic host RNG + stateless derive a GPU kernel can reproduce
- [x] GPU RNG parity kernel test
- [x] `oxide run` with token streaming on the reference path
- [x] Golden harness: `logit_dump`/`logit_compare` wired into tests
