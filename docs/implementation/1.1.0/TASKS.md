# 1.1.0 - Qwen3.8-27B

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Step 1 - Fingerprint and variant matrix

- [ ] Verify 64L = 16 attention / 48 recurrent, GQA 24Q/4KV, head_dim 256, hidden size, vocab
- [ ] Quant census: per-module bits/group, detect 2/4/6/8-bit and mixed releases
- [ ] Detect `mtp.*` heads, loop fields, tied embeddings, fine-tune vocab changes
- [ ] Register path ids and fixtures for each supported variant

## Step 2 - Correctness

- [ ] Embedding, GQA (24Q/4KV, head_dim 256), QK-Norm, RoPE/YaRN, SwiGLU
- [ ] GDN layers: depthwise conv1d + delta-rule chunked scan (prefill) + recurrent step (decode), fp32 state
- [ ] Tokenizer + sampler wired; `oxide run` streams
- [ ] Golden logits vs `mlx-lm` on 192 rows × 3 prompts

## Step 3 - Execution, KV and long context

- [ ] Paged KV: 64-token pages, per-layer K/V planes, block table, prefix hash + refcounts
- [ ] KV codec selection (affine 4/8, INT8) with quality floors at 16K/32K/128K
- [ ] Deterministic RNG shared by host and GPU; full sampler set
- [ ] 128K default, smaller contexts opt-in; RAM/context trade-off visible before load
- [ ] Checkpoint/restore and cancellation; no torn KV state

## Step 4 - Performance work (reported until this path's baseline is recorded)

- [ ] Fusions: `rmsnorm_linear`, `rmsnorm_qk`, `qkv_fused_gemv`, `rope_kv_quant_write`, `swiglu`
- [ ] Split-K GEMV and prefill GEMM tuning for the 27B shapes
- [ ] Measured candidate ranking; commit `tests/bench/1.1.0.json`
- [ ] Record decode tok/s, prefill tok/s, TTFT, RSS for 32/64 GB
