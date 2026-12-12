# 1.5.0 - Adapters (LoRA)

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Step 1 - Format, keys and validation

- [ ] Read PEFT `adapter_config.json`: `r`, `lora_alpha`, `target_modules`, `bias`, `fan_in_fan_out`, `use_rslora`, `modules_to_save`, `rank_pattern`/`alpha_pattern`, `inference_mode`, `base_model_name_or_path`
- [ ] Read both PEFT packings: `…lora_A.weight`/`…lora_B.weight` (single adapter, `inference_mode`) and `…lora_A.default.weight`/`…lora_B.default.weight`; `A` = `[r, in]`, `B` = `[out, r]`; accept f32, bf16 and f16
- [ ] Read MLX `adapter_config.json` (`rank`, `scale`, `num_layers`) + `adapters.safetensors`; map `scale` onto the same internal scaling; a config carrying `alpha` instead of `scale` is converted, never guessed
- [ ] Refuse: non-safetensors payloads, unknown target modules, shape/rank/dtype mismatch, unpaired A/B, wrong `modules_to_save` shapes, and any base mismatch (architecture, layer count, hidden size, head geometry, vocab, tokenizer hash)
- [ ] Adapter fingerprint = hash of (config, tensor names/shapes/dtypes, base fingerprint); printed by `oxide adapter inspect` and carried in the code-path id

## Step 2 - Attachment points and scaling

- [ ] Attachment points are the **base module decomposition**, not the fused kernel decomposition: `q/k/v/o_proj`, `gate/up/down_proj`, and the GDN `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`
- [ ] A fused kernel (`qkv_fused_gemv`, `in_proj_qkv`) applies each sub-projection's delta after the GEMM, or refuses the adapter; a fused delta applied to the wrong slice is forbidden
- [ ] Scale `s = alpha / r`; rsLoRA `s = alpha / sqrt(r)`; per-module `rank_pattern` and `alpha_pattern`; `bias: none | lora_only | all`
- [ ] fp32 accumulation for `s · B(A x)`; adapter tensors are never quantized; base activation dtype is preserved
- [ ] The checkpoint decides the projection names (`attn_output_gate`, `partial_rotary_factor`, fused `in_proj_qkv`); the adapter attaches to the module the config names, never to a convenient equivalent

## Step 3 - Two execution modes

- [ ] **Merged:** when the base module is resident at 16-bit, fold `W' = W0 + s·B A` once at load; this arm is the reference for the runtime arm
- [ ] **Runtime delta:** when the base is affine 2/4/6/8-bit or shared by more than one adapter, dequantize the tile in the GEMM epilogue and add the delta in fp32; never dequantize the whole base to merge
- [ ] Mode selection is typed, printed by `model plan` and `/status`, and has no environment override
- [ ] A quantized base merges only when the merged weights still fit `max_process` and the user asked for it explicitly; otherwise runtime delta is the only path

## Step 4 - Residency, ledger and switching

- [ ] `AdapterStore` charged to the memory ledger: bytes = Σ r·(in+out)·dtype per targeted module, plus `modules_to_save` and any head tensors
- [ ] Host-resident by default, promoted to a GPU buffer on first use, LRU under a typed cap; adapters are immutable and eviction drops the slot, never writes back
- [ ] Per-request selection: `adapter` field in the OpenAI, Anthropic and Ollama dialects, and `model: "<base>@<adapter>"`; `/v1/models` lists each adapter as a selectable model
- [ ] The scheduler groups rows by adapter; one adapter per request; an unknown or evicted adapter refuses and never falls back to the base
- [ ] Hot-swap leaves no stale `BufferLease`; evicted memory returns to the ledger on the same tick

## Step 5 - Interactions and re-baseline

- [ ] KV prefix-cache key includes the adapter fingerprint; no cross-adapter prefix reuse
- [ ] Speculative decoding: drafter and target share the same adapter set, or the request is refused
- [ ] Expert streaming: an adapter targeting expert weights is refused while those experts stream; a fully resident base may merge it
- [ ] MTP, looped and PLE paths carry the adapter in the fingerprint, or refuse
- [ ] `oxide adapter inspect|add|list|remove`, `oxide model plan --adapter`, adapter id in `/metrics`
- [ ] Re-run the baseline matrix with **no adapter attached** and prove every gated metric is ≥ baseline − 2%; commit `tests/bench/1.5.0.json` including adapter-path rows
