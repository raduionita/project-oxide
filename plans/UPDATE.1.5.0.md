# Update 1.5.0 - LoRA adapters

**Status:** planned. Starts once the 1.3.0 baseline is tagged; independent of 1.4.0.

## Specs

**Goal.** Serve one base checkpoint with many small task adapters selected per request, without copying base weights and without breaking the 32 GB floor. Training is out of scope; Oxide serves adapters, it does not fit them.

**Formats.** PEFT LoRA and rsLoRA (`adapter_config.json` plus `adapter_model.safetensors`) and MLX LoRA (`adapter_config.json` plus `adapters.safetensors`). DoRA, LoHa, LoCon, DyLoRA, QALoRA and multi-adapter stacking are refused with a typed verdict.

**Placement.** Parsing in `oxide-io::adapter`, rank-update kernels in `oxide-ops`, `AdapterStore` and selection in `oxide-engine::adapter`, CLI verbs in `oxide-cli`, request field in `oxide-serve`. No new crate.

## Decisions

None recorded separately. The adapter-free path must be proven unchanged before any adapter work lands.

## Tasks

1. **Format, keys, validation.** Read the PEFT config: `r`, `lora_alpha`, `target_modules`, `bias`, `fan_in_fan_out`, `use_rslora`, `modules_to_save`, `rank_pattern`, `alpha_pattern`, `inference_mode` and `base_model_name_or_path`. Accept both packings (`lora_A.weight`/`lora_B.weight` and the `.default.` form) with `A = [r, in]`, `B = [out, r]` in f32, bf16 or f16. Read the MLX config (`rank`, `scale`, `num_layers`), converting `alpha` to `scale` rather than guessing. Refuse non-safetensors payloads, unknown modules, shape, rank or dtype mismatches, unpaired A/B, wrong `modules_to_save` shapes and any base mismatch. Fingerprint the adapter over config, tensor names, shapes, dtypes and base fingerprint.
2. **Attachment and scaling.** Attach to the base module decomposition (`q/k/v/o_proj`, `gate/up/down_proj`, GDN `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`), not the fused kernel decomposition. A fused kernel applies each sub-projection's delta after the GEMM or refuses; a delta applied to the wrong slice is forbidden. Scale `alpha / r`, rsLoRA `alpha / sqrt(r)`, per-module patterns, and the three bias modes. fp32 accumulation of `s B(A x)`; adapter tensors are never quantized and the base activation dtype is preserved. The checkpoint decides the projection names.
3. **Two execution modes.** Merged folds `W' = W0 + s B A` once at load when the base module is resident at 16-bit, and is the reference arm. Runtime delta dequantizes the tile in the GEMM epilogue and adds the delta in fp32 for affine 2/4/6/8-bit bases or shared adapters; never dequantize the whole base to merge. Mode selection is typed, printed by `model plan` and `/status`, with no environment override. A quantized base merges only when the merged weights still fit `max_process` and the user asked explicitly.
4. **Residency and switching.** `AdapterStore` charged to the ledger at `sum(r * (in + out) * dtype)` per targeted module plus `modules_to_save` and head tensors. Host-resident by default, promoted on first use, LRU under a typed cap, immutable, and eviction never writes back. Per-request selection in all three dialects and as `model: "<base>@<adapter>"`, with `/v1/models` listing each adapter. The scheduler groups rows by adapter; one adapter per request; unknown or evicted adapters refuse and never fall back to the base. Hot-swap leaves no stale lease and returns evicted memory on the same tick.
5. **Interactions and re-baseline.** The KV prefix key includes the adapter fingerprint. Drafter and target share the adapter set or the request refuses. An adapter targeting streamed experts is refused while they stream; a fully resident base may merge it. MTP, looped and PLE paths carry the adapter in the fingerprint or refuse. Add `oxide adapter inspect|add|list|remove`, `model plan --adapter` and the adapter id in `/metrics`. Re-run the baseline with no adapter and prove every gated metric at or above baseline minus 2%, then commit `tests/bench/1.5.0.json` with the adapter rows.

## Validation

- Kev-9B's released adapter resolves exactly: r=16, alpha=32, f32, 496 tensors over 24 GDN, 8 attention and 32 MLP layers. Corrupt or base-mismatched adapters refuse with a field-level diff.
- A rank-0 adapter and a zero-`lora_B` adapter are bitwise the base; per-module scaling matches the PEFT reference on 192 rows and 3 prompts.
- Merged and runtime agree within 1e-4 max logit delta with identical top-1 on every covered model and quant; a quantized base serves an adapter without exceeding its footprint by more than the adapter bytes.
- 10,000 alternating-adapter requests leave zero stale leases and at most 2% ledger drift; an evicted adapter reloads byte-identically; cancellation mid-request leaves the adapter resident and consistent.
- A prefix cached under adapter A is never served to adapter B; every interaction either works or refuses with no silent ignore; adapter-free metrics unchanged.
- Exit gates: [ ] merged arm matches the adapter-free reference within fp32 rounding and runtime within 1e-4; [ ] zero-adapter bitwise equality and all mismatch refusals; [ ] ledger within 2% with no leak over 2,048 tokens; [ ] adapter-free paths unchanged against 1.3.0 and adapter paths baselined in `tests/bench/1.5.0.json`; [ ] `cargo xtask ci` green.
