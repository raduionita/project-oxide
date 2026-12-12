# 1.5.0 - Adapters (LoRA)

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Step 1 gate

Kev-9B's released adapter resolves exactly - r=16, alpha=32, f32, 496 tensors over 24 GDN, 8 attention and 32 MLP layers. A corrupted or base-mismatched adapter refuses with a field-level diff.

## Step 2 gate

a rank-0 adapter and a zero-`lora_B` adapter are bitwise the base; per-module scaling matches the PEFT reference on 192 rows and 3 prompts.

## Step 3 gate

merged and runtime agree within 1e-4 max |Δlogit| with identical top-1 on every covered model and quant; a quantized base serves an adapter without exceeding its resident footprint by more than the adapter's own bytes.

## Step 4 gate

10,000 alternating-adapter requests with zero stale leases and ledger drift ≤ 2%; an evicted adapter reloads byte-identically; cancellation mid-request leaves the adapter resident and consistent.

## Step 5 gate

a prefix cached under adapter A is never served to adapter B (negative test); every interaction path either works or refuses with no silent ignore; adapter-free metrics unchanged.

## Exit gates

- [ ] Merged arm matches the adapter-free reference within fp32 rounding; runtime arm within 1e-4
- [ ] Zero-adapter bitwise equality; base, kind and shape mismatch all refuse
- [ ] Ledger ±2%, no stale leases, no leak over 2,048 tokens with an adapter attached
- [ ] Adapter-free paths unchanged against the `1.3.0` baseline; adapter paths baselined in `tests/bench/1.5.0.json` and gated from it
- [ ] `cargo xtask ci` green
