# 1.7.0 - Future models and architecture expansion

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Status note

Planned backlog. Any entry below that implies converting, importing or re-quantizing a checkpoint
into a new container conflicts with the current artifact policy and is marked `[S]`; the permitted
form is a direct reader for an existing upstream distribution.

## Onboarding protocol (required for a new model release)

1. **Census:** fetch `config.json` + safetensors headers; run `oxide model plan` to emit the fingerprint and unmatched fields.
2. **Path spec:** layer schedule, attention/recurrent rules, routing/state layout, quant plan, KV plan, streaming policy.
3. **Kernel map:** which existing kernels compose the path; which new kernels are required and why the shared ones cannot reach the envelope.
4. **Envelope:** measured ceiling and target tok/s, TTFT, hit rate, stalls for 32 GB and 64 GB (reported, not gated).
5. **Floors:** reference logits, top-1/KL bounds, greedy checks.
6. **Registration:** path id, fixtures, bench matrix entry.
7. **Functional gate:** floors green; correct path selected with no fallback; no leaks; ledger within ±2%; refusal on unsupported; no regression on previously covered models.
8. **Speed policy:** once the model's first baseline is committed, the `1.3.0` no-regression and fastest-path gates apply to every later change.

## Backlog (not committed)

| Candidate | Trigger | Update |
|---|---|---|
| Another Qwen4 size / A-variant | new expert count or layer schedule | new `1.x.0` |
| Looped-Qwen variants | loop fields in fingerprint | structural variant patch in 1.0/1.1/1.2 |
| DeepSeek-style MLA | new attention/state layout | new `1.x.0` |
| Llama / Mistral / Gemma families | new architecture | new `1.x.0` |
| New Apple GPU family (M6+) | new `gpu_family` | `0.x` kernel matrix + every model re-validated |
| New quant mode (e.g. MXFP4/NVFP4) | a runtime math unit that consumes it, or a real upstream distribution to read directly | `[S]` the old "import only through `oxide model import`" wording implied a new container; a quant mode is only usable if an upstream artifact exists and the kernels decode it on the fly |
| M5 tensor-op weight tier (`matmul2d`: pre-tiled `f16`/`bf16`, optionally `i8` + group scales) | a real M5 measurement proving the integer config exists and the prefill gain is real | additive `capabilities` section + per-model patches |
| Checkpoint import (`oxide model import` from `compressed-tensors` / MXFP4 / NVFP4) | a checkpoint a user needs that cannot be read directly | `[S]` conversion of an existing checkpoint is prohibited by the current artifact policy; replace with a direct reader for the distribution the user actually has |
| Alternative cold-tier codecs (AQLM, QTIP) | the 2-bit affine cold tier is measured as the streaming bottleneck | `1.3.x` experiment only |
| Optional Core ML export for decision models | explicit opt-in; ANE wanted without touching the engine | `1.6.x` separate path, never the default |
| Adapter kinds: DoRA, LoHa/LoCon, adapter stacking | adapter format beyond PEFT LoRA | `1.5.x` or a new `1.x.0` |
| Multimodal decision models (Clef images/video, Laya media) | vision/audio opened from v1 scope | new `1.x.0` after vision and audio land |
| Laya Vega engine (frozen reader + physics engine) | Vega weights published as safetensors | new `1.x.0` |
| Remote decision providers (Jev, Workers AI, OpenRouter) | explicit opt-in requested | never a default; separate code path |
| Notarized distribution: Developer ID, notarization/stapling, Homebrew cask | Apple Developer Program membership + Developer ID Application certificate | `0.6.x` packaging follow-up |

**Deferred packaging status (2026-12-09).** `cargo xtask package --version 0.7.0` is implemented and was measured on this machine: it builds `target/package/Oxide-0.7.0.dmg` (sha256 `1be45f5c87fbed2d36bf894f0d3fc18497d316e9241d512e7a56faa89e5ea6e6`), signs the app ad-hoc with hardened runtime (`codesign --verify --deep --strict` = "valid on disk / satisfies its Designated Requirement"), and writes the cask `target/package/oxide.rb`. The Apple-dependent half is the `--notarize --keychain-profile <profile> --team-id <team>` path; it needs a paid Apple Developer account, a Developer ID Application certificate, and a stored `notarytool` profile. Until then, the artifact is explicitly ad-hoc signed, not notarized, and is not advertised for distribution.
