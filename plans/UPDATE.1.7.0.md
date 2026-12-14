# Update 1.7.0 - Future models and architecture expansion

**Status:** backlog. The numbering scheme and onboarding contract for anything after 1.6.0.

## Specs

Every new architecture gets its own `1.x.0` release starting at 1.7.0. `1.3.x` is optimization, `1.4.x` the agent terminal, `1.5.x` adapters and `1.6.x` decision models. Every new variant (fine-tune, quant, re-upload) is a patch update in its parent release and is handled by fingerprint plus quant dispatch.

## Decisions

None recorded separately. Inherits the artifact policy: a new quant mode is usable only if an upstream distribution exists and the kernels decode it on the fly.

## Tasks

Onboarding protocol, required for every new model release:

1. **Census.** Fetch `config.json` and safetensors headers; run `oxide model plan` to emit the fingerprint and unmatched fields.
2. **Path spec.** Layer schedule, attention and recurrent rules, routing and state layout, quant plan, KV plan, streaming policy.
3. **Kernel map.** Which existing kernels compose the path, which new kernels are required and why the shared ones cannot reach the envelope.
4. **Envelope.** Measured ceiling and target tok/s, TTFT, hit rate and stalls for 32 and 64 GB, reported not gated.
5. **Floors.** Reference logits, top-1 and KL bounds, greedy checks.
6. **Registration.** Path id, fixtures, bench matrix entry.
7. **Functional gate.** Floors green, correct path with no fallback, no leaks, ledger within 2%, refusal on unsupported input, no regression on covered models.
8. **Speed policy.** Once the first baseline is committed, the 1.3.0 no-regression and fastest-path gates apply to every later change.

Backlog, not committed:

| Candidate | Trigger | Slot |
|---|---|---|
| Another Qwen4 size or A-variant | new expert count or layer schedule | new `1.x.0` |
| Looped-Qwen variants | loop fields in the fingerprint | structural patch in 1.0/1.1/1.2 |
| DeepSeek-style MLA | new attention and state layout | new `1.x.0` |
| Llama, Mistral, Gemma families | new architecture | new `1.x.0` |
| New Apple GPU family (M6+) | new `gpu_family` | kernel matrix plus every model re-validated |
| New quant mode (MXFP4, NVFP4) | an upstream artifact to read directly | new reader or kernel, never an import container |
| M5 tensor-op weight tier | a real M5 measurement proving the integer config and the prefill gain | additive `capabilities` section plus model patches |
| Checkpoint import | a checkpoint a user needs that cannot be read directly | `[S]` conversion is prohibited; write a direct reader for the distribution the user has |
| Alternative cold-tier codecs (AQLM, QTIP) | the 2-bit affine cold tier measured as the streaming bottleneck | `1.3.x` experiment only |
| Core ML export for decision models | explicit opt-in, ANE wanted without touching the engine | `1.6.x` separate path, never the default |
| Adapter kinds beyond PEFT LoRA | DoRA, LoHa/LoCon or adapter stacking requested | `1.5.x` or a new `1.x.0` |
| Multimodal decision models | vision and audio open in v1 scope | new `1.x.0` after they land |
| Laya Vega engine | Vega weights published as safetensors | new `1.x.0` |
| Remote decision providers (Jev, Workers AI, OpenRouter) | explicit opt-in | never the default, separate path |
| Notarized distribution | Apple Developer Program plus Developer ID Application certificate | 0.6.x packaging follow-up |

## Validation

No measurements were recorded separately. The one concrete state is the deferred packaging row:

`cargo xtask package --version 0.7.0` builds `target/package/Oxide-0.7.0.dmg` (sha256 `1be45f5c87fbed2d36bf894f0d3fc18497d316e9241d512e7a56faa89e5ea6e6`), signs the app ad-hoc with hardened runtime (`codesign --verify --deep --strict` reports valid on disk and satisfies the Designated Requirement), and writes `target/package/oxide.rb`. The `--notarize --keychain-profile <profile> --team-id <team>` path needs a paid Apple Developer account, a Developer ID Application certificate and a stored `notarytool` profile. Until then the artifact is explicitly ad-hoc signed, not notarized, and not advertised for distribution.
