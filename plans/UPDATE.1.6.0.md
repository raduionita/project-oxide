# Update 1.6.0 - Decision models

**Status:** planned, backlog.

## Specs

**Goal.** Run typed-decision models natively: a state and a fixed set of questions go in, one calibrated probability distribution per question comes out in a single prefill. No sampler, no generated text, no decode loop and no KV growth after scoring.

**Targets.** Kev-27B (Qwen3.8-27B full weights), Kev-9B/4B (Qwen3.5 base plus r16 adapter plus pointer head), Clef (Qwen3.8-27B plus joint schema head), Clef-flash (Qwen3.5-9B plus joint head), and Laya `typed-decisions` and `multilingual` (ModernBERT encoder). Text and JSON states only.

**Out of scope.** Images, video, audio, `box`/`locate`, Laya Vega and hosting Jev. A decision model never falls back to generative decode, a remote model is never presented as local, and Jev supplies the wire contract only.

**Placement.** Family definitions in `oxide-models`, the prefill-only graph in `oxide-engine`, the torch-archive reader in `oxide-io::torch`, endpoint and wire types in `oxide-serve`. No new crate.

## Decisions

None recorded separately.

## Tasks

0. **Qwen3.5 dense variants.** Register the 9B (hidden 4096, 32 layers, 16 linear key heads, 32 linear value heads, 12288 FFN) and 4B variants the decision checkpoints need; 0.8B only if its config resolves to the same family. Same 3:1 attention schedule and `full_attention_interval: 4` as 1.0.0. The fingerprint covers `attn_output_gate`, `partial_rotary_factor` and `mrope_*`. Vision towers are skipped and recorded; a text-only load must not silently drop a tensor the text path needs. Floors, fixtures and a path id per variant.
1. **Wire protocol.** `POST /v1/systemone`, `/v1/systemone/permute` (n 1-64, default 6), `/v1/systemone/separate` and `GET /v1/models` with cards. `noul` returns `noul`; `choice` returns choice, confidence and probabilities; `score` returns mean score, confidence, legend and probabilities; 1-255 options. Reference confidence formulas: choice `(p_max - 1/K)/(1 - 1/K)`, 1 when K=1; score `max(0, 1 - E|level - mode| / D)` with `D` the mean distance of a uniform distribution from its middle. Usage counts input and answer tokens, not generated tokens. Limits are per-checkpoint manifest fields: state, per-question and max length. A `422` carries the measured count and the limit, nesting deeper than 32 is refused, and no path truncates silently.
2. **Execution shape.** Prefill-only graph. Per-question rows from a shared state cache: KV and GDN conv/scan state refcounted like a prefix, positions restarted after the state. A packed row with an attention mask only on attention-only bases; on GDN bases the mask is not trusted and each question is its own row. A bounded row budget per forward pass. Cooperative cancellation leaves no torn state, and a wiped cache cannot return a partial answer.
3. **Encoding and heads.** Port each checkpoint's record encoding from its published template: markers, delimiter escaping, padding and truncation-free limits, with the template hash in the fingerprint. Kev pointer head scores `</opt>` hidden state against the question's `<decide>` state with per-question softmax and checkpoint temperature. Clef joint schema head: 4-layer routing head (width 1024, 16 heads, ff 4096, 2 routing layers) over final hidden states, one logit per allowed option. Laya head: mean-pooled encoder classifier over its own tokenizer. A generic option-scoring path covers future checkpoints on the same contract.
4. **Encoder path (Laya).** Bidirectional attention with no causal mask and no KV cache, alternating global and sliding layers, mean pooling, 512-8,192 tokens. Both checkpoints, with the language router an explicit typed choice. No KV pages, one activation arena; a 421M f16 model loads and answers inside the 32 GB floor with room to spare.
5. **Trusted `head.pt` loading.** Restricted torch archive reader in `oxide-io::torch`: zip container only, whitelist-only unpickler, raw storages, size/alignment/shape checks, legacy pickle refused, no arbitrary globals, no code execution. Fuzz it with the safetensors and fingerprint parsers. A safetensors conversion path exists, but the restricted reader is the default. Training artefacts such as `interpolation.json` are ignored, never interpreted.
6. **Calibration and quality.** Per-checkpoint temperature plus an explicit `raw` mode. Laya `prediction_set`, `abstain`, `unbound` and `route` as typed optional fields. Accuracy, Brier and ECE floors per model under `tests/floors/<model>-decision.json`. The same request yields bitwise-identical probabilities. Positive and negative question-isolation probes, including contradictory option sets.

## Validation

- Each variant resolves to a registered path with no fallback and passes its logit floor; a text-only load matches the reference text-only forward pass.
- Golden JSON for all three answer types and every 422 case; a Jev or Kev client works unchanged; chat endpoints refuse a decision model and `/v1/systemone` refuses a generative one, by type.
- Packed and separate agree within 1e-6; question order changes no distribution; answers do not depend on how questions were split; a long state with many questions stays inside the load estimate.
- Each head matches its Python reference within 1e-4 on a committed fixture; no head can emit free-form text; a head/checkpoint mismatch refuses at load.
- Laya matches its reference on 200 held-out items; zero KV pages allocated; resident footprint within 15% of the estimate.
- Fuzz clean; a crafted archive cannot escape the whitelist; conversion and direct load produce byte-identical tensors.
- Determinism and permutation invariance hold; isolation probes cannot leak between questions; accuracy, Brier and ECE stay inside their floors.
- Exit gates: [ ] all targets answer every question type with no generation path; [ ] decision paths baselined in `tests/bench/1.6.0.json` and generative paths unchanged against 1.5.0; [ ] `model plan` within 15% for each checkpoint; [ ] no regression in CLI, TUI, GUI or any generative path; [ ] `cargo xtask ci` green.
