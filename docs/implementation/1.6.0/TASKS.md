# 1.6.0 - Decision models (System One)

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Step 0 - Qwen3.5 dense variant registration

- [ ] Register the `qwen3_5_text` dense variants the decision checkpoints need: 9B (hidden 4096, 32L, 16 linear key heads, 32 linear value heads, 12288 FFN) and 4B; 0.8B only if its config resolves to the same path family, otherwise it moves to `1.7.x+`
- [ ] Same 3:1 linear/full attention schedule and `full_attention_interval: 4` as `1.0.0`; fingerprint covers `attn_output_gate`, `partial_rotary_factor` and `mrope_*`
- [ ] Vision towers present in these checkpoints are skipped and recorded in the fingerprint; a text-only load must not silently drop a tensor the text path needs
- [ ] Floors, fixtures and a registered path id per variant

## Step 1 - Wire protocol

- [ ] `POST /v1/systemone`, `/v1/systemone/permute` (n 1–64, default 6), `/v1/systemone/separate`, `GET /v1/models` with model cards
- [ ] `noul` → `noul`; `choice` → `choice`, `confidence`, `probabilities`; `score` → mean `score`, `confidence`, `legend`, `probabilities`; 1–255 options
- [ ] Reference confidence formulas: choice `(p_max − 1/K)/(1 − 1/K)`, 1 when K=1; score `max(0, 1 − E|level − mode| / D)` with `D` the mean distance of a uniform distribution from its middle
- [ ] `usage` carries input tokens and answers tokens (serialized answers, not generated tokens); `latency_ms`
- [ ] Limits are per-checkpoint manifest fields, not constants: state limit, per-question limit, max length. `422` carries the measured count and the limit; nesting deeper than 32 is refused
- [ ] No silent truncation on any path; `truncated` and `state_tokens_used` appear only when an explicit opt-in mode is used

## Step 2 - Execution shape

- [ ] Prefill-only graph; no sampler, no decode loop, no KV growth after scoring
- [ ] Per-question rows from a shared state cache: KV **and** GDN conv/scan state are carried and refcounted exactly like a prefix; positions restart after the state
- [ ] A packed row with an attention mask only when the base is attention-only; on GDN bases the mask is not trusted and each question is its own row
- [ ] A bounded row budget per forward pass so memory does not grow with question count
- [ ] Cancellation is cooperative and leaves no torn state; a wiped state cache cannot return a partial answer

## Step 3 - Encoding and heads

- [ ] Port each checkpoint's own record encoding from its published template: state/question/option/decide markers, delimiter escaping, padding, truncation-free limits; template hash joins the fingerprint
- [ ] Kev pointer head: `</opt>` hidden state scored against the question's `<decide>` hidden state, per-question softmax, checkpoint temperature
- [ ] Clef joint schema head: 4-layer routing head (width 1024, 16 heads, ff 4096, 2 routing layers) over final hidden states, one logit per allowed option, per-question softmax
- [ ] Laya head: mean-pooled encoder classifier over its own tokenizer
- [ ] Generic option-scoring path for future checkpoints that follow the same contract

## Step 4 - Encoder path (Laya)

- [ ] Bidirectional attention with no causal mask and no KV cache; alternating global and sliding layers (`global_attn_every_n_layers`), mean pooling, 512–8,192 tokens
- [ ] `typed-decisions` and `multilingual` checkpoints; the language router is an explicit typed choice, never a hidden default
- [ ] Memory: no KV pages, one activation arena; a 421M f16 model must load and answer inside the 32 GB floor with room to spare

## Step 5 - Trusted loading of `head.pt`

- [ ] Restricted torch archive reader in `oxide-io::torch`: zip container only, whitelist-only unpickler (`_rebuild_tensor_v2`, `OrderedDict`, raw storages), size/alignment/shape checks, legacy pickle protocol refused, no arbitrary globals, no code execution
- [ ] Fuzz the reader alongside the existing safetensors and fingerprint parsers
- [ ] A safetensors conversion path exists, but the restricted reader is the supported default
- [ ] Training artefacts such as `interpolation.json` are ignored, never interpreted

## Step 6 - Calibration, abstention and quality gates

- [ ] Per-checkpoint temperature; explicit `raw` mode that returns uncalibrated probabilities
- [ ] Laya `prediction_set`, `abstain`, `unbound` and `route` surfaced as typed optional fields
- [ ] Accuracy, Brier and ECE floors per model under `tests/floors/<model>-decision.json`; published numbers are a sanity reference, not the gate
- [ ] Determinism: the same request yields bitwise-identical probabilities on the same path
- [ ] Positive and negative probes for question isolation, including contradictory option sets
