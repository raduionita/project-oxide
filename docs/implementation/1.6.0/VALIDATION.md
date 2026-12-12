# 1.6.0 - Decision models (System One)

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Step 0 gate

each variant resolves to a registered path with no fallback and passes its own logit floor; a text-only load is byte-identical to the reference text-only forward pass.

## Step 1 gate

golden JSON for all three answer types and every 422 case; a client written for Jev or Kev works unchanged; the chat endpoints refuse a decision model and `/v1/systemone` refuses a generative one, by type.

## Step 2 gate

packed and separate agree within 1e-6; question order does not change any distribution; answers do not depend on how questions were split; a long state with many questions stays inside the load estimate.

## Step 3 gate

each head matches its Python reference within 1e-4 on a committed fixture; no head can emit free-form text; a head/checkpoint mismatch refuses at load.

## Step 4 gate

matches the Laya reference on 200 held-out items; zero KV pages allocated; measured resident footprint within 15% of the estimate.

## Step 5 gate

fuzz clean; a crafted archive cannot escape the whitelist; conversion and direct load produce byte-identical tensors.

## Step 6 gate

determinism and permutation invariance hold; isolation probes cannot leak between questions; accuracy/Brier/ECE stay inside their floors; a failure is a failure, not a note.

## Exit gates

- [ ] All targets answer every question type through `/v1/systemone` with no generation path
- [ ] Decision paths baselined in `tests/bench/1.6.0.json` and gated from it; generative paths unchanged against `1.5.0`
- [ ] `model plan` within 15% of measured for each decision checkpoint; refusal before load when it does not fit
- [ ] No regression in CLI, TUI, GUI or any generative model path
- [ ] `cargo xtask ci` green
