# 1.3.0 - Cross-model optimization (speed gates)

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Step 1 gate

baseline committed and reproducible; every later measurement is compared against this file, not against memory.

## Step 2 gate

each track either improves at least one primary metric or publishes a ceiling analysis explaining why the baseline is already at the bandwidth/compute limit.

## Exit gates

- [ ] Baseline committed; every gated metric ≥ baseline − noise
- [ ] Fastest-path selection proven for each model/quant
- [ ] Changelog reports achieved % of peak and delta vs baseline per model
- [ ] `cargo xtask ci` green, including the new speed gate
