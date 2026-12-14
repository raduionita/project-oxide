# Update 1.3.2 - Qwen4 follow-up

**Status:** planned, part of the 1.3.x optimization line.

## Specs

**Goal.** Follow-up optimization on the Qwen4 path, held to the 1.3.0 baseline or better. This is the future cross-model line; it does not hold back the active objective in [1.0.6](UPDATE.1.0.6.md).

**Artifact policy.** Unchanged: no conversion or repacking of an upstream checkpoint.

## Decisions

None recorded separately.

## Tasks

- [ ] Qwen4 follow-up optimizations, held to the 1.3.0 baseline or better.
- [ ] Report delta against baseline and achieved percentage of peak.

## Validation

- [ ] Every gated metric is at or above the 1.3.0 baseline.
- [ ] Delta against baseline and achieved percentage of peak reported.
- [ ] `cargo xtask ci` green.
