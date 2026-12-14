# 1.3.0 - Cross-model optimization (speed gates)

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Status note

**[S] Superseded in part.** The original framing, "this is the first update where performance is a
gate", no longer holds: Qwen4 has active PP and TG gates in [`1.0.6`](../1.0.6/SPECS.md) now.
`1.3.0` remains the future cross-model no-regression update for the other model paths.

## Prerequisite

`1.0.0`, `1.1.0` and `1.2.0` are functionally complete and green. All three models run correctly.

## Purpose

re-check each covered model, improve its code path, and freeze the result as a minimum that later
changes cannot regress. The minimum is the model's own prior measured result, not a hand-picked
target. For Qwen4 the minimum is the `1.0.6` measured result once that plan's gates are recorded.
