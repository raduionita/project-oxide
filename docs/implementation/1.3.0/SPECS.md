# 1.3.0 - Cross-model optimization (speed gates)

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Prerequisite

`1.0.0`, `1.1.0` and `1.2.0` are functionally complete and green. All three models run correctly; this is the first update where performance is a gate.

## Purpose

re-check each covered model, improve its code path, and freeze the result as a minimum that later changes cannot regress. The minimum is the model's own prior measured result, not a hand-picked target.
