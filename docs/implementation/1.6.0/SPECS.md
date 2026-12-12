# 1.6.0 - Decision models (System One)

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Purpose

run typed-decision models natively. A state and a fixed set of questions go in; one calibrated probability distribution per question comes out in a single prefill. There is no sampler, no generated text, no decode loop and no KV growth after scoring.

## Targets

Kev-27B (Qwen3.8-27B, full weights), Kev-9B/4B (`Qwen3.5` base + r16 adapter + pointer head), Clef (Qwen3.8-27B + joint schema head), Clef-flash (Qwen3.5-9B + joint head), and Laya `typed-decisions` / `multilingual` (ModernBERT encoder). Text and JSON states only.

## Out of scope

images, video, audio, `box`/`locate`, Laya Vega, and hosting Jev. Jev supplies the wire contract only; this engine never presents a remote model as local, and a decision model never falls back to generative decode.

## Module placement

family definitions in `oxide-models`, the prefill-only graph in `oxide-engine`, the torch-archive reader in `oxide-io::torch`, the endpoint and wire types in `oxide-serve`. No new crate.
