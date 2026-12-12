# 0.8.3 - Pre-1.0 base

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Purpose

close the gaps the 1.0.0 audit found before work starts: fingerprint the Qwen4 switches, accept multimodal checkpoints without packing the vision tower, read a slab without loading it twice, stop reloading weights per request, take the prompt format from the checkpoint, converge the execution paths, and expose the typed memory cap.
