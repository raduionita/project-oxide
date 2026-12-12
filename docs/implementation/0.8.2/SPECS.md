# 0.8.2 - Stats

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Purpose

a generation is not finished until it reports what it cost. Every command and every API turn carries prefill and decode timing next to the output, and every completed turn appends one JSONL line to a per-session log under `~/.oxide/logs`.
