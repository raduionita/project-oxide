# 1.0.4 - 128K context and KV tiering

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

Context update: the runtime sizes for 128K by policy instead of refusing past 32K, and the memory plan charges the KV cache the engine actually allocates.
