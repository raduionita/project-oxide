# 1.0.3 - Qwen4-35B-A3B PLE and n-gram tables

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

Context update: the 16 n-gram tables in layer 2 are about 11 GiB of the checkpoint, yet they stream through a 256-row direct-mapped host cache with three preads per row, a per-token f32 and f16 upload, and a dead f16 buffer. The slab stores the tables but nothing reads them, and the manifest calls the copied 4-bit bytes 2-bit. This update makes the PLE path slab-native, batched and measured.
