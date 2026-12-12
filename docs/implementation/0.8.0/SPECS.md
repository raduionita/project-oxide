# 0.8.0 - Format freeze, quant ladder and conformance run (3 weeks)

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Purpose

freeze the single container and the quality-per-bit ladder before `1.0.0` ships artifacts that must never be repacked, and choose the cold-tier bit width from measurement rather than from size alone. It also runs one real, published checkpoint end to end, so the frozen container is proven against an artifact this repository did not produce. This is the last generic update and the only `0.x` release allowed to change the packed format.

## Why before 1.0.0

a slab is the whole model (tens of GiB). Changing the container after `1.0.0` means repacking every artifact and invalidating every binary archive and floor fixture; reserving a section now costs one field and zero migrations later. The 2-bit-versus-4-bit cold default likewise fixes the streaming envelope for the 32 GB floor, so it is measured once, generically, before three model updates depend on it. A third reason is evidence: the only model this engine has ever executed is a two-layer correctness fixture, so freezing a container that has never held a real checkpoint would be a one-way door with no proof behind it.
