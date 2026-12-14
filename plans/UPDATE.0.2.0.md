# Update 0.2.0 - Execution core and reference path

**Status:** done. The graph, the loader and a correct transformer path to test everything else against.

## Specs

**Goal.** Make a model run end to end on the generic path: graph IR, fingerprint, registry, tokenizer, sampler, paged KV and token streaming. This is the correctness spine, not a speed update.

**Scope.** Static schedules with explicit buffer roles; loader over the HF cache and `~/.oxide/models`; `ModelFingerprint`; code-path registry and refusal; dense reference transformer; HF tokenizer; greedy/temperature/top-k/top-p/min-p/repetition sampler; stop sequences; paged KV with prefix hash and refcounts; host and GPU RNG parity.

## Decisions

None recorded separately.

## Tasks

All shipped: graph executor, loader/index, fingerprint, registry and refusal report, reference path, tokenizer, sampler, stop sequences, paged KV, RNG parity, `oxide run` streaming, golden harness.

## Validation

- 2-layer fp32 fixture: every op matches the CPU reference.
- Greedy continuation deterministic across runs and across the host/GPU RNG paths.
- Fingerprints for the three fixtures are stable and round-trip; an unknown fingerprint refuses with a field-level mismatch report.
- RSS within the ledger by 2%.

Gates: all passed.
