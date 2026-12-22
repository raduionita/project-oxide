# oxide-engine

## Purpose

`oxide-engine` is the inference orchestration crate. It owns code-path selection, graph execution, Qwen4 host and GPU runtimes, speculative decoding and draft heads, KV storage, multi-request scheduling, memory governance, sampling, reasoning streaming, sealed reasoning storage, token cancellation, logging, metrics, and soak checks.

## Responsibilities

- Select a code path from model fingerprints, variants, quantization plan, GPU family, Metal version, and OS version, with explicit fallback or refusal reports.
- Build, validate, and execute static graphs and looped layer blocks on CPU reference ops.
- Load and run Qwen4 hybrid attention, gated DeltaNet, hyper-connection, and PLE models on both host and GPU paths.
- Pre-encode Qwen4 GPU decode steps, manage shared buffers and pipelines, stream experts through slab slots, and support batched prefill, verification, tree verification, snapshots, and KV spill/replan.
- Run speculative decoding with exact rejection sampling, relaxed verifier variants, n-gram, block, MTP, and DFlash2 proposers, tree proposals, and device-side acceptance.
- Manage paged host and GPU KV caches with prefix sharing and explicit block tables.
- Schedule multiple slots with a 30 ms turn quantum and content-keyed prefix cache.
- Enforce memory pressure responses through thermal/governor policy, lease generations, spill store, and memory ledger estimates.
- Sample deterministically, stream reasoning safely across marker boundaries, optionally seal reasoning with authenticated encryption, and write session logs and logit dumps.
- Provide metrics shared by CLI, TUI, and GUI, plus a long-run invariant soak binary.

## Architecture

`oxide-engine` is a flat module layout plus three nested areas: `src/spec/` for speculative decoding, `src/qwen4_gpu/` for batched GPU support, and `examples/` for diagnostics. The crate is unsafe-free and builds on `oxide-metal`, `oxide-tensor`, `oxide-io`, `oxide-models`, `oxide-ops`, and `oxide-quant`.

### Module Groups

- Contracts and control: `lib.rs`, `error.rs`, `codepath.rs`, `cancel.rs`, `stats.rs`, `metrics.rs`, `soak.rs`.
- Graph execution: `graph.rs`, `graphs.rs`, `executor.rs`, `pipeline.rs`, `graph_session.rs`.
- Qwen4 and experts: `qwen4.rs`, `qwen4_qsa.rs`, `qwen4_gpu.rs`, `qwen4_gpu/batch.rs`, `expert.rs`.
- Speculative decoding: `spec/mod.rs`, `spec/propose.rs`, `spec/verify.rs`, `spec/tree.rs`, `spec/accept.rs`, `dflash2.rs`, `mtp.rs`.
- KV and scheduling: `kv.rs`, `kv_gpu.rs`, `slots.rs`, `spill.rs`, `governor.rs`.
- Decode, streaming, and persistence: `sampler.rs`, `rand.rs`, `reasoning.rs`, `crypto.rs`, `session.rs`, `logits.rs`.

### Key Design Choices

- The reference graph executor borrows weights from replayed graph nodes instead of copying them.
- Qwen4 host loading keeps one weight copy and routes linear projections through Metal GEMV while keeping routing, norms, recurrence, hyper-connections, PLE, and short-context attention on the host.
- Qwen4 GPU plans are encoded into fixed dispatch steps at load time. Decode submits one logical step split across two command buffers and avoids per-token host encoding except for embedding and PLE row lookup.
- Expert storage uses a fixed 16 KiB slot arena matching slab packing. An ARC host cache and an access predictor feed streamed expert regions into GPU slots.
- Scheduler turns are quanta of about 30 ms, admission only happens between quanta, and prefix reuse is keyed by prompt content with an LRU byte budget.
- Memory governance is counted rather than device-synchronous: memory accounts and leases detect pressure, and eviction proceeds from experts to KV spill to refusal.
- Speculative verification is the trust boundary. A draft can be wrong without changing accepted output, and exact verification has an explicit distribution claim while relaxed verifiers are named separately.

## Directory Structure

```text
crates/oxide-engine/
  Cargo.toml
  src/
    lib.rs, error.rs, codepath.rs, cancel.rs, stats.rs, metrics.rs, soak.rs
    graph.rs, graphs.rs, executor.rs, pipeline.rs, graph_session.rs
    qwen4.rs, qwen4_qsa.rs, qwen4_gpu.rs, expert.rs
    qwen4_gpu/
      batch.rs
    spec/
      mod.rs, propose.rs, verify.rs, tree.rs, accept.rs
    dflash2.rs, mtp.rs
    kv.rs, kv_gpu.rs, slots.rs, spill.rs, governor.rs
    sampler.rs, rand.rs, reasoning.rs, crypto.rs, session.rs, logits.rs
    bin/soak.rs
  examples/      diagnostics and benchmarks, see examples/README.md
  tests/         golden_reference, gpu_rng, qsa_floor, qwen4_correctness, qwen4_floor, rss_ledger, spec_gates
```

## Important Files

- `src/codepath.rs`: registry keys and code-path selection. The reference path claims dense attention at any GPU family and update 0.2.0. The Qwen4 path uses architecture `qwen4_moe_text`, variant `moe256x8-gdn/hc4+ple`, quant plan `affine4-g64-affine`, Apple9/Apple10, Metal 4, OS 26, update 1.0.0. Selection returns exact, fallback, or refusal with mismatch fields.
- `src/graph.rs`, `src/graphs.rs`, `src/executor.rs`: graph IR with persistent/output/scratch buffers, static schedule, looped layer block execution, dense attention graph builder, and CPU executor over `oxide-ops`.
- `src/qwen4.rs`: Qwen4 configuration, MLX affine and GGUF weight loading, host quantized row storage, model forward, state snapshots, instrument hooks, and host/GPU dispatch. See `Qwen4Config`, `Qwen4Weights`, `Qwen4Model`, and `Qwen4State`.
- `src/qwen4_gpu.rs`: GPU decode/prefill/verify/tree plan, command timing, expert slot staging, memory ledger generation, and KV spill/replan. Tree MoE kernels fuse the shared expert as an extra indirect tile; QSA tree scoring is skipped for short histories; prefix prompt checkpoints keep GDN recurrent state exact by default with opt-in `OXIDE_COMPRESS_STATE=1` int8 compression.
- `src/qwen4_qsa.rs`: QSA indexer arithmetic shared by CPU and GPU: head RMSNorm, partial RoPE, block pooling, block scoring, top selection, and gathered attention.
- `src/expert.rs`: 16 KiB `ExpertArena`, ARC `ExpertCache`, access `ExpertPredictor`, `Placement`, and slab-backed `ExpertStore`.
- `src/spec/`: speculative driver, proposal traits and sources, verifier rules, tree proposals, and device acceptance with sync audit.
- `src/dflash2.rs`: five-layer 395M block draft head using target embeddings, LM head, and target attention taps; no independent embedding or output head. `BLOCK = 8` (anchor plus 7), checkpoint 790,317,568 bytes across 81 tensors. The selector picks the narrow 96,064-row or wide 148,608-row vocabulary slice from the last 64 history tokens when they fit, else the full head.
- `src/mtp.rs`: Qwen4 multi-token-prediction head, one indexed-attention decoder layer reading the pre-final-mixer hyper stream, always verified by the target.
- `src/kv.rs`, `src/kv_gpu.rs`: paged KV cache with 64-token pages, content-hash prefix sharing, refcounts, and GPU per-layer K/V buffers addressed through host block tables.
- `src/slots.rs`: `Scheduler` generic over slot state with `TURN_QUANTUM = 30 ms`, admission between quanta, byte-budgeted LRU prefix cache, and slot progress.
- `src/spill.rs`, `src/governor.rs`: generation leases, spill store using `oxide-io::Cache`, thermal/pressure policy, memory accounts, and jetsam ordering.
- `src/sampler.rs`, `src/rand.rs`: fixed-order sampling (repetition penalty, temperature, top-k, top-p, min-p), splitmix64 host RNG, stateless derivation, greedy path without RNG.
- `src/reasoning.rs`, `src/crypto.rs`: marker-safe streaming reasoning splitter with budget and post-thinking policy, plus AES-128-CBC with HMAC-SHA256 sealed reasoning and a mode-0600 key under `~/.oxide`.
- `src/logits.rs`: `OXL1` logit dump format and `Gate` metrics (KL, top-1, NLL delta, near-tie flips) used by `oxide logit compare` and tests.
- `src/soak.rs`, `src/bin/soak.rs`: long-run invariant checking for leases, memory accounts, and spill store without requiring Metal.

## Core Concepts

### Code paths

`RegistryKey` combines architecture, structural variant, graph digest, quantization plan, GPU family, Metal major, and OS major. A `CodePath` declares the values it supports. `Registry` compares a key and returns `SelectionReport` with `SelectionKind::Exact`, `Fallback`, or `Refused` and a list of `Mismatch` fields. The CLI refuses mismatches unless fallback is explicitly allowed for supported paths.

### Reference graph and pipeline

`Graph` holds buffers with roles persistent, output, or scratch, plus nodes with operations and schedules. Scratch lifetimes are computed over a static schedule. `Executor` runs graph nodes against CPU ops using borrowed weight sources. `pipeline` layers a looped layer-block abstraction over graph execution with per-pass KV offsets and a bitwise gate. `GraphSession` wraps the reference model for streaming generation in the CLI demo.

### Qwen4 host and GPU paths

`Qwen4Model::load` and related constructors create `Qwen4Weights`. `forward` chooses the GPU plan when one was built and otherwise uses `forward_host`. Host mode keeps quantized weights in host memory with row caches and uses Metal GEMV for projections. GPU mode owns persistent buffers, pre-encoded steps, pipelines, prefill runtime, batch tiles, verify plans, tree plans, and deferred command buffers. `forward_streamed` selects prompt or decode stream mode; `prefill_chunk` processes bounded chunks; `forward_verify`, `verify`, `tree`, `commit_kept`, and `commit_tree` implement speculative state commit semantics.

### KV cache and scheduling

Host KV uses paged storage with shared pages referenced by content hash. GPU KV keeps per-layer key and value buffers with a host block table; page indices map to physical page offsets and storage is byte-addressed so codecs are independent. The scheduler owns slots, runs a slot for a turn quantum, and performs admission and prefix matching only between quanta. Slot state includes progress and prefill/decode phase.

### Memory governance and metrics

`MemoryAccount` tracks budget counters and lease generations. `SpillStore` persists evictable KV or expert payloads through the crash-safe cache. `Governor` responds to thermal state and pressure with an ordered plan: evict experts, spill KV, then refuse new work. `MemoryLedger` builds `MemorySnapshot` values from load estimates and live Metal headroom, including context label, fit headroom, predicted tok/s, and cache hit state.

### Sampling and reasoning

`SamplerConfig` fields include temperature, top-k, top-p, min-p, repetition penalty, and seed. Default is greedy. Sampling order is fixed, and `Rng64` supports both stream draws and stateless `derive(seed, counter)` matching the GPU RNG kernel. `ReasoningSplitter` handles markers that span token boundaries, emits reasoning/content chunks, enforces token budgets, and switches to content at transition. `ReasoningCipher` seals reasoning text with authenticated encryption for local storage.

### Logging and gates

`RunLog` writes per-session JSONL v1 with request/session identifiers, hashed tokens, phase timings, and wire metadata. `GenerationStats` and `PhaseTimings` record timing and token counts. `logits` writes `OXL1` dumps and compares candidate/reference dumps against floor metrics.

## Execution Flow

### Reference run

1. Model path selection resolves to the reference code path.
2. `GraphSession` builds or wraps the reference model and dense attention graph.
3. `Executor` runs CPU ops for prefill and decode.
4. Sampler, stop sequences, reasoning splitter, and optional run log produce CLI output.

### Qwen4 run

1. Config and tokenizer load, and weights load from the source checkpoint or configured slots/slab-derived dense weights.
2. If a GPU plan is built, decode steps are encoded once and replayed per token; otherwise host forward runs with Metal GEMV projections.
3. Prefill uses bounded chunks or batched tiles; decode may stream experts through slab slots with prefetch and eviction.
4. Optional speculative loop proposes drafts, verifies with target logits, commits only kept rows, and repeats.
5. Sampler and reasoning splitter emit chunks; stats and optional JSONL log are finalized.

### Speculative cycle

1. `Proposer` produces draft tokens or a tree with ancestors and depths.
2. `Verifier` accepts or rejects according to the exact distribution rule or named relaxed variant.
3. Target verification runs batched or tree steps, then `commit_kept` or `commit_tree` updates KV and recurrent state.
4. Rewards/bonus tokens are sampled, and stats track cycles, drafted, accepted, rejected, bonus, and timings.

### Multi-request scheduling

1. Requests enter `Scheduler` and wait for admission between quanta.
2. A slot runs prefill then decode for its turn quantum, reusing matching prefix pages.
3. Pressure events trigger governor plans and spill leases without blocking on Metal waits.
4. Cancellation is checked at token and speculative cycle boundaries, returning `Cancelled` with consistent state.

## Public Interfaces

The crate root re-exports the main surface; important groups include:

- Code paths: `CodePath`, `RegistryKey`, `CodePath::reference`, `CodePath::qwen4`, `Registry`, `SelectionKind`, `SelectionReport`, `Mismatch`.
- Graphs: `BufferId`, `BufferRole`, `BufferSpec`, `Node`, `Op`, `Schedule`, `Graph`, `Executor`, `WeightSource`, `ModelWeights`, `DenseCache`, `LoopSpec`, `LoopExecutor`, `GraphSession`.
- Reference session and sampling: `ReferenceSession`, `SamplerConfig`, `Sampler`, `StopSequences`, `Rng64`, `GenerationStats`, `PhaseTimings`, `ReasoningSplitter`, `ReasoningConfig`, `ReasoningCipher`, `CancelToken`, `RunLog`.
- Logits: `LogitDump`, `LogitHeader`, `LogitRecord`, `Gate`, `compare`.
- KV and memory: `KVStore`, `KVCapacity`, `KVSnapshot`, `KvSpill`, `MemorySnapshot`, `MemoryLedger`, `LoadEstimate` re-exports through metrics, `ThermalState`, `ThermalPolicy`, `Governor`, `MemoryAccount`, `LeaseTable`, `SpillStore`.
- Qwen4: `qwen4::{Qwen4Config, Qwen4Error, Qwen4Model, Qwen4State, Qwen4Weights, HostQuant, ...}` and `qwen4_gpu::StreamMode`.
- Experts: `expert::{ExpertArena, ExpertCache, ExpertPredictor, ExpertStore, Placement, SLOT_BYTES}`.
- Speculative: `spec::{SpecDecoder, SpecConfig, SpecStats, Verifier, Proposer, Draft, LanguageModel, BlockModel, Tree, AcceptBackend, SyncAudit}`, `dflash2::{Dflash2Config, Dflash2Draft, Dflash2Proposer}`, `mtp::MtpHead`.
- QSA helpers: `qwen4_qsa::{rms_norm_head, rope_head, pool_blocks, block_scores, select_top, gather_attention}`.
- Errors: `EngineError`, `SessionError`, `GraphSessionError`.

## Internal Dependencies

- `oxide-metal` for Metal device, buffers, queues, pipelines, events, archives.
- `oxide-tensor` for shared dtype/shape/quantization vocabulary.
- `oxide-io` for config, checkpoints, slab reader, cache, tokenizer, paths, estimates.
- `oxide-models` for the reference transformer and reference weights.
- `oxide-ops` for deterministic CPU ops and GPU kernel wrappers.
- `oxide-quant` for affine layouts, KV codecs, plans, ladder policy.
- `serde`, `serde_json`, `thiserror`, `tracing`, `bytemuck`.
- `aes`, `cbc`, `hmac`, `sha2`, `base64`, `getrandom` for sealing and hashing.
- `oxide-kernels` as a dev dependency for kernel/parity tests.

## Consumers

- `oxide-serve`: uses `SpecDecoder`, `Qwen4Model`, `ReferenceModel`, `Sampler`, `CancellationToken`, `Checkpoint`, `EngineError`, metrics, and scheduling primitives through its actor.
- `oxide`: uses code paths, Qwen4 host/GPU models, `GraphSession`, `Microbench`, logits, experts, serve, TUI and desktop shell.
- The TUI and desktop frontends consume engine metrics, snapshot/acceptance/expert/KV/thermal types.
- `xtask`: runs soak binary, TUI gate, fuzz, bench, floors, and packaging flows that touch these APIs.
- Tests across the workspace validate engine behavior and parity.

## Invariants and Constraints

- `unsafe_code` is denied in this crate.
- `CancelToken` is a relaxed atomic flag checked at token and speculative boundaries; cancellation returns `EngineError::Cancelled` with KV holding exactly produced tokens.
- The reference executor does not clone weights; it borrows weight sources and stages only arena copies where required.
- Qwen4 host mode keeps one weight copy. GPU steps are pre-encoded against persistent buffers; plan changes require rebuild or replan.
- Expert slots match the 16 KiB slab page size. Slab reads are bounded by `max_buffer_length`; zero chunk limits are rejected.
- KV pages are fixed at 64 tokens with content-hash prefix sharing and refcounts. GPU KV is byte-addressed and codec-agnostic.
- Scheduler admission is only between turn quanta; cancelling or finishing a slot must not corrupt another slot's state.
- Governor eviction order is experts, then KV spill, then refusal. Leases carry generations to prevent use-after-release.
- Greedy sampling consumes no RNG; sampling order is fixed; host and GPU SplitMix64 derivation must agree.
- Reasoning splitter handles markers split across token chunks and enforces budget transitions without leaking hidden reasoning into content.
- Exact speculative verification is the only exact distribution claim; depth zero must be byte-identical to plain greedy. Device acceptance must issue one host read per cycle and sync counts must not grow with depth.
- DFlash2 and MTP drafts are always verified by the target; they cannot change accepted output.
- Qwen4 GPU plan uses one queue and pre-encoded steps; QSA and RNG have CPU/GPU parity tests.

## Extension Points

- Add a `CodePath` and registry key constraints for a new architecture. Keep mismatch reporting explicit.
- Add graph ops in `graph.rs` and CPU implementations in `oxide-ops` with graph validation and golden coverage.
- Add Qwen4 load variants or instrument hooks in `qwen4.rs`/`qwen4_gpu.rs`; changes to buffer layouts require step-builder updates.
- Add proposers through the `Proposer` and `LanguageModel`/`BlockModel` traits in `spec/`, and verify against the exact acceptance rules.
- Add governance policies in `governor.rs` and scheduled slot state in `slots.rs`; keep accounting pure and testable.
- Add reasoning policies or ciphers in `reasoning.rs`/`crypto.rs` with streaming boundary tests.

## Testing

Integration tests in `crates/oxide-engine/tests/`:

- `golden_reference.rs`: reference graph matches CPU reference, disk dump format round-trips, and a 1% perturbation or seed mismatch is rejected. It reads `tests/floors/reference-tiny.json`, which is absent in the current checkout.
- `gpu_rng.rs`: host/GPU SplitMix64 parity and sampling stability; requires Metal.
- `qsa_floor.rs`: QSA pooling, query norm and partial RoPE, selection tie and tails, gather, and split attention against CPU reference.
- `qwen4_correctness.rs`, `qwen4_floor.rs`: ignored heavy tests requiring a real Qwen4 checkpoint and supported GPU.
- `rss_ledger.rs`: memory ledger agreement with process RSS within tolerance.
- `spec_gates.rs`: depth-zero byte identity, exact acceptance, tree acceptance of verified tokens, device sync audit, ngram repeats, and cancellation mid-cycle preserving exact prefix.

Unit tests cover cancellation, reasoning, crypto, sampler, stats, session, Qwen4 helpers, expert cache/arena, governor, spill, slots, metrics, and logits.

## Implementation Notes

- The Qwen4 path splits work by cost: host code handles embedding/PLE lookup and the fallback host runtime, while GPU steps cover projections, norms, recurrences, routing, and attention. Pre-encoded step lists are rebuilt when context or chunk plans change.
- Device and host behavior share sampler and RNG contracts. Greedy sampling consumes no RNG; SplitMix64 derivation is tested for host/GPU parity.
- `CancelToken` checks are cooperative and leave KV state at a consistent token boundary; cancellation is not a hard abort.
- Memory accounting flows through `MemoryLedger`, `KvStore`, `LeaseTable`, `SpillStore`, and the thermal governor so frontends read one accounting model instead of duplicating estimates.
- Several benchmark and diagnostic examples assume a local Qwen4 checkpoint or a Metal device; they are not part of automated test gates.

## Known Gaps and Constraints

- `tests/floors/` is absent, so golden floor enforcement and KV floor tests need external fixtures before passing.
- Heavy Qwen4 tests are ignored by default and require a large real checkpoint and supported Apple Silicon GPU; pass status is not established here.
- Qwen4 CLI loading from slabs is explicitly unsupported; lower-level engine constructors expose slot and dense slab loading variants.
- `tests/bench/0.3.0.json` is absent, affecting benchmark registry validation and `xtask bench check`.
- Some examples require local checkpoints or GPUs and are diagnostics rather than part of automated tests.
- `notes/future-research.md` is marked ignore and is not an implementation source.

## Related Documentation

- [Root README](../../README.md)
- [spec subsystem](src/spec/README.md)
- [Qwen4 GPU batch subsystem](src/qwen4_gpu/README.md)
- [examples](examples/README.md)
- [metal/README.md](../../metal/README.md)
- [oxide-models](../oxide-models/README.md)
- [oxide-ops](../oxide-ops/README.md)
- [oxide-io](../oxide-io/README.md)
- [oxide-serve](../oxide-serve/README.md)
