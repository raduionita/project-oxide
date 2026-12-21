# oxide-io

## Purpose

`oxide-io` owns model-side storage and metadata concerns: MLX-style `config.json`, zero-copy safetensors mapping, GGUF header and tensor parsing, shard indexing, header-only memory estimation, model fingerprints, residency policy, the `OXSLAB01` container, derived cache recovery, tokenizer parsing for Hugging Face and GGUF metadata, path discovery, and deterministic parser fuzzing.

## Responsibilities

- Parse `config.json` into typed model configuration while preserving unknown fields.
- Map safetensors shards with `mmap`, parse their headers, validate tensor offsets, and expose borrowed tensor views.
- Parse GGUF v2/v3 metadata and tensor tables without reading weights, including split files and tensor row reads.
- Build a workspace-wide tensor index from shard headers and reject duplicates or invalid shapes/offsets.
- Estimate memory use and fit classes without reading weights.
- Compute stable structure, quantization, and tensor census fingerprints.
- Plan residency tiers for dense, MoE, MoE+PLE, sparse-attention, and MLA families.
- Read, write, validate, and plan `OXSLAB01` slabs with per-expert records and tiers.
- Manage the derived cache with crash-safe writes and startup auditing.
- Discover models under Oxide and Hugging Face cache locations using `OxidePaths`, including stable repo identities, pinned revisions, newest snapshots, and deduplicated paths.
- Resolve model and artifact queries (including draft and adapter HF repos without `config.json`) by explicit path, exact name, repo id, or unambiguous case-insensitive match, reporting candidate lists on ambiguity.
- Expose frontend-owned storage paths for chats, runtime server files, and settings and create them through `OxidePaths::ensure`.
- Parse Hugging Face `tokenizer.json` byte-level BPE with added tokens and strict/lossy decode options.
- Fuzz config, safetensors, slab, and fingerprint parsers without panics.
- Parse size strings such as `32G`, `1.5GiB`, and `512M`.

## Architecture

This crate is the host-side storage layer. It depends on `oxide-tensor` for shared metadata and never touches Metal or GPU APIs. `unsafe` is allowed here only where `mmap` requires it. Format modules are independent: `config`, `safetensors`, and `index` feed `estimate`, `fingerprint`, `residency`, `pack`, and `slab`; `cache` stores reusable derived artifacts; `paths` and `tokenizer` support application discovery and text conversion.

The slab container is the engine's optimized on-disk layout. A file begins with `OXSLAB01` magic, a manifest length, and a JSON manifest, followed by aligned payload sections. The manifest records version, capabilities, limits, checksums, quantization, residency, packing, and PLE plans. A bad or torn manifest is rejected so the caller can rebuild rather than trusting stale offsets.

## Directory Structure

```text
crates/oxide-io/
  src/
    lib.rs         public exports
    config.rs      ModelConfig, QuantizationConfig, LayerKind, vision tensor predicate
    gguf.rs        GGUF header, metadata, split and tensor access
    safetensors.rs header parsing and zero-copy MappedFile/Shard/TensorRef views
    index.rs       ModelIndex and tensor offset index
    estimate.rs    header-only LoadEstimate, FitClass, ResidencyClass, MemoryLimits
    fingerprint.rs ModelFingerprint and component fingerprints
    residency.rs   Family and residency strategy/tier policy
    slab.rs        OXSLAB01 format, SlabReader, SlabIndex, manifest and checksums
    pack.rs        PackPlan/PackEntry planning from checkpoint to slab
    cache.rs       crash-safe derived cache, audit, discard and recovery
    paths.rs       OxidePaths, ModelEntry, StoreKind, model discovery and resolution
    tokenizer.rs   tokenizer.json byte-level BPE
    fuzz.rs        deterministic parser fuzzing
    size.rs        human-readable size parsing
    error.rs       IoError
  tests/
    shard_map.rs   sparse shard mapping test
    slab_tiers.rs  6-bit group rules test
```

## Important Files

- `src/safetensors.rs`: enforces the 100 MiB header limit, maps shards, and creates `TensorRef` views without copying tensor bodies.
- `src/index.rs`: builds one tensor-name map across all shards and validates offsets and duplicates.
- `src/estimate.rs`: computes pinned, cacheable, and stream-only breakdowns, fit class, predicted tok/s, and hit rate from headers.
- `src/slab.rs`: defines the `OXSLAB01` manifest, expert records/slices, quantization and residency descriptors, alignment, and checksum checks.
- `src/cache.rs`: writes payloads through temp, sync, and rename, publishes the index after payloads, and audits missing, short, corrupt, escaping, and orphan entries.
- `src/paths.rs`: resolves `$OXIDE_HOME` or `~/.oxide` with models, cache, logs, chats, and run subdirectories plus `settings.json`; discovers Hugging Face cache models, groups snapshots by repo, pins `refs/main` or the newest snapshot, resolves model queries through `resolve_model`, and resolves draft/adapter queries including config-less adapter snapshots through `resolve_artifact`.
- `src/tokenizer.rs`: byte-level BPE with GPT-2 regex normalization, added tokens, special-token skipping, and strict/lossy decoding.

## Core Concepts

- Header-only inspection: `config.json` plus safetensors JSON headers work for MLX checkpoints, while a GGUF header and tensor table describe GGUF checkpoints; weight bodies remain mapped or unread until requested.
- Tensor mapping: a tensor record identifies shard, byte offset, dtype, and shape. Borrowed tensor views are tied to the mapped file lifetime.
- Estimate classes: tensors are classified as pinned, cacheable, or stream-only, and the estimate reports memory breakdown, fit verdict, and confidence.
- Fingerprints: structure, quantization, and tensor census are hashed into a canonical JSON representation. Fingerprints identify layouts for code-path selection and caching; they are not a security boundary.
- Slab tiers: experts can be resident or streamed. The slab manifest records format version, capabilities, limits, checksums, and alignment so readers reject incompatible or damaged files.
- Crash-safe cache: payload files are durable before the index names them. Startup audit discards invalid entries and reports recovery decisions.
- Model catalog: discovered entries carry `name`, `path`, `repo_id`, `revision`, `kind`, and size. Multiple cached snapshots of one repo collapse into the pinned or newest snapshot. `resolve_model` accepts existing paths, exact names or repo ids, and case-insensitive unique matches; missing queries list available models and ambiguous queries list candidates.
- Shared paths: `OxidePaths` exposes `home`, `models`, `cache`, `logs`, `chats`, `run`, and `settings`; `ensure` creates the writable directories without touching model files.

## Execution Flow

### Inspect and plan

1. `config.rs` parses `config.json`, retaining unknown fields.
2. `safetensors.rs` maps each shard and parses its header with size and offset checks.
3. `index.rs` builds `ModelIndex` entries for every tensor.
4. `fingerprint.rs` derives stable model identities.
5. `estimate.rs` and `residency.rs` combine headers, config, and host memory budgets into a `LoadEstimate` and residency plan.

### Pack and read slabs

1. `pack.rs` produces a dry `PackPlan` with per-tensor and per-expert entries and tier choices.
2. The writer emits the `OXSLAB01` manifest and aligned payload, with checksums.
3. `SlabReader` validates the manifest and exposes `SlabIndex` and `SlabTensor` slices for streaming expert loads.

### Cache recovery

1. On startup `CacheIndex::load` audits each entry against its payload.
2. Invalid entries are returned as `Discard` reasons, including missing, short, checksum mismatch, path escape, or orphan temp files.
3. Recovery is reported through `Recovery`, allowing the owner to rebuild derived data.

## Public Interfaces

Main exports from `src/lib.rs`:

- Model data: `LayerKind`, `ModelConfig`, `QuantizationConfig`, `is_vision_tensor`.
- Storage mapping: `MappedFile`, `SafetensorsHeader`, `Shard`, `TensorInfo`, `TensorRef`.
- Index and identity: `ModelIndex`, `TensorEntry`, `ModelFingerprint`, `QuantFingerprint`, `StructureFingerprint`, `TensorCensus`, `GraphFlags`.
- Planning: `EstimateInput`, `LoadEstimate`, `FitClass`, `ResidencyClass`, `WeightBreakdown`, `MemoryLimits`, `Confidence`, `Family`, `ResidencyStrategy`, `Store`, `StorePlan`, `Tier`.
- Slab: `ExpertRecord`, `ExpertSlice`, `MAX_SLAB_MANIFEST`, `Quant`, `SlabIndex`, `SlabReader`, `SlabTensor`, `checksum`.
- Cache: `Cache`, `CacheEntry`, `CacheIndex`, `Discard`, `DiscardReason`, `Recovery`.
- Discovery and text: `OxidePaths` (`discover_models`, `discover_artifacts`, `resolve_model`, `resolve_artifact`), `ModelEntry`, `ResolvedModel`, `ModelLookupError`, `StoreKind`, `Tokenizer`, `TokenizerError`.
- Utilities: `parse_size`, re-exported `Bytes`, `IoError`, `Result`.

## Internal Dependencies

- `oxide-tensor` for dtypes, shapes, bytes, and quantization metadata.
- `oxide-quant` for GGML block geometry and supported type validation.
- `serde`, `serde_json` for config, manifests, tokenizer files, and fingerprints.
- `thiserror` for `IoError`.
- `memmap2` for zero-copy mapping.
- `fancy-regex` and `unicode-normalization` for tokenizer preprocessing.
- Unsafe is permitted only in mapping code requiring it.

## Consumers

- `oxide-models` reads checkpoints and slab weights.
- `oxide-engine` uses config, index, estimates, fingerprints, slabs, cache, paths, and tokenizer for model loading and resource planning.
- `oxide` exposes `model inspect`, `plan`, `list`, `pack`, `conform`, and fuzzing helpers.
- `oxide-serve` and frontends use `OxidePaths` and model metadata for discovery and status.
- `xtask` uses config, estimation, slab, and quantization helpers for ladder and stream checks.
- `oxide-chats` stores chats and settings under the paths exposed here.
- `oxide-client`, `oxide-ui`, and the `oxide` binary use `OxidePaths` for model and artifact resolution, chats, runtime files, and settings.

## Invariants and Constraints

- No GPU or Metal work, and no Objective-C dependency.
- Safetensors headers over 100 MiB, duplicate tensor names, bad shapes, and out-of-file offsets are rejected.
- Fingerprints are deterministic identifiers, not cryptographic authentication.
- `OXSLAB01` readers must reject bad magic, unsupported version, manifest over limit, checksum mismatch, or malformed records. A torn manifest triggers rebuild.
- Cache index publication never precedes durable payload writes; path escape attempts are discarded.
- Fuzz contract: none of the fuzzable parsers may panic for arbitrary input up to the fuzz input cap.
- `unsafe_code` is denied by default and explicitly allowed only for mmap operations.

## Extension Points

- `ModelConfig` preserves unknown JSON fields, so new checkpoint metadata does not require an immediate schema change.
- New quantization descriptors and slab plans should be versioned through manifest capabilities rather than silently changing the format.
- Residency policies and packing plans are separated so new model families can be classified without modifying safetensors parsing.
- Tokenizer parsing is self-contained and can gain new pretokenizer behavior behind explicit configuration.
- New cache entry kinds should follow the payload-first publication and audit pattern.

## Testing

- `tests/shard_map.rs` checks sparse shard mapping for a large model layout and zero-copy behavior.
- `tests/slab_tiers.rs` checks 6-bit group and tier rules.
- `src/fuzz.rs` provides deterministic in-process fuzzing for config, safetensors, slab, and fingerprint parsers; `cargo xtask fuzz` drives iterations.
- Unit tests inside modules cover config defaults, headers, cache audit, paths, tokenizer, size parsing, fingerprints, and estimates.

## Implementation Notes

The crate is careful to separate header-only work from weight reads. `OXSLAB01` uses a JSON manifest for readability and explicit validation, with the payload kept aligned. The cache index is versioned as `cache.json` v1. Paths default to `~/.oxide`; set `OXIDE_HOME` to relocate models, cache, and logs for tests or isolation.

GGUF tensor decoding is intentionally limited to the supported block types listed in `oxide_quant::GgmlType`; unsupported types are reported by id instead of being skipped. Floor and benchmark fixture files referenced by other crates are outside this crate and absent from the current checkout.

## Related Documentation

- [Root README](../../README.md)
- [oxide-tensor](../oxide-tensor/README.md)
- [oxide-quant](../oxide-quant/README.md)
- [oxide-models](../oxide-models/README.md)
- [oxide-engine](../oxide-engine/README.md)
- [tests/README.md](../../tests/README.md)
