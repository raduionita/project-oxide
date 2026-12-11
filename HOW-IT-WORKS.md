# How Oxide Works

Oxide is a native inference engine for running large language models on Apple Silicon. It is written in Rust, uses Metal directly for GPU work, and is designed around a hard constraint: the model may be larger than the memory available to hold it.

This document explains the engine from the outside in. Each major step has two explanations:

- **In plain terms** — what the step accomplishes and why it matters.
- **Under the hood** — the data structures, invariants and trade-offs a developer needs.

Oxide is built in phases. This document describes the architecture the code is organised around. Where the current release still uses the small CPU reference model instead of a production Metal model path, the section says so explicitly. The Qwen model paths described here are the targets for updates 1.0.0 through 1.2.0; the adapter (1.5.0) and decision-model (1.6.0) sections are committed designs, not shipped code. Nothing here is a claim that a checkpoint already runs unless the section says it does.

---

## 1. The short version

**In plain terms.** Oxide tries to answer three questions before it runs a model:

1. What model is this, exactly?
2. Does it fit, and if not, which parts should stay in fast memory?
3. Which implementation should run it on this machine?

One rule sits above all three. Oxide owns its format: it reads a Hugging Face checkpoint and writes an Oxide slab, and it does not grow a second runtime container to chase a benchmark. Fewer bytes per weight and more quality per bit are the only levers a format can pull, and both are payload decisions.

If the answer to any question is unknown, Oxide refuses instead of guessing. Once it starts, it streams weights and cache pages from disk as they are needed, keeps the useful pieces in memory, and produces tokens one at a time while reporting honestly how much of the model is actually resident.

**Under the hood.** The engine is a layered Rust workspace:

```text
oxide-metal      Objective-C and Metal bindings
oxide-tensor     dtype, shape, stride, views
oxide-io         safetensors, config, tokenizer, slabs, cache, estimates
oxide-kernels    build-time Metal compilation and kernel manifest
oxide-quant      affine formats, KV codecs, quantisation plans
oxide-ops        CPU references and Metal implementations of primitives
oxide-models     architecture definitions and reference model
oxide-engine     graph, KV, scheduler, sampler, speculation, governor
oxide-serve      OpenAI, Anthropic and Ollama HTTP dialects
oxide-cli        command line
oxide-tui        terminal interface
oxide-gui        Tauri desktop interface
```

Dependencies point in one direction:

```text
metal -> tensor -> kernels -> ops -> models -> engine -> {serve, cli, tui, gui}
```

`oxide-io` sits beside `oxide-metal`, and `oxide-quant` sits beside `oxide-ops`. No crate reaches backward into a higher layer. That rule keeps the model definitions independent of the HTTP server and keeps the GPU bindings from leaking into model code.

The important design choice is that the engine is not a thin wrapper around another runtime. There is no Python process, no MLX runtime, no llama.cpp, and no C++ inference loop. The Metal shaders, the memory planner, the KV cache, the sampler and the speculative decoder are all Oxide code.

---

## 2. What "running a model" means here

**In plain terms.** A language model is a very large function. You give it a sequence of tokens, it produces a score for every possible next token, and a sampler picks one. To produce a sentence, the engine repeats that process, feeding each new token back in.

The expensive part is not the sampling. It is reading the model's weights and doing the matrix arithmetic. A model that does not fit in memory must read some weights from disk while it runs, which is slower but still possible.

**Under the hood.** Inference has two distinct phases:

- **Prefill** processes the prompt. Many tokens go through the model together, so the work is closer to matrix-matrix multiplication and is compute-bound. Prefill determines time-to-first-token.
- **Decode** produces one token per step. Each step reads the model weights and the KV cache, so it is usually bandwidth-bound. Decode determines steady-state tokens per second.

Oxide optimises them separately. The code-path registry records measured prefill and decode performance independently, because a kernel that is best for a 4K-token prompt is not necessarily best for a single-token step.

A transformer layer repeats a small set of operations. Oxide's graph IR currently models:

```text
Embedding
RmsNorm
MatMul
Rope
Attention
SiluMul
AddInplace
```

A dense decoder layer is roughly:

```text
x = x + attention(rms_norm(x))
x = x + mlp(rms_norm(x))
```

with a final norm and an LM head that turns the hidden state into vocabulary logits. The exact model families add mixtures of experts, recurrent mixers or sparse attention, but the same graph machinery describes them.

---

## 3. Startup, step by step

**In plain terms.** Starting a model is mostly checking: what model is this, can this machine run it, and does it fit? Oxide answers those questions before it loads gigabytes of weights, so a mismatch becomes a clear message instead of a crash or a slow swap.

**Under the hood.** Startup is a sequence of explicit gates — resolve, parse, fingerprint, select, plan, map — and every gate can refuse. The substeps below follow that order.

### 3.1 Find the checkpoint

**In plain terms.** Oxide looks in its own model store first and in the Hugging Face cache second. It never writes into the Hugging Face cache, because that directory belongs to other tools. qvonyx publishes Oxide and the `-oxide` artifacts, and the store keeps them under a `qvonyx/` namespace like any other `organization/model` layout.

**Under the hood.** `OxidePaths` owns the locations:

```text
~/.oxide/models/<org>/<name>-oxide/     repacked Oxide models
~/.oxide/cache/experts/           expert cache
~/.oxide/cache/kv/                spilled KV pages
~/.oxide/cache/pipelines/         compiled pipeline cache
~/.oxide/logs/                    logs
~/.cache/huggingface/hub/         read-only source checkpoints
```

`OxidePaths::discover_models` returns `ModelEntry` values with a name, path, store kind and size. The store kind matters: an Oxide repack can use contiguous expert slabs, while a Hugging Face checkpoint is read as its original shards.

### 3.2 Read the configuration

**In plain terms.** The `config.json` file describes the model's shape: how many layers, how wide, how many attention heads, how many experts, and so on. Oxide reads that description before it reads any weights.

**Under the hood.** `ModelConfig` is a typed, tolerant view of the checkpoint configuration. Unknown fields are preserved in `extra`, optional fields have documented defaults, and the layer pattern is normalised into attention and recurrent layers. `ModelConfig::from_slice` exists for parsing untrusted bytes without a filesystem, which is also a fuzz target.

The configuration is not trusted blindly. Shapes are validated, head counts must divide, and a checkpoint whose architecture is not in the registry is refused.

### 3.3 Fingerprint the model

**In plain terms.** Two files can claim to be the same model and contain different weights or a different quantisation layout. Oxide builds a fingerprint from the configuration and the tensor list so it can tell whether it has seen this exact variant before.

**Under the hood.** `ModelFingerprint` records the normalised architecture name for display and hashes:

- a `StructureFingerprint` with hidden size, layer count, attention/recurrent split, head counts, head dimension, vocabulary, expert counts and RoPE variant;
- an optional `QuantFingerprint` with bits, group size and mode;
- a `TensorCensus` with shard count, tensor count, total bytes, dtype counts and a digest over sorted `(name, dtype, shape, byte_len)` records;
- a 64-bit FNV-1a hash over canonical JSON.

The fingerprint is a cache and diagnostics key, not a security boundary. A collision between two genuinely different local checkpoints is far below the noise floor. Repacking a checkpoint can change file names and byte offsets without changing the fingerprint, which is exactly what the cache needs.

### 3.4 Select a code path

**In plain terms.** Oxide does not have one generic implementation that silently runs everywhere. It keeps a registry of implementations, picks the one that exactly matches the model and machine, and says which one it chose and why. If there is no match, it stops.

**Under the hood.** `codepath` builds a `RegistryKey` from:

```text
(structure_digest, graph_flags, quant_plan_digest,
 gpu_family, metal_version, os_build_major)
```

`structure_digest` covers the structural fingerprint, so a renamed checkpoint keeps the same identity. `graph_flags` covers the config facts a kernel depends on that shapes cannot prove, such as `use_qk_norm`, attention bias, activation, attention window, shared experts, hyper-connection streams, loop count and `rope_theta`. The vendor `model_type` is printed, never keyed.

The registry maps that key to ordered candidates, each with `introduced_in` and `last_validated_in` versions. Selection prefers:

1. exact structure and graph flags;
2. exact quantisation plan;
3. a device feature set the candidate supports;
4. the fastest measured candidate, separately for prefill and decode;
5. the highest version within measurement noise.

The selection report prints the chosen binary and code path, the version that introduced it, the version that last validated it, the reason, and any fallback. `oxide model plan` shows the report before loading. `oxide run` refuses an unknown variant rather than falling back.

`--force-path` exists for diagnostics and is refused in serve mode. The generic reference path requires `--allow-reference-fallback` and is always reported; it is never a silent default.

### 3.5 Estimate memory before loading

**In plain terms.** Oxide reads only the file headers to work out how much memory the model needs. It can size a 70 GB checkpoint in milliseconds because it does not read the weights. It then decides whether the model is fully resident, partly resident, or only streamable.

**Under the hood.** `LoadEstimate::from_path` reads `config.json` and safetensors headers, then builds a `WeightBreakdown`:

```text
dense         attention, MLP, norms
experts       routed expert tensors
ple           per-layer embedding / n-gram tables
embeddings    token embedding table
lm_head       output head
other         anything not classified
```

The estimate accounts for:

- KV bytes at the requested context and batch;
- activation and logits scratch;
- the PLE tier, which streams through a host row cache;
- the usable budget;
- pinned weights first, then as much of the expert set as fits;
- predicted expert hit rate, decode throughput and time-to-first-token.

The default reserve fraction is 0.85 of the target RAM, but the authoritative default is the operating system's available memory, not a `sysctl` total. The result is one of three verdicts:

- `RESIDENT` — everything fits with headroom;
- `PARTIAL n%` — non-expert state fits and a fraction of the experts is resident;
- `STREAM-ONLY` — even the non-expert state does not fit, so weights must stream.

A model plan is a promise. If the pinned floors do not fit, Oxide refuses before loading instead of starting and hoping the operating system will not kill it.

`--max-memory` sets a typed `MemoryLimits.max_process`, and `--max-metal` sets the optional Metal subset. An explicit process cap replaces the RAM fraction rather than stacking on top of it. When the resident state exceeds the cap, `LoadEstimate::refusal` returns the exact byte counts and the command exits with that reason. A multimodal checkpoint is planned as text only: `vision_config` is recorded, but vision tensor bytes are counted separately and never enter the resident budget or a slab. `--slots` adds the streamed arena for that many slots per layer plus the host cache headroom, so the plan accounts for the memory the streamed arm actually allocates.

### 3.6 Map and load weights

**In plain terms.** Oxide maps the checkpoint files into memory and lets the GPU read them without making a second copy when the layout allows it. Dense weights that must always be present are kept resident; routed experts are placed in a cache that can evict them; expert files that are too large to keep are read on demand.

**Under the hood.** Each safetensors shard is opened as a page-aligned `MappedFile`. On the Metal path, a shard becomes one `MTLBuffer` with `newBufferWithBytesNoCopy` where alignment and lifetime permit it. A tensor is a view:

```text
(buffer, byte_offset, shape, strides)
```

The invariant is one `MTLBuffer` per shard; tensors are offset views, never per-tensor copies. Dense weights, attention weights, norms and the LM head are members of an `MTLResidencySet`, which tells the GPU they should stay resident. Expert weights go through an expert store: bounded slot buffers, a `slot_of[]` mapping from expert id to slot, and a lease held for as long as a command buffer may read the slot.

The current CPU reference path copies values into an arena because it is a correctness reference. The production path binds weights by offset and writes activations directly into buffer offsets.

A packed slab is read through `SlabReader`, which issues `pread` at the record offset and checks the requested range before touching the file. Nothing reads the whole payload just to load one tensor. Immutable weights live in `Arc<Weights>`; a server loads them once at startup and gives every request a fresh cache over the same weights, so a request never re-reads or re-dequantizes a checkpoint.

---

## 4. The model format

**In plain terms.** Oxide reads exactly one kind of input and writes exactly one kind of output. The input is the checkpoint as it is published: `config.json`, `*.safetensors`, `tokenizer.json`. The output is one Oxide directory per model — a manifest plus slabs. No other format is a runtime format. GGUF, the MXFP4/NVFP4 microscaling formats, AQLM/QTIP codebooks and Core ML packages are never read while serving; if one is ever accepted, it is converted once, at pack time.

The reason is measured rather than stylistic. On the M3 — the design floor — decode already runs at 97–98% of peak bandwidth, so a second container cannot make tokens faster. It would add a second quantisation family, a second metadata model and a second failure surface. Two levers do move the number: fewer bytes per weight, and more quality per bit. Both live in the payload, not in the wrapper.

**Under the hood.** A packed model is a directory:

```text
~/.oxide/models/<org>/<name>-oxide/
├── manifest.json           format_version, fingerprint, code path, quant plan,
│                           per-slot bits, residency classes, capability sections
├── dense.safetensors       non-expert weights, one buffer per shard
├── experts/layer_NN.slab   one contiguous record per expert
└── ple.slab                per-layer embedding table, streamed
```

Every tensor record carries `(dtype, bits, group_size, packing, byte_offset, byte_length, checksum)`. An expert is one contiguous, page-aligned, independently checksummed record with no cross-expert interleave, so a cold read is exactly one `pread` and the neighbouring experts are never touched.

The rules that make the container safe to freeze:

- **Versioned and additive.** `format_version` is checked on load; an unknown version, unknown section or unknown packing refuses with a field-level report instead of being ignored.
- **Capability sections are declared, not guessed.** `capabilities` records which layout a pack actually wrote. `apple9` is row-major `f16`/`bf16` read by `simdgroup` kernels; `apple10` is reserved and unwritten today, so a later update can add a pre-tiled section to new packs while every existing tier keeps loading unmodified.
- **Layout is part of the payload.** A block is stored once, in the layout its kernel reads: row-major for `simdgroup`, pre-tiled 16×16 or 32×32 with innermost stride 1 and the B operand transposed for an Apple10 tensor-op section. A pack that would need a per-load repack is a format bug, not a kernel problem.
- **Quantised tiers stay inside the container.** Two-, four- and eight-bit use MLX word packing, so an MLX checkpoint ingests without a repack; six-bit is Oxide-specific and never leaves the slab.
- **Streaming is a property of the slab.** Hot four-bit and cold two-bit experts coexist in one slab through the per-slot bits descriptor, and each expert is independently readable. A second format is not needed to stream.
- **Foreign formats convert at pack time, never at run time.** `oxide model import` is the only door, and it exists only for a checkpoint a user actually has that cannot be packed from safetensors.

The freeze happens at `0.8.0`, before `1.0.0` packs anything that must never be repacked. A slab is the whole model — tens of GiB — so changing the container later would invalidate every artifact, every binary archive and every floor fixture. One reserved field costs nothing now and saves that migration.

A freeze needs evidence, so `0.8.0` also runs one real checkpoint end to end: `Qwen/Qwen3-0.6B-MLX-4bit`, an official Qwen export at about 313 MiB, packed, verified, loaded and compared against `mlx-lm` logits. It is a conformance fixture, not a supported model — no registered path, no model-list entry, no throughput claim. The point is that the first time the container holds a real checkpoint is before the format is frozen, not in the middle of `1.0.0`.

One consequence is worth stating because it looks like a missed opportunity. The Apple10 tensor op consumes `f16`, `bf16` or `f32` and has no block-scaled input, so a microscaling type such as MXFP4 would be dequantised into the threadgroup tile before the tensor op ran — which is what llama.cpp's Metal path does on M5. A block-scaled format buys nothing on this hardware that affine packing does not already buy, and it costs a second reader.

---

## 5. The memory hierarchy

**In plain terms.** Oxide uses four levels:

1. **Unified memory** for things that must be fast and always present: attention weights, norms, embeddings, the LM head, the KV cache and hot experts.
2. **A warm expert cache** for routed experts that have been used recently.
3. **The SSD** for cold experts, PLE tables and spilled KV pages.
4. **A repacked model directory** that stores experts contiguously so one expert is one read instead of nine scattered reads.

The goal is not to pretend the model fits. The goal is to keep the useful part close and make the rest cheap enough to fetch.

**Under the hood.** The planner separates `Pinned`, `Cacheable` and `StreamOnly` residency classes. `Pinned` weights are never evicted. `Cacheable` weights are routed experts with a resident slot. `StreamOnly` weights are read on demand and never alias a mapping that can be evicted.

The ledger tracks what the engine believes it has committed against a measured value. `MemoryAccount` supports `commit`, `release` and `reconcile`; `drift()` is the difference between the two views. A soak run asserts that drift returns to zero. `MemorySnapshot` is the single structure the CLI, TUI and GUI render, so three frontends cannot disagree about how much memory is in use.

### 5.1 Expert streaming

**In plain terms.** A mixture-of-experts model contains many small expert networks, but each token uses only a few. Oxide keeps the frequently used experts in memory and swaps the rest in from SSD. An expert is immutable: evicting it means dropping the slot, never writing it back.

**Under the hood.** The production design uses:

- 16 KiB page slots in chunk buffers no larger than `maxBufferLength`;
- a `slot_of[]` indirection so a kernel addresses an expert through its current slot;
- one kernel set for resident and streamed experts, so the two paths cannot drift numerically;
- resident-first ordering of expert groups;
- an ARC cache with a protected decode segment, so a burst of routing does not evict the experts the current decode depends on;
- prefetch from an exponential moving average and a Markov predictor, optionally informed by the router shadow;
- a bounded pool of parallel `pread` readers, `F_NOCACHE`, whole-page reads, double-buffered staging and `MTLEvent` ordering between the prefetch and compute queues;
- a host-RAM expert cache between SSD and GPU slots, so a GPU eviction does not force another SSD read;
- admission control that refuses work rather than letting the operating system swap.

The cache is bounded by the process memory limit, not by a separate number that can drift. The eviction path drops slots only; no expert is ever written back.

### 5.2 Mixed precision

**In plain terms.** Important weights can stay at higher precision while cold experts use fewer bits. That buys more resident model for the same memory, at a quality cost that is measured rather than assumed.

**Under the hood.** The quantisation plan is per module, not uniform per checkpoint. `ModuleClass` classifies tensor names into embedding, attention, MLP, head, norm and other. A `QuantPlan` assigns an affine scheme per class and allows exact-name or suffix overrides for individual tensors. The loader validates that a group size divides a module's row width.

The affine format stores a group scale and bias as `f32` in the reference implementation and `half` in the GPU kernels. Two-, four- and eight-bit layouts match MLX word packing; six-bit is engine-specific. The GPU kernel does not dequantise the whole tensor: it reads packed values and accumulates in the same pass, which is the only way the bandwidth saving survives.

The cold tier is a quality decision, not a size decision. Two-bit experts halve the bytes that must stream from SSD on a 32 GB machine, which is the whole bottleneck there, but a model whose floor fails at two bits ships four-bit cold experts and pays the I/O. The per-slot bits descriptor in the slab lets one model hold both tiers in the same dispatch surface: the kernel reads the slot's bit width, so the resident and streamed arms cannot drift apart. The committed quant ladder — bytes per weight, unpack cost, top-1, mean KL and NLL delta per tier — decides the default, and the model's own floor has the veto.

---

## 6. Tokens and text

**In plain terms.** Models do not read letters. They read token ids. A tokenizer turns text into those ids and turns generated ids back into text. Oxide supports the byte-level BPE tokenizer used by the target checkpoints and refuses tokenizer types it does not implement instead of guessing.

**Under the hood.** `Tokenizer` parses Hugging Face `tokenizer.json`. Encoding is:

1. match added/special tokens before the pre-tokenizer;
2. split the remaining text with the checkpoint's regex;
3. map each byte to a printable glyph;
4. merge adjacent glyphs by BPE rank.

Decoding is the inverse. Strict decoding reports invalid UTF-8; `decode_lossy` exists for streaming frontends that must never fail. `StopSequences` matches generated text incrementally across token boundaries, retaining only the longest possible suffix, so a stop string split across tokens is still detected without rescanning the whole output.

The tiny reference model has a 128-token vocabulary. The current `oxide run --reference-demo` path uses a real tokenizer when one is present and folds ids into the reference vocabulary; otherwise it maps bytes into the range. That is a test path, not a claim about production tokenisation.

---

## 7. The model graph

**In plain terms.** A graph is a recipe. Each node reads some buffers, writes another, and the engine executes the nodes in a fixed order. Oxide builds the recipe once and reuses it, rather than deciding at every token what to do.

**Under the hood.** `graph` defines:

- `BufferRole::{Persistent, Output, Scratch}`;
- `BufferSpec { name, role, len }`, with lengths in `f32` elements;
- `Op::{Embedding, RmsNorm, MatMul, Rope, Attention, SiluMul, AddInplace}`;
- `Node { label, op }` and its `reads`, `writes` and `mutates_in_place` sets.

Validation rejects unknown buffers, writes to persistent buffers, reads before writes, values that are never written, multiple writers and length mismatches. The schedule is computed once and obeyed. Scratch lifetime analysis lets the arena reuse a buffer after its last reader, so a deep stack does not allocate a new activation per node.

The CPU reference executor resolves weights by name every step and never copies them; it writes into the arena at per-node offsets. The production Metal executor uses the same graph and schedule but binds buffers directly, so a graph bug is caught once against the reference rather than separately per backend.

`graphs::dense_attention` builds a plain decoder stack for the `ReferenceConfig`. Its persistent tensor names are the contract between the graph and the model's weight views:

```text
token_embedding, final_norm, lm_head,
layers.{i}.attn_norm, wq, wk, wv, wo,
layers.{i}.ffn_norm, w_gate, w_up, w_down
```

The names must agree with `ReferenceModel::weight_views`; a mismatch is a hard error, not a missing-weight fallback.

### 7.1 Attention

**In plain terms.** Attention lets each token look at earlier tokens. The model asks "which previous positions matter for this one?" and mixes their values accordingly.

**Under the hood.** Oxide uses grouped-query attention. Query heads are divided into groups; each group shares one key head and one value head. For each head:

```text
score[p] = dot(q, k[p]) / sqrt(head_dim)
weights  = softmax(score)
out      = sum_p weights[p] * v[p]
```

The reference implementation uses a causal cache: the current token has already been appended, so the score loop covers exactly the positions that may be attended to. The scale is `1 / sqrt(head_dim)`. The KV layout is `positions * kv_heads * head_dim`, newest last. The CPU reference allocates one score vector per layer call; the Metal kernel tiles the same computation and keeps scores in threadgroup memory.

Prefix sharing means two sequences with the same prompt can point at the same physical KV pages, so the attention kernel reads the same bytes for both.

### 7.2 Recurrent and hybrid layers

**In plain terms.** Some target models replace most attention layers with a recurrent mixer. A recurrent layer keeps a fixed-size summary of the past instead of a growing cache. The result is much less memory at long context, at the cost of a different kind of computation.

**Under the hood.** `LayerKind` distinguishes `Attention` from `Recurrent`. The configuration can declare a `layer_types` list or a Nemotron-style `hybrid_override_pattern` such as `*M*M` (`*` attention, `M` recurrent). The fingerprint records one `A` or `R` per layer, so two models with the same parameter count but a different hybrid split are not confused.

Gated DeltaNet (GDN) is the recurrent family in the target models. It carries a fixed state per layer rather than a KV cache that grows with context. The engine's memory plan reserves that state separately from KV. A hybrid model therefore has two cache budgets: paged KV for its attention layers and recurrent state for its GDN layers.

### 7.3 Hyper-connections and looped blocks

**In plain terms.** Some models reuse a block of layers more than once, or mix several residual streams instead of one. That increases effective depth without increasing the number of distinct weights.

**Under the hood.** `pipeline` defines looped layer blocks:

- `LoopSpec` names the layer range, pass count and mixers;
- `PassSchedule` gives each pass its own KV offset (`pass * layer_count`);
- `Mixer::{None, Convex { weight }}` controls how residual streams combine;
- `HaltPolicy::{Fixed, Confidence { threshold, min_passes }, Entropy { ... }}` decides when a loop stops.

The mechanism is separate from the concrete layers: the caller supplies a stage closure that binds real layers and KV state. A two-pass loop is required to be bitwise identical to running the same passes manually, which is how the loop machinery is tested without a model.

---

## 8. Mixture of experts

**In plain terms.** A mixture-of-experts model has many expert subnetworks per layer, but a router sends each token to only a few of them. The model can have a huge parameter count while each token only pays for a small part of it.

**Under the hood.** For each MoE layer:

1. the router computes a score per expert;
2. the top `k` experts are selected;
3. each selected expert computes its gate/up/down projection;
4. the outputs are weighted and combined;
5. a shared expert, when present, is added independently of routing.

The expert matrices are the streamable part. The router, norms and shared expert stay resident. `ResidencyStrategy::MoePle` describes a model with both routed experts and a per-layer embedding table, which is the Qwen4 family's shape.

The kernel plan fuses `moe_plan`, `moe_gu`, `moe_down` and `moe_combine` so the router decision and the expert reads stay on the device. The plan does not launch a separate kernel per expert; it groups work by the slots the router selected.

The important performance number is not "how many experts exist" but "how many expert bytes must be read per token". A 256-expert model with top-8 routing reads eight experts per layer, not 256. The expert cache's hit rate is therefore a first-class metric, reported next to tokens per second.

### 8.1 PLE and sparse attention

**In plain terms.** Some large models carry a per-layer embedding table (PLE) and use sparse attention at long context. The PLE is another streamable table; sparse attention reads only the positions that matter instead of the whole context.

**Under the hood.** The PLE is classified separately in `WeightBreakdown` and can be resident, streamed, or read through a host row cache. It is never treated as dense pinned weight, because its size is comparable to a small model on its own.

Sparse attention changes which KV pages a layer reads. The plan still uses the same paged cache, but the attention kernel receives a selected set of positions or pages. The context governor can trade resident experts for a larger KV pool, but it must not evict KV pages that an in-flight attention window is using; that is a lease, not an LRU decision.

---

## 9. The KV cache

**In plain terms.** When a model reads a prompt, it stores intermediate key and value vectors for every token so it does not have to recompute them on the next step. That store is the KV cache. It grows with context length, so Oxide pages it like virtual memory and can spill cold pages to disk.

**Under the hood.** `KVStore` is a fixed pool of 64-token pages per layer. A sequence owns a block table of physical page ids; growing a sequence appends a page id, it never copies the sequence. A page has a token count, a reference count and an optional prefix hash.

Page geometry is frozen early because the attention kernel reads whole pages:

```text
bytes_per_page  = 2 * 64 * layers * kv_heads * head_dim * element_bytes
bytes_per_token = 2 * layers * kv_heads * head_dim * element_bytes
```

The `2` is K and V. `element_bytes` is 2 for fp16/bf16 and 1 for int8, so a codec can change without changing the allocator.

Prefix sharing is by content hash under the same model revision. Identical page contents resolve to the same physical page, and a refcount keeps it alive while any sequence refers to it. A shared page cannot be appended to while another sequence owns it; that is `KVError::SharedWrite`, and the writer must copy or allocate a new page. Copy-on-write is the price of sharing, and the error makes the choice explicit.

### 9.1 GPU planes

**In plain terms.** The GPU needs the cache in a layout its kernels can read quickly. Oxide stores one contiguous key buffer and one value buffer per layer, and the host block table points into them.

**Under the hood.** `GpuKvPlanes` allocates one `MTLBuffer` per layer per side. A physical page number is exactly the offset into a plane. Two sequences that share a prefix point at the same page and therefore the same GPU bytes, so prefix sharing costs no extra GPU memory.

The plane is byte-addressed. `KVCapacity::element_bytes` describes the current codec, and `write_page`/`read_page` move encoded bytes rather than assuming `f32`.

### 9.2 KV codecs

**In plain terms.** The cache can be compressed. Less precision means more context fits in the same memory, but the model must still produce sensible answers. Oxide has several codecs and tests each against a reference.

**Under the hood.** `oxide-quant::kvcodec` provides:

- `AffineKv` at 4 or 8 bits — cheap, no transform, always available;
- `Int8Kv` with one signed scale per head — near-lossless for keys, whose distribution is close to Gaussian;
- `TurboKv` with `Mse`, `Prod` or `Split` variants — a deterministic Walsh–Hadamard rotation followed by a scalar quantizer;
- `TurboKv` `Polar`/`PolarProd` — the rotated vector is stored as radius/angle pairs so a coarse radius code does not destroy direction.

The transform has a fixed, data-independent ordering: no randomness and no pivots, so encode/decode is reproducible bit for bit. Tokens are stored token-major, so a context is a contiguous byte range and two contexts concatenate by `memcpy`. Quantizing one head never reads another, which lets a tile be decoded inside an attention kernel.

### 9.3 Spills and leases

**In plain terms.** If memory runs low, Oxide can move KV pages to SSD. It never writes expert weights back, because experts are immutable and can be re-read from the model file. A page being read by the GPU cannot be moved until the GPU is done with it.

**Under the hood.** `LeaseTable` hands out a lease for every page a command buffer or streamed mapping holds. A lease is valid only for the generation that acquired it; `end_generation(owner)` revokes the rest, so a torn-down slot cannot leave a mapping alive. `SpillStore` is the only writer to the on-disk cache. It stores KV and expert payloads through `oxide_io::Cache`, which is crash-safe, and evicts in insertion order so a bounded cache stays bounded.

Only KV is written back to disk. Experts are dropped and re-read from the immutable checkpoint. `BufferLease` is released only after command-buffer completion. Those two rules are what make eviction safe without a write-back protocol.

---

## 10. Prefill and decode

**In plain terms.** Reading the prompt is one workload; writing the answer is another. Prefill is a big batch of work, decode is a long sequence of tiny steps. Oxide schedules them differently because the hardware bottleneck is different.

**Under the hood.** Prefill processes prompt tokens in chunks small enough to fit the activation budget. It writes K/V pages as it goes and produces the first logits. Decode runs one token per sequence per step, so its arithmetic intensity is low: every step reads the weights and the KV cache and produces one token.

The graph schedule is static, but the launch shape changes. Prefill uses matrix-matrix kernels (`M >= 32`) with 64x64 or 128x64 tiles, a K-step of 32 and double buffering. Decode uses GEMV kernels (`M <= 16`) that split the K dimension across 2–4 simdgroups and target at least 80% of memory bandwidth. Batching several requests turns decode back into a skinny matrix-matrix problem and amortises the weight read, which is why the scheduler exists.

The `LoopExecutor` runs a schedule over a stage closure. It uses the same pass schedule for prefill and decode; only the token count and kernel selection differ.

---

## 11. Scheduling and slots

**In plain terms.** A server may have several requests at once. Oxide gives each request a slot, lets each run for a short turn, then moves to the next. That keeps one long generation from freezing everyone else's first token.

**Under the hood.** `slots` defines a `Scheduler<S>` over per-slot state `S`. A slot has an id, a lifecycle state, its token history and its model state. The states are `Free`, `Prefilling`, `Decoding` and `Done`.

Decode runs in turn quanta of 30 ms. `Scheduler::step` starts at a cursor, runs each schedulable slot once, and closes the quantum when the clock passes the deadline or every slot has had a turn. Admission happens between quanta only, so a step never observes a slot set that changed underneath it. The clock is injected, so a test can drive thousands of quanta without sleeping.

The scheduler does not know what a model is. The caller's `run` closure advances one slot and reports `SlotProgress`. That keeps the scheduler free of Metal, weights and shape logic.

`PrefixCache` stores a finished slot's token prefix and checkpoint. A later request that starts with the same tokens restores the checkpoint instead of re-prefilling. Entries are matched by exact token comparison, not by a hash, so there is no collision story; the cost is bounded by the number of cached prompts. `finish` parks the slot in the cache; `release` frees it without caching.

---

## 12. Sampling

**In plain terms.** The model produces a score for every possible next token. The sampler turns those scores into one choice. Temperature controls randomness, top-k and top-p restrict the candidate set, repetition penalty discourages repeated tokens, and a seed makes the result reproducible.

**Under the hood.** `Sampler` applies a fixed order:

1. repetition penalty over the history;
2. temperature;
3. top-k;
4. top-p;
5. min-p;
6. normalise and draw one uniform value.

`temperature == 0` is greedy and consumes no RNG, so `--spec 0` can be a byte-identical equality test. The RNG is `Rng64`; a seed and a token history determine the output. Sampler configuration is validated up front: non-finite temperature, an out-of-range `top_p`, a negative `min_p` or a non-positive repetition penalty is an error, not a clamp.

The final draw consumes exactly one uniform value. That is a deliberate determinism property: changing the candidate filter must not change how many random numbers the stream consumes.

---

## 13. Speculative decoding

**In plain terms.** Guessing is cheaper than checking. A small proposer guesses several tokens, and the big model checks all of them in one pass. If the guesses are right, the engine gets several tokens for the price of one verification. If they are wrong, it keeps the correct prefix and continues.

**Under the hood.** `spec` splits the problem into three pieces:

- **Propose** — `propose` guesses tokens. A bad guess costs time, never correctness, so the proposer can be heuristic: n-gram, a smaller draft model, MTP heads, DFlash/DSpark, or a tree over per-position distributions. `MAX_DEPTH` is 8.
- **Verify** — `verify` decides which guesses the target agrees with. `Verifier::Exact` is the only mode that claims distributional equality; a greedy verifier is cheaper but not exact.
- **Accept** — `accept` turns verified rows into tokens as a device pass, so the accept loop does not ping-pong to the host per token.

`SpecDecoder` ties them together. `depth == 0` takes the plain greedy path, which is why `--spec 0` is an equality test rather than a second implementation. With a tree proposer, the tree is built best-first under a measured row-cost budget, an ancestor mask keeps the tree consistent, and the accept kernel handles the whole tree in one pass.

`SpecStats` reports cycles, drafted tokens, accepted tokens, rejections and bonus tokens. Acceptance is `accepted / drafted`; tokens per cycle is `(accepted + bonus) / cycles`. The bonus token is the one the verifier already predicted and greedy decoding can take for free.

The 0.5.0 gate measured exactness at 3.89e-4 over 1e6 samples and verified that `--spec 0` is byte-identical to plain decoding. Cancellation checks at the top of every cycle and every drafted token, and leaves the KV cache holding exactly the produced prefix.

---

## 14. Reasoning output

**In plain terms.** Some models write a private reasoning block before the answer. Oxide separates the two so a client can render thinking differently, enforce a thinking budget, and decide what to keep in the cache afterwards.

**Under the hood.** `ReasoningSplitter` watches the decoded text for `open` and `close` markers (default ` thinking` and `</think>`). A marker can be split across tokens, so the splitter holds back the longest tail that might still become a marker and emits everything before it. Nothing ambiguous is forwarded.

A token budget is counted per decoded token while inside the block. When the budget is exhausted, the splitter forces the transition to content. The opening marker's own token counts, so a budget of zero closes the block immediately.

`PostThinking` has three policies:

- `Keep` — leave reasoning tokens in KV; cheapest, right for multi-turn work that may refer back;
- `Prune` — drop the reasoning span and keep the prefix; the next request re-prefills only what was dropped;
- `DropAndReprefill` — drop the span and re-prefill from scratch when the scratch work actively hurts later turns.

The splitter is single-use per turn; `finish` flushes the tail. A marker in the answer after the block has closed is literal text, not a second block.

---

## 15. Adapters (LoRA)

**In plain terms.** One base checkpoint can serve many task adapters. An adapter is a pair of small low-rank matrices that adjust some of the base model's projections; it is megabytes where the base is gigabytes. Oxide attaches one per request, so a server can answer as a coding assistant for one call and a translator for the next without loading a second model or copying the base weights.

There are two ways to apply an adapter and the engine chooses, not the user. If the base projection is held at 16-bit, the adapter is folded into it once at load: exact, and free per token. If the base is quantised, or the same base serves several adapters, the delta is added at runtime, because dequantising a four-bit base just to merge would give up the memory saving that made it resident.

**Under the hood.** `oxide-io::adapter` reads PEFT (`adapter_config.json` + `adapter_model.safetensors`) and MLX (`adapter_config.json` + `adapters.safetensors`) formats, including both of PEFT's key packings — with and without the `.default` suffix. A and B are `[r, in]` and `[out, r]`, in `f32`, `bf16` or `f16`. The rank-update kernels live in `oxide-ops`; `AdapterStore` in `oxide-engine` owns residency and selection.

Scaling is `s = alpha / r`, or `alpha / sqrt(r)` for rsLoRA, with per-module `rank_pattern` and `alpha_pattern` overrides. Delta accumulation is `f32` and adapter tensors are never quantised.

The attachment point is the base module decomposition, not the fused kernel's: `q/k/v/o_proj`, `gate/up/down_proj` and the GDN `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`. A fused kernel either applies each sub-projection's delta to its own slice or refuses the adapter; a delta applied to the wrong slice is forbidden rather than approximated.

The merged arm is the reference for the runtime arm. They must agree within 1e-4 maximum absolute logit difference with identical top-1 on every covered model and quant. A zero adapter and a zero-B adapter are bitwise the base.

Memory follows the same rules as everything else. Adapter bytes are charged to the ledger, the adapter is host-resident by default and promoted to a GPU buffer on first use, and eviction drops the slot — an adapter is immutable and is never written back.

Concurrency is one adapter per request. The scheduler groups rows by adapter, an unknown or evicted adapter refuses rather than answering as the base, and the KV prefix cache keys on the adapter fingerprint, so a prefix cached under one adapter is never served to another. Speculative decoding requires drafter and target to share an adapter set, and an adapter that targets expert weights is refused while those experts are streaming.

Training is out of scope — Oxide serves adapters, it does not fit them — and the first release accepts PEFT LoRA and rsLoRA only. DoRA, LoHa, LoCon, DyLoRA, QALoRA and multi-adapter stacking refuse with a typed verdict.

---

## 16. Decision models (System One)

**In plain terms.** Some models do not write text. You give them a state and a fixed list of questions, and they return one calibrated distribution per question — "refundable? no 0.94, maybe 0.05, yes 0.01". Oxide runs these natively: one prefill, one set of scores, no sampler, no decode loop, and no KV growth after scoring. A decision model cannot chat, and a chat model cannot answer a decision request; each refuses the other by type.

Targets are Kev-27B (a 27B dense base), Kev-9B/4B (a smaller base with a rank-16 adapter and a pointer head), Clef and Clef-flash (a base plus a joint schema head), and Laya `typed-decisions` / `multilingual` (a ModernBERT encoder). Text and JSON states only.

**Under the hood.** `POST /v1/systemone` takes a state and up to 64 questions; `/permute` checks option-order invariance and `/separate` scores one row per question. Three answer shapes exist:

- `noul` — no answer;
- `choice` — `choice`, `confidence`, `probabilities`;
- `score` — mean `score`, `confidence`, `legend`, `probabilities`.

Confidence is defined, not tuned per model: choice is `(p_max − 1/K)/(1 − 1/K)`, and 1 when there is a single option; score is `max(0, 1 − E|level − mode| / D)`, where `D` is the mean distance of a uniform distribution from its middle.

The execution shape is a prefill-only graph. No sampler is allocated, no decode loop exists, and the KV cache does not grow after scoring. Questions are rows over one shared state cache: KV **and** GDN conv/scan state are carried and refcounted exactly like a prefix, and positions restart after the state. Packing several questions into one masked row is allowed only on an attention-only base; on a GDN base the mask is not honoured, so each question is its own row. A bounded row budget per forward pass keeps memory flat as the question count grows.

Each checkpoint brings its own head: Kev scores the `</opt>` hidden state against the question's `<decide>` hidden state with a per-question softmax; Clef applies a four-layer routing head (width 1024, 16 heads, feed-forward 4096, two routing layers) over final hidden states; Laya mean-pools an encoder classifier over its own tokenizer. Encoding — state/question/option/decide markers, escaping, padding — is ported from each checkpoint's published template, and the template hash joins the fingerprint.

Laya is an encoder, so its path has bidirectional attention, no causal mask, no KV cache and one activation arena; a 421M f16 model must answer inside the 32 GB floor with room to spare. Kev's head ships as a `.pt` torch archive, read by a restricted reader in `oxide-io::torch`: zip container only, whitelist-only unpickler, size/alignment/shape checks, no arbitrary globals and no code execution.

Calibration is per checkpoint, and a `raw` mode returns uncalibrated probabilities. Laya's `prediction_set`, `abstain`, `unbound` and `route` surface as typed optional fields rather than being folded into the answer. Floors are accuracy, Brier and ECE per model, and determinism is a gate: the same request returns bitwise-identical probabilities, and reordering the options changes only the labels.

---

## 17. Serving

**In plain terms.** Oxide can act as a local API server. It speaks the OpenAI, Anthropic and Ollama request formats, streams responses as server-sent events, and exposes status and metrics.

**Under the hood.** `oxide-serve` builds an axum router:

```text
POST /v1/chat/completions   OpenAI chat
POST /v1/messages           Anthropic messages
POST /api/chat              Ollama chat
POST /v1/draft              checkpoint/draft helper
POST /v1/systemone          decision model: state + questions
POST /v1/systemone/permute  option-order permutation check
POST /v1/systemone/separate one row per question
GET  /status                model and engine status
GET  /metrics               counters
```

Every generative handler validates its body, turns it into one `Generate`, and either collects the engine events into a single response or forwards them as SSE. The `/v1/systemone` handlers never build a `Generate`: they score a fixed question set in one prefill and return distributions. No handler touches model state directly, which is what keeps concurrent requests isolated. A request may name an adapter, and `/v1/models` lists each adapter as a selectable model; an unknown adapter refuses rather than silently answering as the base.

The chat format belongs to the checkpoint, not to the server. `ChatTemplate::detect` reads `chat_template.jinja` first and the `chat_template` string in `tokenizer_config.json` second, then classifies the source by the markers it emits: `<|im_start|>` is ChatML, `<|start_header_id|>` is Llama 3. `oxide serve` refuses a real checkpoint that ships neither rather than guessing, and the startup block prints the chosen template and the file it came from. The synthetic reference model keeps the plain role-prefixed format.

`oxide run` and `oxide model generate` submit to this same slot engine, so the sampler, stop handling, timing and run log are one implementation. `oxide model generate` still prints raw token ids because `Event::Done` carries them. `oxide model conform` is the exception: it reads `ReferenceModel` directly because it needs every logit row, not a generation.

Every turn also reports what it cost. `PP TPS` is prompt tokens divided by pure prefill time. `TG TPS` is visible output tokens divided by decode time from the first sampled token; EOS is excluded, and a zero span reports `0.0`. The engine records admission, prefill, first token and finish, so time to first token includes model load and total time includes the whole turn. CLI commands print the block after the generated text, and all three API dialects carry an `oxide` object next to their native usage; the OpenAI SSE terminal chunk carries it too.

`RunLog` appends one JSONL line per completed turn to `~/.oxide/logs/session-<session>.jsonl`. The session comes from `x-oxide-session` on the server and from `--session` on the CLI; a missing header mints one. The line holds the prompt hash, token counts, timings and rates, not the prompt or the output text. A log write failure is reported and never fails a generation.

`ServeConfig::validate` enforces the refusal policy before binding: `--force-path` is diagnostics-only and refused in serve mode; the reference path requires `--allow-reference-fallback`. The engine actor owns the GPU state and is the sole encoder. The scheduler owns queues and slots. Blocking SSD work runs on a bounded pool, never on a Tokio worker. One command queue and one prefetch queue are ordered by `MTLEvent`.

---

## 18. Interfaces

**In plain terms.** Oxide has three frontends: a command line, a terminal dashboard and a desktop window. They show the same numbers because they read the same snapshot, not because someone remembered to format them the same way.

**Under the hood.** `MemorySnapshot` is the shared projection of the ledger and the loader estimate. The CLI prints it, the TUI renders it, and the Tauri backend serialises it.

The TUI is built around a ring-buffered transcript. Rows are wrapped once on append; a frame reads only the tail window its rectangle can show. Metrics histories are fixed-capacity rings. That makes frame cost O(viewport), not O(conversation). The measured release gate is 0.223 ms per frame and 0.67% of one core at 30 tok/s on a 20k-token transcript.

The GUI uses typed IPC: `Command` and `Event` are serde types with a `Backend` that can be driven without a webview. Tauri commands are a thin adapter behind the `tauri-shell` feature. The context slider offers 32K and 128K stops; a request between stops snaps up, and a machine limited to 32K cannot be talked into 128K.

The agent-terminal update (1.4.0) extends the TUI into an opencode/pi-class interface: a typed session protocol, append-only log, replay/resume, streaming markdown and diffs, explicit tool approval, prompt steering, compaction, branching and multi-session tabs.

---

## 19. Performance: where the time goes

**In plain terms.** For a model that fits in memory, decode speed is mostly "how fast can the GPU read the weights?". For a model that does not fit, it is also "how fast can the SSD deliver the experts this token needs?". Prefill is limited by arithmetic and memory bandwidth together.

**Under the hood.** A useful first approximation for decode is:

```text
tokens/s ≈ sustained_bandwidth / bytes_read_per_token
```

`bytes_read_per_token` includes the active weights, the KV bytes read by attention, and any streamed expert bytes. A dense 27B model at 4 bits is about 17 GiB; on a 400 GB/s M3 Max that is a bandwidth ceiling in the tens of tokens per second, before overhead. A 35B-A3B model reads only a few billion active parameters per token, so it can be much faster when resident, and slower when experts stream.

Prefill is a different roofline: larger matmuls have higher arithmetic intensity, so the ceiling is compute and the achieved fraction of peak matters. Oxide reports achieved percentage of peak, not just tokens per second, because a number without a ceiling is not a performance claim.

Two hardware facts set the shape of the plan. On the M3 Max, four-bit GEMV already measures 387–391 GB/s against a 400 GB/s peak — 97–98% — so on the floor machine there is nothing left for a kernel to win; the remaining lever is fewer bytes per weight, which is why the cold tier matters more than a rewrite. On Apple10, the neural accelerators behind Metal 4 tensor ops raise the prefill ceiling, but they take `f16`, `bf16` or `f32` operands and no block scale, so an Apple10 layout is an additive slab section used for prefill while the canonical Apple9 layout remains the one every model is judged by. An M5 base has 153 GB/s against the M3 Max's 400 GB/s, so it is not uniformly the faster machine at decode.

The performance targets in the README are targets, not measurements:

- Qwen3.8-27B, 4-bit, M3 Max: 15–17 tok/s; with MTP depth 3: 35–45;
- Qwen4-35B-A3B resident: 90–130 tok/s;
- Flash-Next 64 GB with 2-bit experts: 45–60 tok/s;
- Flash-Next 32 GB at 32K: 4–7 tok/s.

Every kernel change that touches a model path must pass that model's floor file. A regression beyond the floor is a failure, not "close enough".

### 19.1 Thermal and memory pressure

**In plain terms.** A hot laptop cannot sustain full clocks, and a machine under memory pressure may kill a process. Oxide slows down deliberately before the operating system makes the decision for it.

**Under the hood.** `Governor` combines two signals. Thermal state comes from `ProcessInfo.thermalState`:

```text
Nominal   spec depth 6, batch 8, pause 0 ms
Fair      spec depth 4, batch 6, pause 0 ms
Serious   spec depth 2, batch 4, pause 5 ms, shed background
Critical  spec depth 0, batch 1, pause 50 ms, shed background
```

A hotter state is adopted immediately. Cooling requires three consecutive cooler readings, so one noisy sample cannot restart a thermal cycle. Memory pressure is bucketed by headroom against the ledger budget: below 2% is `Jetsam`, below 8% is `Critical`, below 15% is `Warn`. The eviction order is experts first, then KV spill, then admission refusal, because experts are recoverable from SSD and KV pages cost a recompute. `Jetsam` evicts all experts, spills half the KV pages and refuses new work.

`MemoryAccount` is the accounting half: it commits, releases and reconciles bytes and reports drift. The policy is pure and testable by construction; the soak run proves the accounting returns to zero.

---

## 20. Failure, refusal and crash safety

**In plain terms.** Oxide is designed to say no. Running an unknown model variant, guessing a memory plan, or silently falling back to a slower path would produce a confident wrong answer, which is worse than an error.

**Under the hood.** Errors are typed. `EngineError` carries configuration, quantisation, KV, graph and cancellation variants; libraries use `thiserror`, and `unwrap`/`expect` are forbidden outside tests and `main`. `unsafe` is denied in every crate except the Metal, IO and kernel crates, and every unsafe block carries a `SAFETY` comment.

The refusal policy is enforced at several layers:

- unknown fingerprint → no code path → nonzero exit;
- code path selected but not implemented → explicit error, not a fallback;
- `--force-path` → diagnostics only, refused in serve mode;
- reference path → requires `--allow-reference-fallback`, always reported;
- memory floors do not fit → refuse before loading;
- unknown `format_version` or capability section → refuse with a field-level report;
- an adapter does not match its base, kind, shape or dtype → refuse with a field-level diff;
- a decision model on a chat endpoint, or a generative model on `/v1/systemone` → refuse by type;
- cache entry does not match its manifest → discard it, keep the rest.

The derived-file cache is crash-safe by construction. Payloads are written to a temporary file, synced, then renamed. The index is written after the payload it describes and follows the same discipline. `CacheIndex::load` audits every entry and discards a missing file, a short file, a checksum mismatch, an unsafe path, an orphan or a stale temporary. A corrupt index is quarantined as `cache.json.corrupt-N` rather than trusted. A half-written slab cannot describe itself: the manifest magic, length and per-tensor checksums must all agree.

Cancellation is cooperative. `CancelToken` is a shared atomic flag checked at every token boundary and every speculative cycle. A cancelled run returns `EngineError::Cancelled` with the KV cache holding exactly the tokens already produced, so the caller can resume, release or drop the slot.

---

## 21. Testing and measurement

**In plain terms.** The engine makes claims about exactness, memory and speed. Each claim has a test that can fail.

**Under the hood.** The test layers are:

- **Unit tests** for shape, stride, quantisation and tails, with property tests for odd shapes.
- **Reference tests** against a plain CPU transformer. Golden logits compare the graph executor and the reference model; a deliberate 1% perturbation must be rejected.
- **Speculative gates** in `crates/oxide-engine/tests/spec_gates.rs`: exactness over many samples, `--spec 0` byte identity, tree constraints, cancellation with an exact prefix.
- **Floors** in `tests/floors/<model>.json`: mean KL, p99, NLL delta and top-1 flips. CI validates the floor schema and runs the model gate.
- **Fuzz targets** over config, safetensors, slab and fingerprint parsing. The 0.7.0 gate ran 1,000,000 iterations, producing 3,000,002 cases with zero panics; the release profile uses `panic = "abort"`, so a panic would abort the process.
- **Format gates**: a packed slab must read back byte-identically; a flipped byte, a truncated record, an unknown section and an unknown `format_version` all fail, and no foreign container is read at inference.
- **Quant ladder** in `tests/bench/quant-ladder.json`: bytes per weight, unpack cost, top-1, mean KL and NLL delta per tier, on a synthetic matrix and on a real `down_proj`. The real arm vetoed 2-bit cold at mean KL 0.0252 and top-1 loss 1.0, so the default stays 4-bit and the per-model floor has the veto.
- **Adapter gates**: a zero adapter is bitwise the base, the merged and runtime arms agree within 1e-4 with identical top-1, and a prefix cached under one adapter is never served to another.
- **Decision gates**: a repeated request returns bitwise-identical probabilities, reordering options changes only labels, and accuracy, Brier and ECE stay inside their per-model floors.
- **Soak runs** over leases, ledger accounting, spill insertion/eviction and cache recovery. A 24-hour run is the 0.7.0 gate; it asserts zero leaked leases, zero stale leases, zero ledger drift and zero recovery discards.
- **Interface gates**: the TUI must render a 20k-token transcript at 60 fps with under 1% CPU, and the GUI IPC types must round-trip without a window.

`cargo xtask ci` runs formatting, clippy with warnings denied, the workspace tests, the kernel digest check, the floor schema, the bench-matrix digest check, the format round-trip gate, a fuzz pass and the release TUI gate. The kernel digest in `kernels.lock` must match the compiled Metal sources; a shader change without a digest update is a CI failure.

---

## 22. One request, end to end

**In plain terms.** Here is the whole trip for a single prompt.

1. Oxide discovers the model and reads its configuration.
2. It fingerprints the checkpoint and selects a code path.
3. It estimates memory from the headers and prints a verdict.
4. It maps the shards, keeps dense weights resident, and prepares the expert cache.
5. If the request names an adapter, it resolves it, charges its bytes to the ledger and attaches it to the targeted modules.
6. The tokenizer turns the prompt into ids.
7. Prefill processes the prompt, writes KV pages and produces the first logits.
8. For a decision model the trip ends here: the same prefill scores every question and returns distributions, with no sampler and no decode loop.
9. Otherwise the sampler picks the first token.
10. Decode reads the weights and KV cache, produces logits, and samples the next token.
11. If speculation is on, a proposer drafts and the verifier accepts or rejects in one pass.
12. The reasoning splitter tags thinking versus answer text.
13. The stop matcher checks whether the text has reached a stop sequence.
14. The interface renders tokens, metrics and memory state as they arrive.
15. On cancel, the loop stops at the next boundary and leaves an exact prefix.
16. On finish, the slot is parked in the prefix cache or released.

**Under the hood.** The same flow with the actual modules:

```text
OxidePaths::discover_models
  -> ModelConfig::from_path
  -> ModelFingerprint::from_path
  -> Registry::select(RegistryKey)
  -> AdapterStore::resolve (only when the request names an adapter)
  -> LoadEstimate::from_path
  -> Shard::open / MappedFile / MTLBuffer
  -> Tokenizer::encode
  -> GraphSession::stream or SpecDecoder::run
       -> Executor::execute (reference)
       -> Metal graph (production)
       -> KVStore / GpuKvPlanes
       -> Sampler::sample
       -> StopSequences
       -> ReasoningSplitter
  -> CLI / TUI / SSE response
```

The reference path executes the graph on the CPU and writes activations into the arena; weights are resolved by name and never copied. The production path binds the same graph to Metal buffers, uses the paged KV planes and the quantised kernels, and keeps the command queue fed from the prefetch queue. A decision request replaces the streaming tail with `PrefillGraph::score` → the checkpoint head → a JSON answer: no sampler, no decode loop, no KV growth.

---

## 23. What is implemented today

**In plain terms.** Oxide 0.8.3 is the pre-1.0 base: the 0.8.0 format freeze, the 0.8.2 stats and run logs, and the audit fixes that 1.0.0 needs. The fingerprint distinguishes every Qwen4 switch, multimodal checkpoints drop the vision tower, slabs are read with `pread`, a server loads weights once, and a memory cap refuses before load. Every generation still reports PP TPS, TG TPS, time to first token and total time, and every completed turn lands in a per-session log under `~/.oxide/logs`. The full Qwen Metal model paths are 1.0.0–1.2.0.

**Under the hood.** As of 0.8.3:

- the end-to-end `oxide run` path is the tiny CPU reference model, selected only with `--reference-demo` after the code-path report;
- `oxide model inspect` and `oxide model plan` work from real checkpoint headers;
- the graph executor, reference model, sampler, speculative framework, KV allocator and GPU plane wrappers are implemented and tested;
- the expert store and production Metal model paths are specified for 1.0.0–1.2.0;
- the slab packer, manifest and verifier are frozen at `format_version` 1, with expert records, per-tensor checksums and capability sections; a real 704-tensor checkpoint round-trips byte-identically;
- the reference model loads from shard files or a packed slab, handles tied embeddings, non-square `q_proj`, per-head QK-Norm and group 128, and generates to EOS;
- a slab is read with `pread` per tensor or expert record, not mapped whole, and `oxide model pack` bundles the config and tokenizer beside it;
- `oxide serve` loads a real checkpoint once, shares its weights across requests, takes stop tokens and the chat template from the checkpoint, and accepts a packed directory; the conformance fixture appears in no model list and no `/v1/models` entry;
- `--max-memory` and `--max-metal` produce a typed refusal before load when the resident state cannot fit, and a multimodal checkpoint is planned as text only;
- every generation reports PP TPS, TG TPS, prefill, decode, TTFT and total time, with EOS excluded from output tokens;
- `oxide run`, `oxide model generate` and `oxide serve` append one JSONL line per session, keyed by prompt hash rather than prompt text;
- the format scope is locked: there is no GGUF, Core ML or microscaling runtime reader, and none is planned;
- adapters (1.5.0) and decision models (1.6.0) are committed in the plan and not implemented;
- the TUI and GUI are implemented at the dashboard level; the agent terminal is 1.4.0;
- packaging produces an ad-hoc signed DMG and a Homebrew cask; notarization is deferred until an Apple Developer ID is available.

That distinction matters for reading this document: the architecture is the design the code is converging on, and the current release is honest about which parts are still reference implementations.

---

## 24. Glossary

**In plain terms.** A few terms recur throughout this document. This section is a quick reference, not a required read.

**Under the hood.** Definitions use the concrete names that appear in the source, so each entry can be found by searching the workspace.

**Adapter** — a small low-rank pair of matrices attached to a base model's projections, so one base can serve many tasks.

**Attention** — the operation that lets a token weigh earlier tokens.

**Bandwidth-bound** — performance limited by how fast memory can deliver bytes, not by arithmetic.

**Capability section** — a manifest region describing a weight layout for one GPU family, so one slab can serve Apple9 and Apple10 without a repack.

**Code path** — a registered implementation for an exact model, quantisation and device combination.

**Decision model** — a model that returns a calibrated distribution per question in one prefill pass, with no sampling and no decode loop.

**Decode** — producing one token per step after the prompt is processed.

**Expert** — one subnetwork in a mixture-of-experts layer, selected by a router.

**Fingerprint** — a stable hash of a model's configuration and tensor census.

**Format version** — the integer in `manifest.json` that names the slab contract; an unknown value refuses instead of being guessed.

**GEMV / GEMM** — matrix-vector and matrix-matrix multiplication; decode and prefill respectively.

**KV cache** — stored key and value vectors for tokens already processed.

**Lease** — a hold on a cache page or expert slot that prevents eviction while the GPU may read it.

**Logits** — unnormalised scores over the vocabulary before sampling.

**MoE** — mixture of experts; a layer with many expert subnetworks and sparse routing.

**Prefill** — processing the prompt in a batch before decoding.

**Quant ladder** — the committed table of bytes per weight and quality per tier that fixes the cold-tier default.

**Quantisation** — storing weights or cache values in fewer bits, with scales and biases.

**Residency set** — a Metal set of buffers the GPU should keep resident.

**RoPE** — rotary position embedding, applied to queries and keys.

**Slab** — one contiguous, page-aligned, checksummed on-disk record of a weight group; read whole, never rewritten in place.

**Speculative decoding** — drafting several tokens and verifying them in one target-model pass.

**Tensor op** — a Metal 4 matrix operation on the GPU's neural accelerators, available on Apple10 and capability-gated.

**TTFT** — time to first token.

**Unified memory** — Apple Silicon memory shared by CPU and GPU, counted once rather than as separate RAM and VRAM.

---

*This document describes Oxide's architecture and execution model. Measurements are from the 0.8.2 tree; model-specific performance claims become measurements only when the corresponding floor and bench matrices exist.*
