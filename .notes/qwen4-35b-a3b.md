# Oxide: Qwen4-35B-A3B MLX Quantized Checkpoint Support

**Document type:** Architecture / implementation-planning brief
**Audience:** AI coding-agent planner and implementation agents
**Project:** Oxide - native Rust + Metal LLM inference for Apple Silicon
**Target model:** `Qwen/Qwen4-35B-A3B` and compatible MLX-converted checkpoints
**Requested weight widths:** affine 2-bit, 4-bit, 6-bit and 8-bit
**Primary hardware:** Apple Silicon M-series, unified memory, Metal
**Status:** Planning input; implementation details must be verified against the checked-out source and exact checkpoint revisions.

---

## 1. Mission

Add reliable, performant support in Oxide for loading and executing Qwen4-35B-A3B checkpoints distributed in MLX-compatible format at 2-, 4-, 6- and 8-bit affine quantization.

This is not a request to embed Python, link MLX, or port MLX as a runtime dependency. Oxide remains a native Rust + project-owned Metal inference engine.

The intended outcome is:

1.  Oxide can inspect and load supported MLX/Safetensors Qwen4 checkpoints.
2.  Oxide correctly interprets each checkpoint's actual per-tensor quantization metadata and packed representation.
3.  CPU reference dequantization and Metal kernels agree with MLX reference behavior.
4.  Existing Qwen4 execution paths can consume the supported quantized weights without silently reinterpreting one format as another.
5.  The 2/4/6/8-bit paths are measured independently for correctness, memory footprint, prompt processing (PP), token generation (TG), and time-to-first-token (TTFT).
6.  Unsupported or mixed checkpoint layouts fail clearly rather than being guessed.

**Do not optimize for a nominal bit width alone.** A model advertised as "4-bit" can contain BF16 tensors, 8-bit router tensors, differently quantized embeddings, and per-module overrides. The loader must use the actual checkpoint metadata and tensor inventory.

---

## 2. Current Oxide state: findings from the repository

The planner must re-check the live checkout before designing changes. The following reflects the repository inspected while preparing this document.

### 2.1 Existing workspace boundaries

The current architecture already has suitable separation:

| Crate / directory | Existing responsibility | Relevance |
| - | - | - |
| `oxide-tensor` | Shared dtype, shape, layout and quantization descriptors | Represent format-neutral quantization metadata |
| `oxide-io` | `config.json`, Safetensors mmap, shard index, tensor census, estimates, slabs | Parse and map MLX checkpoints |
| `oxide-quant` | CPU affine codecs, dequantization, reference GEMV, quant plans | Correct MLX bit packing and CPU reference |
| `oxide-ops` | CPU reference ops and Metal wrappers | Dispatch quantized GEMV/GEMM |
| `oxide-engine` | Qwen4 model and GPU runtime, expert staging, scheduling | Consume quantized tensor descriptors |
| `metal/` | Project-owned Metal kernels | Q2/Q4/Q6/Q8 execution kernels |

Keep these boundaries. `oxide-io` must remain a host-side I/O crate and must not gain Metal dependencies. `oxide-quant` must remain CPU-only. Metal calls belong behind the existing `oxide-metal` / `oxide-ops` boundaries.

### 2.2 Existing quantization implementation

The inspected `crates/oxide-quant/src/affine.rs` currently documents:
- 2-, 4- and 8-bit low-first packed `u32` words as MLX-compatible.
- 6-bit as an Oxide-specific layout with five values per `u32` word and two unused high bits.
- `Affine::new` requires groups to align to the local `values_per_word` rule.
- CPU quantize, dequantize and matvec use that same local layout.

The current 6-bit layout is **not a valid decoder for arbitrary MLX 6-bit checkpoint tensors**. Do not retain it as the implicit meaning of `bits == 6`.

The inspected `crates/oxide-tensor/src/quant.rs` allows 2, 3, 4, 5, 6 and 8-bit descriptors, but currently validates group size as a power of two. This may be appropriate for current Oxide formats but must be checked against the exact supported MLX checkpoint profiles rather than assumed universally.

The inspected `crates/oxide-engine/src/qwen4.rs` currently rejects a Qwen4 checkpoint unless the top-level quantization metadata reports 4 bits. The Qwen4 runtime also constructs GPU affine views using 4-bit-oriented row-stride assumptions in at least one path. Those assumptions must be removed or made explicitly format-aware before claiming support for other widths.

The repository already has Q2/Q4/Q6/Q8 Metal GEMV kernel families. Their existence does **not** prove that their packed layouts match MLX. Audit their code, argument contracts, row addressing, side-tensor dtypes and tests.

### 2.3 Existing storage and model loading

`oxide-io` already maps Safetensors shards without copying tensor bodies, builds a cross-shard tensor index, and reads MLX-style `config.json`.

Preserve the header-only inspection path:
- Parse metadata and Safetensors headers without reading all tensor payloads.
- Validate tensor shapes, dtypes, byte ranges, duplicate names and shard indexes.
- Use mmap-backed views for tensor data.
- Keep loading, memory estimation and model planning separate from GPU allocation.

Do not convert the complete checkpoint to BF16 just to make the current runtime work. That would defeat the memory and bandwidth purpose of quantized inference.

---

## 3. What "MLX format" means for this task

MLX is Apple's array and machine-learning framework, not a single model container format.

Most public MLX model repositories relevant here are directories containing:
- `config.json`
- one or more `model*.safetensors` shards
- `model.safetensors.index.json` when sharded
- tokenizer files (`tokenizer.json`, tokenizer configuration, vocabulary/merges or model-specific tokenizer assets)
- chat template files, commonly `chat_template.jinja`
- optionally processor / vision configuration and processor assets
- optional conversion metadata or model-specific Python files

The actual tensor payloads are ordinary Safetensors tensors. MLX-specific semantics are carried by the tensor naming/layout conventions and model configuration, including quantization metadata.

A Safetensors file does not, by itself, tell Oxide that a `U32` tensor is a 4-bit quantized matrix. 

The loader must correlate:
- model architecture and module geometry
- quantization metadata in `config.json`
- the presence and shapes of `.weight`, `.scales`, and `.biases` tensors
- actual Safetensors dtypes and shapes
- any per-module quantization overrides.

### 3.1 Typical MLX affine tensor triplet

For an affine-quantized module, expect tensors conceptually named:

``` text
<module>.weight
<module>.scales
<module>.biases
```

The packed weight codes are stored in an integer tensor (commonly `U32` in MLX affine checkpoints). Scales and biases are separate tensors. The scale/bias storage dtype can be BF16 or another supported floating dtype and must be read from the Safetensors header, not assumed.

The affine reconstruction is:

``` text
dequantized_weight = quantized_code * scale + bias
```

The bias is an additive offset. Do not reinterpret it as an unsigned zero-point without converting the representation correctly.

The exact quantized module shape is not the same as the original logical matrix shape. The loader must reconstruct the logical input dimension from the packed tensor shape and bit width using the MLX packing convention.

### 3.2 Affine quantization semantics

MLX affine quantization groups consecutive values along the last dimension of a row. For each group:

``` text
max_value = max(group)
min_value = min(group)

scale = (max_value - min_value) / (2^bits - 1)
bias  = min_value

code = round((value - bias) / scale)
code = clamp(code, 0, 2^bits - 1)

reconstructed = code * scale + bias
```

A constant group requires a zero-scale-safe path. The reconstructed value must remain the constant bias; no division by zero is allowed.

Important:
- The group size is the number of logical values sharing one scale/bias pair.
- Group size is independent of the bit width.
- The last logical dimension must satisfy the format's grouping constraints.
- Group boundaries and packed-word boundaries are not interchangeable concepts.
- The checkpoint's stored scale/bias precision matters for exact reference parity.
- Do not silently cast or round side tensors during loading unless the existing Oxide kernel contract explicitly requires it and the resulting error is validated.

### 3.3 Supported MLX affine widths

The MLX affine family supports 2, 3, 4, 5, 6 and 8 bits, with supported group sizes documented by MLX as 32, 64 and 128 (subject to the exact MLX version and operation constraints).

This task explicitly targets 2, 4, 6 and 8 bits.

Do not conflate affine formats with other MLX quantization modes:

| Mode | Example | In scope? |
| - | - | - |
| `affine` | 2/4/6/8-bit packed integer weights + scales + biases | **Yes** |
| `mxfp4` | 4-bit floating-point codes, E8M0 scales, no affine bias | No |
| `mxfp8` | 8-bit floating-point codes, E8M0 scales, no affine bias | No |
| `nvfp4` | 4-bit floating-point codes, E4M3 scales, no affine bias | No |
| GPTQ / AWQ / compressed-tensors | Different source packing and metadata | No, unless separately specified |

If an artifact uses a non-affine mode, reject it with a precise diagnostic. Never route it through the affine decoder because its `bits` value happens to be 4 or 8.

---

## 4. Critical issue: exact packed-bit layout

This is the highest-risk part of the task.

The current Oxide implementation assumes that every width can be represented as `floor(32 / bits)` values per `u32` word. That assumption is only safe for widths that divide 32 evenly.

For 2-, 4- and 8-bit codes, packing into 32-bit words is straightforward:

| Bits | Codes per 32-bit word | Bits used |
| - | - | - |
| 2 | 16 | 32 |
| 4 | 8 | 32 |
| 8 | 4 | 32 |

Six-bit codes do not divide 32. An MLX-compatible implementation must follow MLX's actual packing rule, not Oxide's current five-codes-per-word shortcut.

MLX's quantization implementation and current documentation must be treated as the authority. The implementation planner must inspect the exact MLX source/version used to create each target checkpoint and verify the packing rule from source and reference outputs.

A useful third-party format analysis describes MLX's non-power-of-two affine pack units as:

| Bits | Pack unit described | Packed bytes |
| - | - | - |
| 2 | 16 codes | 4 |
| 4 | 8 codes | 4 |
| 6 | 4 codes | 3 |
| 8 | 4 codes | 4 |

Treat this table as a lead to verify, not as a substitute for inspecting the pinned MLX implementation. In particular, establish whether the Safetensors payload is physically represented as U32 words, byte-packed blocks, or a layout-specific tensor shape for the exact 6-bit checkpoint. Do not infer the on-disk byte count from a logical U32 shape alone.

### 4.1 Required format descriptor

Do not make `bits: u8` the only source of truth for decoding.

Introduce or extend a descriptor that captures at least:

``` rust
struct AffineFormat {
  bits: u8,
  group_size: usize,
  mode: AffineMode,
  packing: PackingLayout,
  scale_dtype: DType,
  bias_dtype: DType,
}

enum PackingLayout {
  // Exact layouts must be specified and tested.
  MlxAffine2,
  MlxAffine4,
  MlxAffine6,
  MlxAffine8,

  // Preserve only if existing Oxide checkpoints/slabs require it.
  OxideLegacyQ6,
}
```

Names are illustrative; adapt them to existing public types and project naming conventions.

The descriptor must be derived from checkpoint metadata and tensor geometry. It must not be inferred solely from the model name or filename.

A legacy Oxide Q6 layout, if still needed for existing slab files or cached artifacts, must have an explicit identity/version and must never be treated as MLX Q6.

### 4.2 Bit extraction requirements

The CPU decoder and Metal kernels must agree on:
- code ordering (low bits first or other documented order)
- packing unit size
- whether codes can cross word boundaries
- row-start alignment
- group-start alignment
- final partial pack behavior
- endianness
- packed tensor shape and byte count
- scale/bias indexing

For non-word-aligned widths, implement extraction using the actual MLX pack algorithm. Do not use a fixed `slot * bits` shift if a code can cross the current storage word boundary.

The implementation must use checked arithmetic for byte offsets, tensor sizes and group calculations.

### 4.3 Differential conformance is mandatory

Build a small deterministic fixture using MLX itself for each target bit width and supported group size.

The fixture should include:
- known logical matrices
- negative and positive values
- constant groups
- values near quantization boundaries
- multiple rows
- dimensions that exercise group boundaries
- dimensions that exercise packed-unit boundaries
- a final group/pack tail if the format permits one

Export:
- packed weights
- scales
- biases
- logical shape
- group size
- bit width
- mode
- MLX version / commit

Compare Oxide's decoded values against MLX's dequantized values. Do not validate only Oxide's own quantize/dequantize round trip: that can allow the same incorrect packing assumption to exist in both directions.

---

## 5. Qwen4-35B-A3B architecture requirements

Qwen4-35B-A3B is not a conventional dense Transformer. The current Qwen4 runtime must remain architecture-aware; this task is primarily about quantized checkpoint ingestion and execution, not replacing the model architecture.

The current official model description identifies the following key language-model properties:

| Property | Model configuration |
| - | - |
| Main language-model parameters | Approximately 35B |
| Active parameters per token | Approximately 3B--3.8B, depending on counting convention |
| PLE / n-gram embedding parameters | Approximately 20.5B |
| MTP parameters | Approximately 2B |
| Decoder layers | 40 |
| Hidden dimension | 2,048 |
| Vocabulary | 248,320 |
| N-gram table entries | 10,000,000 |
| Routed experts per MoE layer | 256 |
| Routed experts selected per token | 8 |
| Shared expert | 1 |
| Native context | 1,048,576 tokens |

The official layer pattern is:

``` text
10 repetitions of:
  3 × (Gated DeltaNet -> MoE)
  1 × (Qwen Sparse Attention -> MoE)
```

Therefore
- 30 Gated DeltaNet layers
- 10 Qwen Sparse Attention layers
- 40 MoE blocks.

Other architecture-specific mechanisms include:
- Gated DeltaNet recurrent state and convolution history
- Qwen Sparse Attention (QSA), including its indexer and selected-block attention
- four-branch gated residual / hyper-connections
- PLE / n-gram embedding lookup and integration
- optional MTP head for speculative decoding
- separate vision encoder / processor assets in multimodal checkpoints.

The loader must parse model configuration fields rather than hardcoding all dimensions from a model name. Validate expected values for the target model, but preserve configuration-driven behavior.

### 5.1 Quantized tensor inventory

Do not assume every tensor is quantized using the headline model bit width.

The target checkpoint may contain:
- quantized linear projections
- quantized expert stacks
- quantized embeddings and PLE table
- quantized router or router gates in some conversion profiles
- BF16 norms and small tensors
- BF16 vision encoder
- integer indexes and non-weight metadata
- optional MTP tensors or no MTP tensors at all.

Each tensor must be classified from its actual header, name, model module and quantization metadata.

For every quantized module, validate: 1. packed weight tensor exists; 2. scale tensor exists; 3. bias tensor exists for affine mode; 4. expected shape and dtype are valid; 5. the logical matrix dimensions can be reconstructed; 6. group size divides the logical quantized axis; 7. all associated tensors use compatible per-module metadata.

Do not quantize or dequantize non-quantized tensors merely because the model's top-level config contains a quantization block.

### 5.2 PLE is a first-class memory concern

The PLE table is approximately 20.5B parameters and is a major component of the checkpoint's footprint.

The implementation must inspect how the target MLX checkpoint stores it:
- quantized or unquantized
- group size and bit width
- shard distribution
- tensor naming
- row geometry
- host cache and lookup path.

Do not assume PLE uses the same quantization as expert matrices. A mixed checkpoint can use a different bit width or group size for the PLE table.

Oxide already has host-side PLE row lookup/caching behavior. Preserve that architecture where possible and make the row decoder format-aware. Do not accidentally allocate or copy the entire PLE table into GPU memory.

### 5.3 MoE experts and expert streaming

The full expert bank is much larger than the active expert subset for one token. Oxide already has expert storage, slab records, host cache, prediction and GPU slot staging.

The planner must trace:
- how quantized expert tensors are represented in the source checkpoint
- whether experts are fused into stacked tensors
- how expert dimensions are reconstructed
- how per-expert slices align with packed data and scale/bias groups
- whether the existing slab layout preserves the source format
- how streamed expert bytes are uploaded to the GPU
- how the Metal GEMV kernel interprets each expert's quantization.

A critical invariant: slicing a quantized expert out of a packed tensor is only correct if its start offset is aligned to the packing and group layout. If not, either decode/repack into a canonical Oxide layout or add a format-aware slice offset. Never assume each expert begins on a word boundary without validating its dimensions.

---

## 6. Checkpoint profiles and compatibility matrix

The planner must distinguish generic MLX affine capability from the contents of a particular public repository.

Current public examples include:

| Artifact family | Observed format details | Planning implication |
| - | - | - |
| `mlx-community/Qwen4-35B-A3B-4bit` | MLX-LM conversion, affine 4-bit, group size 64; router and vision encoder BF16; MTP omitted | Important 4-bit conformance target |
| `mlx-community/Qwen4-35B-A3B-6bit` | MLX-LM conversion, affine 6-bit, group size 64; router and vision encoder BF16; MTP omitted | Primary 6-bit compatibility target |
| `mlx-community/Qwen4-35B-A3B-8bit` | MLX-VLM conversion, affine 8-bit, group size 64; broader tensor coverage; vision encoder BF16; MTP omitted | Important but uses a different conversion/runtime lineage and must be inspected separately |
| MLX 2-bit / mixed-precision community checkpoints | Some use mixed per-module quantization (for example 2/3/4/8-bit mixes), rather than a uniform 2-bit model | Do not call a mixed checkpoint "uniform 2-bit"; support per-tensor metadata or explicitly scope it out |

The existence of MLX affine 2-bit support in the framework does not guarantee that a canonical uniform 2-bit Qwen4-35B-A3B checkpoint is available from the same publisher or conversion pipeline.

For the requested 2-bit support:
- first build and validate generic MLX affine 2-bit tensor decoding
- identify a real Qwen4 checkpoint whose 2-bit tensors and metadata can be inspected
- determine whether it is uniform or mixed precision
- do not silently flatten mixed per-module quantization into a single global bit width
- if no suitable public uniform checkpoint exists, use a synthetic MLX-generated 2-bit fixture and clearly report that full-model 2-bit validation is pending.

### 6.1 Repository versions are not interchangeable

Checkpoint conversion lineage matters.

For each tested model revision, record:
- Hugging Face repository and immutable commit SHA
- source Qwen revision
- converter (`mlx-lm`, `mlx-vlm`, oMLX or other)
- converter commit / release
- MLX version
- quantization mode
- per-module bits and group sizes
- tensor dtype and shape census
- whether PLE, vision and MTP are present

Do not assume that two repositories with the same model name and nominal bit width have identical tensor names, packing, module coverage or execution requirements.

---

## 7. Recommended Oxide design

### 7.1 Preserve the current layered architecture

Recommended data flow:

``` text
MLX checkpoint directory
  |
  v
oxide-io
  - config.json
  - Safetensors index and mmap
  - tensor census
  - per-module quant metadata
  |
  v
Normalized model / tensor descriptors
  |
  +----------------------------+
  |          |
  v          v
oxide-quant       oxide-engine
  - format decoding     - Qwen4 model graph
  - CPU references    - layer/runtime planning
  - format validation   - expert/PLE placement
  |          |
  v          v
oxide-ops -----------------> Metal kernel selection
  - CPU/GPU op contracts   |
           v
         project-owned Metal
         - Q2/Q4/Q6/Q8 GEMV
         - prefill GEMM
         - expert paths
```

`oxide-io` parses storage and metadata. `oxide-quant` defines and validates quantization semantics. `oxide-ops` and Metal execute the selected representation. `oxide-engine` selects the model/runtime path.

### 7.2 Separate source format from execution format

A checkpoint's storage encoding should not be conflated with Oxide's fastest execution encoding.

Use two explicit concepts:
1.  **Source encoding** - exactly how the checkpoint stores its weights.
2.  **Execution encoding** - how Oxide chooses to represent those weights for a particular kernel and workload

Possible strategies:
- Directly execute MLX-packed weights when a Metal kernel supports the exact source layout
- Repack once at load/pack time into an Oxide-native layout when that materially improves execution
- Preserve a legacy Oxide format only for existing checkpoints/slabs, with an explicit format ID and version

Do not force every checkpoint to repack if direct execution is competitive. Benchmark both paths.

### 7.3 Per-tensor quantization descriptors

The top-level model config may contain defaults, but per-module metadata must override them.

The normalized representation should support:

``` rust
struct TensorQuantSpec {
  mode: QuantMode,
  bits: u8,
  group_size: usize,
  packing: PackingLayout,
  scale_dtype: DType,
  bias_dtype: Option<DType>,
  logical_shape: Shape,
  packed_shape: Shape,
}
```

This is illustrative. Integrate with existing `oxide-tensor` types rather than creating duplicate metadata models.

The model index should be able to answer:
- Is this tensor quantized? 
- Which mode? 
- Which bit width? 
- Which group size? 
- Which packing? 
- What is its logical shape? 
- Where are its scale and bias tensors? 
- Which module/layer/expert does it belong to? 
- Can the selected Metal kernel execute it directly?

### 7.4 Quantization format identity

A bit width alone is insufficient. The identity must include at least:

``` text
mode + bits + group_size + packing_layout + side_tensor_dtype
```

For persistent caches, slab manifests and fingerprints, include a stable format identifier/version. Changing the decoder or packing semantics must invalidate incompatible derived artifacts.

Do not reuse cached slabs created using the existing Oxide Q6 layout as if they were MLX Q6.

### 7.5 Avoid a BF16-only intermediate

The main performance path must not: 
1. mmap quantized weights
2. expand all weights into BF16
3. upload the expanded model;
4. run BF16 inference

That would multiply memory requirements and destroy much of the bandwidth benefit.

A BF16 expansion is acceptable for:
- tiny correctness fixtures
- CPU reference comparisons
- optional offline repacking
- diagnostics

For production inference, preserve packed weights or repack directly into a supported compact execution format.

---

## 8. Metal kernel requirements

The current Metal tree already has Q2/Q4/Q6/Q8 GEMV and several GEMM variants. Audit before adding kernels.

For each kernel family, document:

| Concern | Required audit |
| - | - |
| Packed code extraction | Exact MLX layout, including 6-bit |
| Row stride | Correct packed byte stride for logical columns |
| Group indexing | Scale/bias group index for each element |
| Side tensor dtype | BF16/F16/F32 load and conversion behavior |
| Expert offset | Correct base offset for an expert slice |
| Alignment | Packed word / byte alignment |
| Tail handling | No out-of-bounds reads for valid matrix tails |
| Accumulation | Defined precision and reduction order |
| Prefill | Correct multi-row GEMM behavior |
| Decode | Efficient M=1 GEMV behavior |
| Batch | Correct row/batch strides |
| Fused paths | No hidden assumption that weights are Q4 |

### 8.1 GEMV / decode

Token generation is usually the bandwidth-sensitive path for a small batch.

Requirements:
- avoid unpacking the full matrix into temporary FP16/BF16 buffers
- load packed values efficiently
- fuse scale/bias application into the dot-product path where practical
- avoid repeated format branching inside the innermost loop
- specialize pipelines by packing format and bit width
- benchmark expert and dense projections independently
- preserve the existing pre-encoded dispatch model in `qwen4_gpu`

### 8.2 GEMM / prefill

Prompt processing has more rows and can be compute-heavy.

Requirements:
- evaluate direct quantized GEMM versus repack-to-dense/temporary formats
- benchmark row-count regimes, not just one large batch
- handle chunked prefill and batch tiles
- avoid repeated repacking on every prompt chunk
- ensure all projection and expert paths use the same validated format descriptor

### 8.3 6-bit must be its own verified kernel contract

Do not assume the existing `gemv_q6` shader is MLX-compatible.
The planner must compare:
- current Oxide Q6 packing
- MLX Q6 packing
- scale/bias row layout
- expert-slice addressing
- CPU decoder behavior
- shader extraction logic

If the current Q6 shader implements the legacy five-values-per-word scheme, either: - add an explicit MLX Q6 kernel path; or - repack MLX Q6 weights into the existing Oxide Q6 layout once, with tests and accounting.

The chosen path must be benchmarked against the alternative.

### 8.4 2-bit kernel

2-bit affine is already represented in Oxide's quantization code and Metal tree. 
Verify correctness against MLX, then benchmark:
- packed load efficiency
- bit extraction overhead
- arithmetic intensity
- memory bandwidth
- register pressure
- prefill and decode behavior

A lower bit width does not guarantee higher tok/s. Unpacking overhead and kernel efficiency can erase bandwidth savings.

### 8.5 8-bit kernel

Verify that the current Q8 path accepts MLX source layout and side tensor types. 
Do not assume Q8 source weights are equivalent to an arbitrary signed INT8 matrix.

The affine codes are unsigned; scale and additive bias reconstruct the signed/real-valued weights.

---

## 9. Memory planning and residency

Qwen4's total parameter count includes a very large PLE table in addition to the main language model. 
Active MoE parameters per token do not equal resident model parameters.

The loader and planner must report:
- source checkpoint bytes
- packed weight bytes
- scale bytes
- bias bytes
- non-quantized tensor bytes
- PLE bytes
- expert-bank bytes
- resident GPU bytes
- host-pinned bytes
- stream-only / mmap-backed bytes
- temporary repack buffers
- runtime recurrent state
- QSA cache/state
- KV cache
- MTP/draft footprint, if present

The current `oxide-io` estimate and residency planning should be extended rather than bypassed.

### 9.1 Avoid incorrect "bits per parameter" estimates

For affine quantization, the effective bits per logical weight are greater than the nominal code width because of scales and biases.

If scales and biases each use 16 bits, an illustrative effective width is:

``` text
effective_bits = bits + (2 * 16 / group_size)
```

This excludes alignment, tensor metadata, non-quantized weights and padding.

For example, with group size 64:
- 2-bit codes: 2.5 effective bits/weight
- 4-bit codes: 4.5 effective bits/weight
- 6-bit codes: 6.5 effective bits/weight
- 8-bit codes: 8.5 effective bits/weight

Use actual side tensor dtypes and exact tensor shapes in the estimator. Do not hardcode the illustrative BF16 assumption.

### 9.2 PLE placement

PLE row lookup is sparse relative to the table size. Investigate host mmap / page cache / bounded row cache and selective staging before considering full GPU residency.

Preserve memory headroom for:
- active experts
- recurrent GDN state
- QSA state/cache
- KV
- temporary prefill buffers
- command-buffer and pipeline resources
- the operating system and other applications.

The documented development/test context cap remains 512K unless the project configuration has changed. Do not use the model's 1M native context as the default test target.

---

## 10. Loader and parser behavior

### 10.1 Config parsing

The loader must support: 
- model type / architecture identity
- nested text config if present
- top-level and per-module quantization metadata
- group size and bits
- quantization mode
- model dimensions
- layer types
- expert counts and top-k
- PLE configuration
- QSA/indexer configuration
- GDN dimensions
- tokenizer configuration
- context length
- optional vision and MTP metadata

Preserve unknown config fields, consistent with current `oxide-io` behavior.

### 10.2 Safetensors parsing

Continue using mmap and header-only indexing.

For every tensor:
- preserve original dtype string
- validate shape arithmetic and offsets
- compute byte length using dtype and shape
- check the payload length against the file range
- reject duplicate tensor names across shards
- reject missing scale/bias companions for affine quantized modules
- reject inconsistent tensor triplets
- do not infer a logical shape by unchecked multiplication

### 10.3 Sharded checkpoints

Support `model.safetensors.index.json` and all referenced shards.

Do not assume:
- one file
- a fixed shard count
- a fixed tensor ordering
- all experts live in one shard
- all PLE tensors are contiguous in one file.=

The existing `ModelIndex` should remain the cross-shard source of truth.

### 10.4 Tokenizer and chat template

The Qwen4 tokenizer has model-specific details. The official model repository provides a reference tokenizer implementation and a compatibility Jinja template. The reference tokenizer can distinguish control tokens from ordinary text at the token-ID level; a compatibility template can produce textually equivalent formatting while token IDs differ if the tokenizer path is not equivalent.

For this task:
- preserve the existing Oxide tokenizer path where it is already conformant
- inspect the exact tokenizer assets bundled with each MLX checkpoint
- verify special-token IDs and end-of-turn behavior
- verify chat template output against the reference implementation
- do not change tokenizer behavior as a side effect of adding quantization support

Tokenizer parity is a model correctness requirement, not a quantization feature.

---

## 11. Testing strategy and acceptance gates

Implementation is not complete when the model loads. It is complete when the loader, CPU decoder, Metal kernels and full Qwen4 execution agree with a reference and meet performance goals.

### Gate A - Format parser and metadata

- [ ] Parse target model configs
- [ ] Parse global and per-module quantization metadata
- [ ] Detect affine vs unsupported MLX modes
- [ ] Identify packed weights and scale/bias companions
- [ ] Reconstruct logical shapes correctly
- [ ] Support sharded indexes
- [ ] Preserve unknown metadata
- [ ] Reject malformed, truncated, inconsistent and unsupported checkpoints with useful errors

### Gate B - CPU quantization conformance

For each width 2, 4, 6 and 8:
- [ ] Decode MLX-generated fixtures
- [ ] Match MLX dequantized values within a documented tolerance
- [ ] Verify exact packed-code extraction on known patterns
- [ ] Verify group and row indexing
- [ ] Verify constant groups
- [ ] Verify side tensor dtypes
- [ ] Verify final pack/group behavior
- [ ] Verify no overflow or out-of-bounds behavior
- [ ] Verify legacy Oxide Q6 remains explicitly distinguishable if retained.

### Gate C - Metal kernel conformance

For each supported format:
- [ ] GEMV matches CPU reference
- [ ] GEMM matches CPU reference
- [ ] Batched path matches CPU reference
- [ ] Expert slice offsets are correct
- [ ] PLE row decode is correct
- [ ] BF16/F16/F32 scale/bias handling is correct where supported
- [ ] Sanitizer / bounds tests show no invalid access
- [ ] Tests cover nontrivial row and group boundaries

### Gate D - Qwen4 model correctness

Run against the same immutable checkpoint revision and tokenizer:
- [ ] Model loads and reports a complete tensor census
- [ ] All required tensors are accounted for
- [ ] No silent fallback to a different quantization layout
- [ ] Selected intermediate activations match the reference within defined tolerances
- [ ] Logits match reference within quantization-appropriate tolerances
- [ ] Greedy output is stable on deterministic fixtures where expected
- [ ] Short prompts work
- [ ] Long prompts and chunked prefill work
- [ ] Decode works after prefill
- [ ] Expert routing and expert slicing are correct
- [ ] PLE path is correct
- [ ] QSA path is correct
- [ ] GDN recurrent state is correct across multiple tokens
- [ ] Snapshot/restore and speculative verification remain correct
- [ ] Existing Qwen4 4-bit behavior does not regress

### Gate E - Memory and performance

Measure each width independently
- [ ] model load time
- [ ] cold and warm load memory
- [ ] resident / pinned / streamed bytes
- [ ] PLE lookup hit rate and bytes read
- [ ] expert cache hit rate and staging bytes
- [ ] PP tok/s at multiple prompt lengths
- [ ] TG tok/s at multiple context lengths
- [ ] TTFT
- [ ] peak process memory
- [ ] Metal buffer footprint
- [ ] thermal-sustained performance

Use the same:
- Mac and OS build
- model revision
- tokenizer
- prompt and output lengths
- context
- batch size
- sampling settings
- warm-up policy
- measurement duration

Compare against MLX reference runtime and, where useful, llama.cpp GGUF. Record quantization differences explicitly. Do not claim a speed win by comparing different quantization recipes or different model revisions.

---

## 12. Recommended implementation phases

The planner should turn these into concrete tasks, dependencies, affected files, risk levels and validation commands. Do not begin by editing every layer at once.

### Phase 0 - Repository audit and baseline

1.  Read root `AGENTS.md` and `README.md`.
2.  Read nearest READMEs for `oxide-io`, `oxide-tensor`, `oxide-quant`, `oxide-ops`, `oxide-engine`, `oxide-kernels` and `metal`.
3.  Trace current Qwen4 4-bit loading from config parse to tensor map, CPU path, GPU path, expert staging and PLE.
4.  Trace all Q2/Q4/Q6/Q8 Metal kernels and their Rust wrappers.
5.  Identify every place that assumes `bits == 4`, `per_word == 8`, `packed_row = cols / 8 * 4`, BF16 scales, or a global quantization scheme.
6.  Capture a known-good 4-bit baseline: correctness, PP, TG, TTFT and memory.
7.  Pin exact MLX reference versions and checkpoint revisions.

**Deliverable:** an audit report with a dependency map, compatibility gaps and baseline numbers. No implementation changes until the plan is reviewed.

### Phase 1 - MLX format specification and fixtures

1.  Inspect MLX core quantization source for affine 2/4/6/8-bit packing.
2.  Inspect MLX-LM / MLX-VLM checkpoint save/load behavior.
3.  Inspect real checkpoint configs, indexes and Safetensors headers.
4.  Produce small MLX-generated fixtures for every width.
5.  Document exact packed bytes, side tensor dtypes, group sizes and logical shapes.
6.  Add fixtures to Oxide's test infrastructure.

**Deliverable:** a pinned, tested format specification. This phase resolves the 6-bit packing question before any kernel work.

### Phase 2 - Shared metadata and CPU decoder

1.  Extend shared quantization descriptors only where necessary.
2.  Represent source packing independently from execution packing.
3.  Support per-tensor quantization metadata and non-quantized tensors.
4.  Implement exact MLX affine 2/4/6/8 decoding.
5.  Preserve legacy Oxide Q6 only with explicit format identity/version.
6.  Add CPU conformance tests against MLX fixtures.
7.  Update tensor census, fingerprints, estimates and slab metadata as required.

**Deliverable:** CPU decoding and model inspection are correct for all target widths.

### Phase 3 - Metal execution paths

1.  Audit and reuse existing Q2/Q4/Q6/Q8 kernels where their layouts match.
2.  Add MLX-specific paths or a one-time repack path where layouts differ.
3.  Update GEMV and GEMM wrappers to consume explicit format descriptors.
4.  Update row strides, expert offsets and group indexing.
5.  Validate side tensor precision.
6.  Add CPU-vs-Metal tests for each width and execution shape.
7.  Keep fixed-plan and pre-encoded dispatch invariants intact.

**Deliverable:** quantized projections execute correctly on Metal without full-model BF16 expansion.

### Phase 4 - Qwen4 integration

1.  Remove the hardcoded 4-bit-only refusal only after the underlying format paths are validated.
2.  Make Qwen4 weight construction consume per-tensor descriptors.
3.  Validate expert stack slicing and streamed expert staging.
4.  Validate PLE storage and row decoding independently.
5.  Validate dense projections, QSA, GDN, hyper-connections and output projection.
6.  Validate prefill, decode, batch, verification and snapshot/restore.
7.  Confirm old 4-bit model behavior remains correct.

**Deliverable:** full-model Qwen4 inference with each supported checkpoint profile.

### Phase 5 - Performance and memory optimization

1.  Benchmark direct MLX-packed execution versus Oxide-native repacking.
2.  Tune Q2/Q4/Q6/Q8 GEMV independently.
3.  Tune prefill GEMM by row-count regime.
4.  Tune expert residency, streaming, prefetch and cache behavior.
5.  Tune PLE row access and host-memory policy.
6.  Tune command submission, synchronization and persistent buffer use.
7.  Run sustained thermal tests on target Apple Silicon devices.

**Deliverable:** measured performance report and selected per-format execution strategy.

---

## 13. Planner instructions: non-negotiable constraints

The planning agent must:

1.  **Inspect before proposing.** The current repository already contains Qwen4, MLX-style Safetensors loading, affine quantization and Q2/Q4/Q6/Q8 kernels.
2.  **Do not rewrite the architecture.** Extend the existing crates and runtime boundaries.
3.  **Do not treat nominal bits as format identity.** Mode, packing, group size, side dtypes and per-module overrides matter.
4.  **Do not assume current Oxide Q6 is MLX Q6.** This is a known incompatibility.
5.  **Do not assume all tensors share the top-level quantization.**
6.  **Do not assume the 2-bit public artifact is uniform 2-bit.** Verify its real tensor inventory.
7.  **Do not expand the entire model to BF16 for production inference.**
8.  **Do not add MLX/Python as an Oxide runtime dependency.** Python MLX is a reference/conformance tool only.
9.  **Do not change tokenizer behavior incidentally.**
10. **Do not claim full model support based only on a synthetic matrix test.**
11. **Do not claim performance improvements without same-checkpoint, same-configuration benchmarks.**
12. **Keep source encoding and execution encoding separate.**
13. **Version persistent cache/slab format identities when representation semantics change.**
14. **Keep CPU references deterministic and use them as the Metal correctness oracle.**
15. **Update nearest READMEs and root documentation when implementation changes.**

### Required planner output

Before implementation begins, produce:
- current-code audit
- exact MLX affine packing specification for 2/4/6/8
- supported checkpoint profile matrix
- tensor-name and shape mapping for Qwen4
- list of current assumptions that must change
- proposed data structures and crate ownership
- file-by-file implementation plan
- Metal kernel reuse/addition matrix
- CPU and GPU test plan
- memory and performance benchmark plan
- explicit risks and unresolved questions
- phased acceptance criteria

The planner should not start coding until the exact MLX 6-bit storage representation and the target 2-bit checkpoint profile have been resolved.

---

## 14. Reference sources

Use primary sources first and pin versions/commits when preparing implementation details.

### Qwen4 model and architecture

- Official model card: https://huggingface.co/Qwen/Qwen4-35B-A3B
- Official architecture / release overview: https://huggingface.co/blog/qwen4
- Official repository files and configuration: https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main

### MLX affine quantization

- MLX `quantize` API: https://ml-explore.github.io/mlx/build/html/python/\_autosummary/mlx.core.quantize.html
- MLX `QuantizedLinear`: https://ml-explore.github.io/mlx/build/html/python/nn/\_autosummary/mlx.nn.QuantizedLinear.html
- MLX quantized layers source: https://github.com/ml-explore/mlx/blob/main/python/mlx/nn/layers/quantized.py
- MLX-LM conversion and quantization: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/utils.py
- MLX-LM conversion CLI: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/convert.py

### Example MLX checkpoints

- 4-bit: https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit
- 6-bit: https://huggingface.co/mlx-community/Qwen4-35B-A3B-6bit
- 8-bit: https://huggingface.co/mlx-community/Qwen4-35B-A3B-8bit
- 4-bit text-only variant: https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text
- Example mixed-precision low-bit checkpoint: https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp

### Oxide source of truth

- Repository: https://github.com/raduionita/project-oxide
- `crates/oxide-io/README.md`
- `crates/oxide-quant/README.md`
- `crates/oxide-engine/README.md`
- `crates/oxide-engine/src/qwen4_gpu/README.md`
- `crates/oxide-tensor/README.md`
- `metal/README.md`

---

## 15. Final definition of done

The task is done only when all of the following are true:
- Oxide can inspect supported MLX Qwen4 checkpoint profiles without loading full tensor bodies.
- It correctly identifies per-tensor affine quantization and side tensors.
- It decodes MLX 2-, 4-, 6- and 8-bit affine tensors according to the actual MLX packing specification.
- The legacy Oxide Q6 layout cannot be confused with MLX Q6.
- CPU decoding matches MLX-generated reference fixtures.
- Metal GEMV/GEMM paths match CPU references for all supported widths.
- Qwen4 expert and PLE paths consume the right packed representation and offsets.
- Full-model inference works for each validated checkpoint profile.
- Existing 4-bit behavior remains correct.
- Memory estimates account for actual tensor inventory, side tensors, PLE, expert residency and runtime state.
- PP, TG, TTFT and memory are benchmarked and recorded for every supported profile.
- Documentation, tests, fingerprints and persistent cache/slab versioning are updated.

**Primary engineering principle:** Oxide must implement the checkpoint's real storage semantics, not an approximation inferred from the model's advertised bit width. Correct format decoding comes first; kernel optimization follows.
