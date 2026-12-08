# Oxide - Apply Silicon High Performance Inference Engine

### Original prompt
```markdown
Act as a Principal Systems & ML Inference Engineer specializing in Apple Silicon (arm64, Metal, AMX) and high-performance Rust.

Your task is to generate a comprehensive, phased architectural and implementation PLAN for building a custom, high-performance LLM inference engine written in Rust, specifically engineered and optimized from the ground up for Apple Silicon M-series hardware (M3, M4, M5 and newer, minimum 32GB Unified Memory).

Do NOT write application code yet. Instead, produce a deeply technical, milestone-driven blueprint that we will execute phase by phase.

### 0. Reference Repositories to Temporarily Clone & Analyze First
Before finalizing the plan, temporarily clone these six repositories into a scratch/reference directory (e.g., `/tmp/ref-repos`—and note that we can clean them up afterward or keep them outside the main Rust workspace) to inspect their architecture, algorithms, shader/kernel tricks, serving/CLI design, and model handling:

1. **`youssofal/mtplx`** (`https://github.com/youssofal/mtplx`) — Native MTP (Multi-Token Prediction) speculative decoding on Apple Silicon; study draft head layout, verification/acceptance flow, and Metal/MLX integration.
2. **`Niko1221/Strata`** (`https://github.com/Niko1221/Strata`) — Memory tiering / running larger models across constrained memory + disk/system RAM and handling modern model families (including `Qwen3.8-Flash-Next` style architectures).
3. **`incoai/splash`** (`https://github.com/incoai/splash`) — Local Apple Silicon inference UX, drafter workflows, and OpenAI/Anthropic-compatible serving patterns tailored for coding agents and local apps.
4. **`ddalcu/mlx-serve`** (`https://github.com/ddalcu/mlx-serve`) — Native Apple Silicon inference serving architecture, low-level systems bindings, and streaming/API design.
5. **`jundot/omlx`** (`https://github.com/jundot/omlx`) — Continuous batching and tiered KV-caching (hot in-memory vs. cold SSD) on Apple Silicon.
6. **`nace-ai/kapitsa`** (`https://github.com/nace-ai/kapitsa`) — Apple Silicon inference engine design for Qwen-family models, low-latency serving, and agent-oriented workflows.

In your plan, explicitly cite what you observed from inspecting these repos (e.g., patterns to adopt, pitfalls to avoid, and how to translate ideas from Python/C++/Zig/Swift into idiomatic, zero-copy Rust + Metal). If any repo has sparse docs or layout quirks when cloned, note what was actually verified in the source tree vs. what needs direct inspection during Phase 0.

### 1. Target Hardware & Platform Constraints
- **OS & Architecture:** macOS on Apple Silicon (`aarch64-apple-darwin`), targeting **M3, M4, and M5** architectures specifically (ignore legacy M1/M2 workarounds; take full advantage of M3+ Dynamic Caching, enhanced GPU/ANE/AMX throughput, and high memory bandwidth).
- **Memory Baseline:** Minimum **32GB Unified Memory** (zero-copy CPU/GPU shared buffers via `MTLBuffer` with `MTLResourceStorageModeShared`).
- **Core Stack:** Pure Rust orchestration, memory management, tokenizer, scheduler, and interfaces, interfacing directly with **Metal** (via `metal-rs` or `objc2-metal` + custom `.metal` compute shaders) and Apple Accelerate / AMX where beneficial. Avoid heavy Python runtime dependencies.

### 2. Target Models & Format (Initial Scope)
- **Model Format:** Native **MLX format** loader (`safetensors` weights + `config.json` + quantization metadata + `tokenizer.json`), memory-mapped (`mmap`) directly into unified memory buffers with zero-copy alignment.
- **Priority Model Architectures:**
  1. **Qwen3.8-27B** (Dense transformer baseline)
  2. **Qwen3.8-Flash-Next** (Fast/hybrid efficient architecture variant)
  3. **Qwen4-35B-A3B** (Sparse Mixture-of-Experts: 35B total parameters, 3B active per token)
  - *Note:* Inspect real MLX `config.json` and tensor naming conventions for these models early so GQA/MQA, RoPE scaling, SwiGLU/gated MLPs, RMSNorm, QK-Norm, shared/routed experts, and any hybrid/recurrent blocks are modeled accurately.

### 3. Required Core Features & Inference Techniques
Design the architecture to natively support:
1. **Speculative Decoding Suite:**
   - Standard **Draft-model** speculative decoding
   - **MTP** (Multi-Token Prediction heads—incorporating insights from `mtplx`)
   - **DFlash** & **DSpark** (draft/speculative acceleration variants—define clean abstractions in the verification tree/DAG engine so multiple speculative proposers plug into a unified tree-attention verifier)
   - **NGram** (prompt/context n-gram lookup & suffix-tree drafting with zero model overhead)
2. **Quantization & KV-Cache Compression:**
   - **TurboQuant** (high-speed, low-bit quantization and/or KV-cache vector quantization/rotation) alongside standard MLX affine quantization (4-bit / 8-bit) with fused Metal dequantization-matmul kernels (`simdgroup_matrix`).
3. **Reasoning & Looping Architectures:**
   - Native **Reasoning / Thinking mode** support (`<think>...</think>` token budget control, hidden/streamed reasoning separation, KV-cache retention/pruning post-thinking).
   - **Loop Transformer** execution support (recurrent depth / iterative layer-block execution with dynamic halting or fixed loop counts and proper KV-cache indexing across loop iterations).
4. **Adaptive MoE Memory Tiering (Unified Memory <-> NVMe SSD):**
   - For large MoE models (like Qwen4-35B-A3B and larger future models), keep hot/frequently routed experts pinned in Unified Memory (`MTLBuffer`) while offloading cold experts to NVMe SSD.
   - Implement an **adaptive expert cache & predictive prefetcher** (tracking routing frequency, exponential moving averages, and layer-ahead routing hints, drawing inspiration from tiered memory/SSD caching ideas in `omlx` and `Strata`) using async `pread` / `mmap` / Dispatch I/O into pre-allocated staging buffers to hide SSD latency on 32GB+ machines.
5. **User & Developer Interfaces (Rust Workspace):**
   - **Core Engine Crate (`engine`):** Clean library API with async token streaming, metrics (TTFT, tokens/sec, acceptance rate, memory/SSD swap telemetry), and OpenAI/Anthropic-compatible HTTP server option (drawing UX/API ergonomics lessons from `splash`, `mlx-serve`, `omlx`, and `kapitsa`).
   - **CLI:** Fast headless runner, benchmarking suite, and model inspector.
   - **TUI:** Rich terminal UI (`ratatui`) showing live generation, reasoning collapsible panes, tokens/sec, speculative acceptance rates, and MoE hot/cold expert hit rates.
   - **GUI:** Native desktop app built with **Rust + Tauri** (lightweight frontend, real-time telemetry, model manager, chat + reasoning view).

### 4. Required Structure for the Plan
Organize your output into the following sections:

1. **Reference Repo Findings & Adaptation Matrix:**
   - Summarize what you found in `mtplx`, `Strata`, `splash`, `mlx-serve`, `omlx`, and `kapitsa`, and map each concrete technique/pattern to our Rust + Metal M3/M4/M5 design.
2. **System Architecture & Cargo Workspace Layout:**
   - Crate boundaries, dependency choices (`objc2-metal` vs `metal`, `safetensors`, `tokenizers`, `tokio`, `ratatui`, `tauri`), and data flow from SSD -> Unified Memory -> Metal GPU.
3. **Custom Metal Kernel & M3/M4/M5 Optimization Strategy:**
   - Kernel fusion plan (RMSNorm + Linear, RoPE + KV write, fused quantized GEMV/GEMM using `simdgroup_matrix`), threadgroup sizing for M3/M4/M5 GPU cores, and unified memory alignment rules.
4. **Phased Implementation Milestones (Phase 0 through Phase 7+):**
   - Break the project into logical, testable milestones where **each phase ends with a concrete, runnable benchmark or deliverable**:
     - *Phase 0:* Clone/inspect reference repos, set up Cargo workspace, Metal compute harness, MLX `safetensors` zero-copy loader, and kernel micro-benchmarks.
     - *Phase 1:* Minimal dense forward pass (targeting **Qwen3.8-27B**), KV cache, sampling, and **CLI**.
     - *Phase 2:* Metal kernel optimization (fused ops, M3/M4/M5 tuning) + **TurboQuant** integration.
     - *Phase 3:* **Qwen3.8-Flash-Next** & **Loop Transformer** execution engine + **Reasoning** token pipeline.
     - *Phase 4:* **Qwen4-35B-A3B** MoE kernels + **Adaptive RAM/SSD Expert Offloading & Prefetcher**.
     - *Phase 5:* Speculative Decoding Engine (**NGram**, **Draft**, **MTP**, **DFlash**, **DSpark**).
     - *Phase 6:* **TUI** (`ratatui`) with live engine telemetry (speculative acceptance, MoE cache hit/miss, memory bandwidth).
     - *Phase 7:* **GUI** (**Tauri**) desktop application + packaging for macOS arm64.
5. **Key Technical Risks & Validation Strategy:**
   - Identify bottlenecks (e.g., SSD bandwidth saturation during MoE cold misses on 32GB RAM, Metal shader compilation latency, speculative verification overhead) and how to benchmark/mitigate each.

Keep the plan concrete, opinionated, and directly actionable so we can immediately start Phase 0 once reviewed.
```
