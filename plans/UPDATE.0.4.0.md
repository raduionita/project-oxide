# Update 0.4.0 - Serving, scheduling, reasoning, loop executor

**Status:** done. Three API dialects, concurrent slots, and the loop mechanism.

## Specs

**Goal.** Turn the engine into a server and prove isolation: OpenAI, Anthropic and Ollama dialects over SSE, slots with a turn quantum and a prefix cache, draft checkpoints, a reasoning budget that cannot leak into content, and a layer-schedule executor for looped models.

**Scope.** `oxide-serve::{wire,http}` with one superset `ChatRequest`; slots and continuous batching v1; `POST /v1/draft`; reasoning split and post-thinking KV policy; encrypted reasoning round-trip; `LoopSpec` with mixers and halting.

## Decisions

None recorded separately.

## Tasks

All shipped: three dialects and SSE, tool calls, `/status` and `/metrics`, slots and prefix cache, draft and restore, reasoning split and budget, post-thinking policy, encrypted reasoning, loop executor, dynamic halting.

## Validation

M3 Max 40c / 64 GB, macOS 27.0.1, debug build:

- Five serve gate tests in 16.85 s. Four concurrent 4,096-token requests stay isolated and match their solo runs token for token.
- Reasoning budget enforced; content carries no reasoning text or marker.
- A draft checkpoint at `prompt+1` restores an identical continuation.
- A two-pass loop matches manual unroll bitwise.
- `cargo test --workspace` 231 passing; clippy clean; digest `602586fbaa46f049`, 13 shaders.

Gates: all passed. No tok/s claim; the fixture is a 2-layer correctness model.
