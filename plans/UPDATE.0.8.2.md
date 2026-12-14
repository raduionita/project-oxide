# Update 0.8.2 - Per-turn stats and session logs

**Status:** done. Every turn reports what it cost, next to the answer, never inside it.

## Specs

**Goal.** Make cost visible: PP and TG timing on every command and API turn, and one JSONL line per completed turn in a per-session log.

**Scope.** Stat definitions; the `oxide` object on OpenAI, Anthropic and Ollama responses and on the OpenAI SSE terminal chunk; session files keyed by header or generated id; log contents without prompt or output text.

## Decisions

None recorded separately.

## Tasks

All shipped: rate definitions, response stats, SSE stats, session files, redacted logs, tests.

## Validation

- PP TPS is prompt tokens over pure prefill; TG TPS is visible tokens over decode after the first token; EOS excluded; a zero span reports 0.0.
- All three dialects and the SSE terminal chunk carry `pp_tps`, `tg_tps`, `prefill_ms`, `decode_ms`, `ttft_ms`, `total_ms`, `finish_reason`, `log_file`; no content field contains stats.
- `x-oxide-session: chat-test` writes `session-chat-test.jsonl`; three dialects write three files.
- Logs store a SHA-256 of the prompt token ids and never the text.
- `cargo xtask ci` green.

Gates: all passed.
