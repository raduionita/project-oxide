# 0.8.2 - Stats

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Exit gates

- [x] PP TPS is prompt tokens divided by pure prefill time; TG TPS is visible output tokens divided by decode time after the first token; EOS is excluded and a zero span reports `0.0` (`tg_tps_counts_visible_tokens_only`, `eos_ends_the_turn_without_counting_as_output`)
- [x] Non-stream OpenAI, Anthropic and Ollama responses carry `oxide` with `pp_tps`, `tg_tps`, `prefill_ms`, `decode_ms`, `ttft_ms`, `total_ms`, `finish_reason` and `log_file`; the OpenAI SSE terminal chunk carries the same object plus `usage`; no content field contains stats (`stats_ride_next_to_usage_and_never_inside_content`)
- [x] Session logs stay separate: `x-oxide-session: chat-test` produced `session-chat-test.jsonl`; an absent header produced a `chat-<pid>-<counter>` file; three dialects wrote three separate files
- [x] Logs store no prompt or output text, only a SHA-256 of the exact prompt token ids, token counts, timings, rates, model, path, transport and finish reason
- [x] `cargo xtask ci` is green with the new tests and no floor or digest regression
