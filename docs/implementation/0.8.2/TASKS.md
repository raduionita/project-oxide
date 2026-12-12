# 0.8.2 - Stats

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Steps

- [x] Shared `oxide_engine::stats` module: `GenerationStats`, `RunRecord`, `RunLog`, `PhaseTimings`, request/session id minting, SHA-256 of the prompt token ids, zero-safe PP TPS and TG TPS, and wire JSON (`rates_are_zero_safe`, `tg_tps_counts_visible_tokens_only`, `a_record_has_no_prompt_text`, `a_session_name_is_safe_for_a_file_name`)
- [x] Timing is captured where the work happens: `GraphSession::stream_with_timing`, `SpecDecoder::timings`, and `SlotEngine` spans for admission, prefill, first token and finish
- [x] `oxide run`, `oxide run --spec` and `oxide model generate` print a stats block after the generated text, never inside it, and append the turn to the run log (`a_cli_run_appends_one_log_line`, `no_log_skips_the_run_log`)
- [x] `oxide serve` reads `x-oxide-session`, mints a fallback session when the header is absent, and returns the chosen id in `oxide.session_id`; every dialect carries `oxide` and Ollama also gets native nanosecond durations
- [x] Run logs default to `~/.oxide/logs/session-<session>.jsonl`; `--log-dir` moves the directory and `--no-log` disables it; a write failure warns and never fails generation
- [x] Counters and `/metrics` gained prompt tokens, completion tokens, prefill seconds and decode seconds (`oxide_prompt_tokens_total`, `oxide_completion_tokens_total`, `oxide_prefill_seconds_total`, `oxide_decode_seconds_total`)
