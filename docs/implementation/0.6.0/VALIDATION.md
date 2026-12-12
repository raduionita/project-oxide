# 0.6.0 - Interfaces (4 weeks; notarized distribution deferred)

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Exit gates (product UX, not model throughput)

- [x] 60 fps at a 20k-token transcript; <1% CPU overhead - `oxide-tui --headless --tokens 20000 --frames 240 --width 160 --height 48` (release): `per_frame_ms 0.2235`, `fps 4473.9`, `overhead 0.00671` (0.67% of one core at 30 tok/s); test `a_twenty_thousand_token_transcript_renders_at_sixty_fps` and `the_interface_costs_less_than_one_percent_of_a_core_while_streaming`
- [x] Fresh install → first token < 3 min - measured **0.20 s** from a fresh DMG install (`hdiutil attach` → copy → fresh `HOME`) to the first token on `tests/fixtures/reference-tiny` (`--reference-demo --allow-reference-fallback --max-tokens 1`). The notarized-artifact requirement is deferred with packaging (see the `1.7.x+` backlog).
