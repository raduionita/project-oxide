# Update 0.8.0 - Format freeze, quant ladder, conformance run

**Status:** done. Last generic update; froze the container against a real published checkpoint.

## Specs

**Goal.** Freeze the packed container and the quality-per-bit ladder before 1.0.0, and run one real checkpoint end to end so the format is proven against an artifact this repository did not produce. Also choose the cold-tier bit width by measurement, not by size.

**Scope.** v1 slab with reserved Apple10 section; pack, verify and load round-trip; four distinct path keys; bytes-per-weight per tier; streaming measurement at 2-bit and 4-bit cold; `Qwen/Qwen3-0.6B-MLX-4bit` conformance run.

**Conformance fixture.** Revision `173234aa840d113125e9f2271100ddbaf16c9620`, about 313 MiB, 28 layers, 16Q/8KV, head_dim 128, hidden 1024, group size 128, tied embeddings, QK-Norm, vocab 151,936, RoPE theta 1e6.

## Decisions

**Slab as the single runtime format.** Correct at the time and superseded for the current objective: the gate artifact is read directly and a repacked copy is prohibited (root `ARCHITECTURE.md` section 2). The pack path still exists for other work but is not an eligible gate artifact.

## Tasks

All shipped: config-driven builder, pack into v1 slab, QK-Norm kernel, golden logits against `mlx-lm`, SSE serving from the real checkpoint, fixture stays fixture-class, streaming arms, CI.

## Validation

- Slab 316,879,820 bytes, 704 records, 316,747,776 payload bytes, group 128 from config, one tied embedding record.
- 704 of 704 records round-trip byte-identically; flipped byte, truncation, unknown section and unknown version all refuse.
- Quality against `mlx-lm`, 192 rows x 3 prompts: top-1 190/192 = 0.9896, mean KL 9.84e-4, p99 7.803e-3.
- Streaming: 2-bit 355,200 B/token, hit 0.5483, p99 13.9 us; 4-bit 867,520 B/token, hit 0.3381, p99 11.5 us. Cold stays 4-bit because the ladder vetoes 2-bit.
- 4-bit g128 packs 0.5327 B/weight against 0.5 raw plus scales.
- Digest `3b11480adbcf54a3`; `cargo xtask ci` green. No tok/s claim from a 313 MiB fixture.

Gates: all passed.
