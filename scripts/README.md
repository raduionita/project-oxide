# Scripts

## Purpose

`scripts/` contains helper scripts for cross-implementation validation and benchmarking. `conformance-mlx.py` dumps reference logits from `mlx-lm` so Oxide conformance tools can compare logits against an independent implementation. `bench-compare.py` runs the cold and hot Oxide versus Splash benchmark and writes the report under `tests/bench/`. `profile-oxide.sh` captures prefill phase lines, `/status` counters and a `profile_steps` kernel breakdown into `tests/bench/profile-baseline.json`; `kernel-matrix.sh` runs the dense, MoE, GDN and tree profile examples into `tests/bench/kernel-matrix.json`.

## Responsibilities

- `conformance-mlx.py` loads a checkpoint through `mlx-lm`, runs each token-id prompt from a JSON file, and writes flattened float32 logits to a raw binary file.
- Print the number of logit rows and vocabulary width so callers can verify dump dimensions.
- Provide an external reference path for `oxide-cli model conform-check`.
- `bench-compare.py` starts each engine with the same prompt, max tokens, reasoning effort and sampling, measures PP, TG and TTFT for cold and hot conditions, samples process-tree RSS and live Metal allocations, and writes JSON plus markdown reports.

## Architecture

`conformance-mlx.py` is a standalone Python script with no package structure. It expects an environment with `mlx-lm`, `mlx.core`, and NumPy available. It parses three positional arguments: checkpoint path, prompts JSON path, and output binary path. Prompts are a JSON array of token id arrays. For each prompt it runs the model on `mx.array([prompt])`, converts logits to float32, flattens them, and writes rows of width `vocab` using NumPy `tofile`. The resulting layout matches the conformance dump format consumed by `oxide-cli model conform-check`: row-major little-endian float32 with `vocab` values per row.

`bench-compare.py` is a standalone Python script using only the standard library. It spawns release servers through shell commands with a `{port}` placeholder, waits for `/ready` or `/health`, sends non-streaming `/v1/chat/completions` requests, and reads Oxide's `oxide` timing object or Splash's `timings` object. Cold runs start a fresh server per measured request; hot runs keep one server, issue one unmeasured warmup request, then repeat the identical prompt. Both engines default to the same Qwen4 MLX checkpoint, DFlash2 draft, harness LoRA and 32K context; `--oxide-cmd`, `--splash-cmd`, `--engines` and run counts allow overrides. Every row records post-request and per-request peak memory. RSS is summed externally with `ps` over the launcher and all descendants; Metal bytes come from Oxide `/oxide/v1/usage` `memory.metal_bytes` and Splash `/status` `memory_actual.current_bytes`, sampled every 100 ms by default. `--gate` evaluates `tests/bench/floors.json` against the measured medians (absolute speed floors plus 2% Splash speed and 10% Splash memory parity rules) and exits nonzero on failure or missing samples.

## Directory Structure

```text
scripts/
  README.md
  conformance-mlx.py
  bench-compare.py
  profile-oxide.sh
  kernel-matrix.sh
```

## Important Files

- `conformance-mlx.py`: logs reference logits for conformance.
- `bench-compare.py`: cold and hot engine comparison harness.
- `profile-oxide.sh`: per-phase, status and kernel profile capture.
- `kernel-matrix.sh`: dense, MoE, GDN and tree verification microbench matrix.

## Core Concepts

### External reference logits

Oxide's conformance workflow compares a candidate dump against a reference dump. The CLI can produce a candidate dump through `oxide model conform`; the Python script produces a reference dump using `mlx-lm`. `oxide model conform-check` takes both dumps plus a vocabulary size, enforces minimum top-1 agreement and maximum mean KL, and writes a JSON report.

### Prompt and dump format

Prompts are a JSON array where each element is an array of token ids. Preserve that exact prompt order between candidate and reference runs so rows align. Dump rows are fixed width equal to the vocabulary; a mismatched vocabulary or prompt count makes comparison invalid.

## Execution Flow

1. Run the script with an `mlx-lm`-capable Python interpreter on a checkpoint that `mlx_lm.load` accepts.
2. The script loads the model and tokenizer/normalization configuration through `mlx_lm.load`.
3. For each prompt token list, it executes the model and appends flattened float32 logits.
4. NumPy writes the raw binary dump and the script prints row and vocabulary counts.
5. Run `oxide-cli model conform` with the same prompts and checkpoint tokenizer to create the candidate dump.
6. Run `oxide-cli model conform-check --candidate ... --reference ... --vocab ...` to produce the comparison report.

Example invocation shape from the script header:

```sh
python scripts/conformance-mlx.py <checkpoint> tests/bench/conformance-prompts.json <out.bin>
```

## Public Interfaces

- Script arguments: `<checkpoint> <prompts.json> <out.bin>`.
- Output file: raw flattened float32 logits, row-major, one row per prompt token.
- Console output: row count and vocabulary width.
- `bench-compare.py [--engines oxide,splash] [--cold-runs N] [--hot-runs N] [--memory-sample-ms 100] [--gate] [--out tests/bench/splash-parity]`: writes `<out>.json` and `<out>.md` and prints the markdown table with PP/TG/TTFT plus current and peak RSS/Metal GiB.

## Internal Dependencies

- Python runtime with `mlx-lm`, `mlx` (`mlx.core`), and `numpy`.
- No Rust crate dependencies; the script interacts with Oxide through file formats and CLI flags.

## Consumers

- Developers producing reference dumps for conformance checks.
- `oxide-cli model conform-check` consumes the output binary alongside a candidate dump.

## Invariants and Constraints

- Prompt order and token ids must match the candidate run.
- Output layout is raw float32 row-major with fixed vocabulary width; it is not a JSON dump.
- The script requires an external `mlx-lm` environment and is not run by `cargo test` or `xtask ci`.
- It does not implement Oxide inference or modify Oxide state.

## Extension Points

- Add new validation helper scripts with clear input/output formats and document them here.
- Keep dump layout aligned with `oxide-cli` conformance tools; update documentation and CLI checks together if the format changes.

## Testing

- The script has no automated tests or fixture run in this checkout.
- It depends on a local `mlx-lm` installation and checkpoint, so its runtime behavior is not established here.
- End-to-end validation is manual: generate candidate and reference dumps, then run `oxide-cli model conform-check` and inspect the report.

## Implementation Notes

- The script is a thin dump tool: it does not implement Oxide inference, quantization checks, or acceptance thresholds. It only loads the checkpoint through `mlx-lm`, evaluates the supplied prompts, and writes raw logits.
- The binary output is host-endian `float32` written through NumPy `tofile`; consumers are expected to read the same layout and vocabulary width recorded in the dump metadata or companion CLI report.
- Keep the prompt JSON and output paths explicit in commands so dumps can be reproduced across `mlx-lm` environments.

## Known Gaps and Unresolved Areas

- `tests/bench/conformance-prompts.json`, referenced in the script usage and README, is absent from this checkout.
- No reference dump produced by this script is stored in the repository.
- Exact `mlx-lm` version behavior is not pinned by source in this repository.

## Related Documentation

- [Root README](../README.md)
- [tests/README.md](../tests/README.md)
- [oxide-cli README](../crates/oxide-cli/README.md)
- [oxide-engine README](../crates/oxide-engine/README.md)
- [xtask/README.md](../xtask/README.md)
