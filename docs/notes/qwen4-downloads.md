# Qwen4-35B-A3B downloads for Update 1.0.0

Everything below is a manual download. The repository never fetches weights in CI and never
writes into the Hugging Face cache.

qvonyx publishes Oxide and the `-oxide` model artifacts. The local store mirrors the publisher
layout as `~/.oxide/models/qvonyx/<model>-oxide/`, so a packed Qwen4 lives at
`~/.oxide/models/qvonyx/Qwen4-35B-A3B-oxide/`.

## What to get first

The multimodal 4-bit export is the 1.0.0 target. Vision is not implemented yet, so Oxide packs
the text backbone and drops the vision tower. The text tensors in this repository are exactly
the ones in the text-only export, which means one download covers both the current runtime and
a later vision update.

| What | Repository | Revision | Size |
| --- | --- | --- | --- |
| Multimodal 4-bit, primary | `mlx-community/Qwen4-35B-A3B-4bit` | `8f55c0174eea7d6ee46ccaefdc1b59b219800209` | 32.18 GB |
| Multimodal 6-bit, for 1.0.1 | `mlx-community/Qwen4-35B-A3B-6bit` | `019909c5435af1b764de1d342cfd710d1e90fbcb` | 46.05 GB |
| Full precision source | `Qwen/Qwen4-35B-A3B` | `c93e56b88723044caa5fb44d752795e41f7a0cc8` | 113.68 GB |
| MTP variant, for 1.0.2 | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | `b2ba2a33a33b9885ec2795ad418bcf54735499d1` | 35.22 GB |

The multimodal index has 2,604 tensors: 2,271 text tensors and 333 vision tensors. The text-only
4-bit export (`mlx-community/Qwen4-35B-A3B-4bit-text`) has exactly the same 2,271 text tensors,
with no name differences. We use the multimodal export so one download also covers a later
vision update. Both declare group 64, 4-bit affine, hidden 2048, 40 layers, vocab 248320 and 256
experts with top-8.

There is no public `8bit-text` export. The public 8-bit repository is the multimodal
`mlx-community/Qwen4-35B-A3B-8bit` at 59.90 GB, which is over the 64 GB machine once KV and
scratch are added.

## Download commands

```bash
mkdir -p ~/.omlx/models/mlx-community

# Primary: 7 shards, config, tokenizer, chat template
hf download mlx-community/Qwen4-35B-A3B-4bit \
  --revision 8f55c0174eea7d6ee46ccaefdc1b59b219800209 \
  --local-dir ~/.omlx/models/mlx-community/Qwen4-35B-A3B-4bit

# Optional: 6-bit multimodal arm for the 1.0.1 quality comparison
hf download mlx-community/Qwen4-35B-A3B-6bit \
  --revision 019909c5435af1b764de1d342cfd710d1e90fbcb \
  --local-dir ~/.omlx/models/mlx-community/Qwen4-35B-A3B-6bit
```

If `hf` is not installed, `pip install -U huggingface_hub` provides it. `hf download` also
accepts `--include "*.safetensors" --include "*.json" --include "*.jinja"` if the README and
license files are not wanted. The native cache layout also works:
`~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/<rev>/` holds
the same files as symlinks and needs no `--local-dir`. Point `model plan`, `model pack` and
`model inspect` at the snapshot path when you use it.

Disk plan on this machine, which has 372 GB free:

```text
32.2 GB   multimodal source checkpoint
~31 GB    packed slab after `oxide model pack` (vision tensors excluded)
~63 GB    total for one arm
```

Keep the 6-bit arm out of the first download unless 1.0.1 is being prepared; it doubles the
source footprint for no 1.0.0 gate.

## What the files are

`mlx-community/Qwen4-35B-A3B-4bit` at that revision:

```text
4.84 GB  model-00001-of-00007.safetensors
5.04 GB  model-00002-of-00007.safetensors
5.31 GB  model-00003-of-00007.safetensors
5.27 GB  model-00004-of-00007.safetensors
5.27 GB  model-00005-of-00007.safetensors
5.36 GB  model-00006-of-00007.safetensors
1.07 GB  model-00007-of-00007.safetensors   (includes the vision tower)
0.22 MB  model.safetensors.index.json
4.3 KB   config.json
11.9 KB  chat_template.jinja
13.3 MB  tokenizer.json
8.6 KB   tokenizer_config.json
```

The config declares `vision_config`, so Oxide marks the checkpoint multimodal. That only affects
planning and packing: the vision and audio tensors are counted in a separate class and never
enter the resident budget or the slab. The text path is unchanged. `chat_template.jinja` is read
at serve startup and selects the ChatML template.

The text-only export is identical except that it has no `vision_config` and its last shard is
0.29 GB instead of 1.07 GB. It is not used here; the multimodal export is the single source.

## Known constraints before 1.0.0

- The config is 40 layers: 10 `full_attention` and 30 `linear_attention`, every fourth layer
  full attention. It declares 256 experts with top-8, shared expert width 512, `hc_count` 4,
  `hc_lowrank` 256, PLE at 10.7 GiB, `partial_rotary_factor` 0.25 with MRoPE `[11,11,10]`, an
  indexer at budget 2048 / ratio 4 / 4 heads / 1 KV head / dim 128, and one MTP layer.
- The config reports stop ids `248044` and `248046`. 0.8.3 unions the nested
  `text_config.eos_token_id` with the top-level array, so both are stop tokens.
- The local golden arm is `mlx-lm` 0.31.3 with MLX 0.32.0. It cannot import `qwen4_moe`. The
  repository README points at mlx-lm PR #2141 with MLX 0.32.5. Upgrade the golden environment
  before running `scripts/conformance-mlx.py`; the 192 row x 3 prompt gate needs it.
- `oQ4e-mtp` ships custom Python (`encoding_qwen4.py`, `qwen4_detector.py`) and an MTP head.
  It is the 1.0.2 input, not a 1.0.0 runtime input, and its file layout is not the same as the
  plain MLX export. Do not pack it for 1.0.0.
- No Hugging Face-hosted CI exists in this repository. `cargo xtask ci` is local, and the
  weights stay outside the tree.

## After the download

> **[S] Historical procedure.** The packing steps below describe the 1.0.0 slab path. The current
> objective reads the upstream MLX directory directly and forbids creating a slab or any other
> packed copy of it (root `ARCHITECTURE.md` section 2, `docs/implementation/1.0.6/DECISIONS.md`
> D-030). Point the engine at the downloaded directory or the HF snapshot path itself. Keep the
> `model pack` notes only for work that explicitly targets the legacy container.

```bash
# Size it before packing
oxide model plan ~/.omlx/models/mlx-community/Qwen4-35B-A3B-4bit \
  --max-memory 24G --max-metal 20G

# Pack once into the qvonyx namespace; config, tokenizer and template ride along
oxide model pack ~/.omlx/models/mlx-community/Qwen4-35B-A3B-4bit \
  --out ~/.oxide/models/qvonyx/Qwen4-35B-A3B-oxide

# Inspect the packed, self-contained directory
oxide model inspect ~/.oxide/models/qvonyx/Qwen4-35B-A3B-oxide
```

Without `--out`, `model pack` defaults to
`~/.oxide/models/qvonyx/Qwen4-35B-A3B-4bit-oxide/`. Pass `--out` when the published artifact
name should drop the source quant suffix.

The plan currently refuses with `no code path matches this model` because the
`moe256x8-gdn` path is 1.0.0 work. That refusal is expected and is the sound starting point:
the container, the config parser and the estimate are ready, and the kernels are not.
