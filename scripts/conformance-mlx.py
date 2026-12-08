#!/usr/bin/env python3
"""Dump mlx-lm logits for the Oxide conformance prompts.

Run it with the interpreter that has mlx-lm installed, for example:
    /Users/Radu/.local/pipx/venvs/mlx-lm/bin/python scripts/conformance-mlx.py \
        <checkpoint> tests/bench/conformance-prompts.json <out.bin>
"""

import json
import sys

import mlx.core as mx
import numpy as np
from mlx_lm import load


def main() -> None:
    checkpoint, prompts_path, out_path = sys.argv[1:4]
    with open(prompts_path) as handle:
        prompts = json.load(handle)
    model, _ = load(checkpoint)
    rows = []
    for prompt in prompts:
        logits = model(mx.array([prompt]))
        rows.append(logits[0].astype(mx.float32))
    flat = mx.concatenate([row.reshape(-1) for row in rows])
    np.array(flat.astype(mx.float32)).tofile(out_path)
    vocab = int(flat.shape[0] // sum(len(p) for p in prompts))
    print(f"rows {len(rows)} positions, vocab {vocab}, {flat.shape[0]} values")


if __name__ == "__main__":
    main()
