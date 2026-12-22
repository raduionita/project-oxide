#!/bin/sh
# Runs the kernel microbench matrix examples and writes JSON under tests/bench/.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
MODEL_DIR=${MODEL_DIR:-$(ls -d "$HOME"/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/* | tail -1)}
OUT=${OUT:-"$ROOT/tests/bench/kernel-matrix.json"}
LIGHT=${LIGHT:-0}
(cd "$ROOT" && cargo build --release -p oxide-engine --examples)
python3 - "$ROOT" "$MODEL_DIR" "$OUT" "$LIGHT" <<'PY'
import json, os, subprocess, sys, datetime
root, model, out, light = sys.argv[1:5]
examples = [
    ("moe", ["bench_moe"]),
    ("tree_moe", ["bench_tree_moe"]),
]
if light != "1":
    examples += [
        ("dense8", ["bench_dense8", model]),
        ("small", ["bench_small", model]),
        ("gdn", ["bench_gdn", model]),
        ("tree_profile", ["qwen4_tree_profile", model, "502", "1", "10"]),
    ]
results = {}
for name, args in examples:
    proc = subprocess.run(
        ["target/release/examples/" + args[0], *args[1:]],
        cwd=root, text=True, capture_output=True,
    )
    results[name] = {
        "command": " ".join(args),
        "status": proc.returncode,
        "stdout": proc.stdout[-8000:],
        "stderr": proc.stderr[-2000:],
    }
data = {"timestamp": datetime.datetime.now().isoformat(timespec="seconds"), "results": results}
open(out, "w").write(json.dumps(data, indent=2) + "\n")
print(f"wrote {out}")
PY
