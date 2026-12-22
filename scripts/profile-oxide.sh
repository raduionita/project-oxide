#!/bin/sh
# Captures per-phase prefill timings, /status counters and one profile_steps run.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
OUT=${OUT:-"$ROOT/tests/bench/profile-baseline.json"}
PORT=${PORT:-1235}
MODEL=${MODEL:-mlx-community/Qwen4-35B-A3B-4bit}
DRAFT=${DRAFT:-incoai/Qwen4-35B-A3B-DFlash2}
MODEL_DIR=${MODEL_DIR:-$(ls -d "$HOME"/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/* | tail -1)}
BIN="$ROOT/target/release/oxide"
if [ ! -x "$BIN" ]; then
  (cd "$ROOT" && cargo build --release -p oxide --no-default-features)
fi
LOG=$(mktemp "${TMPDIR:-/tmp}/oxide-profile.XXXXXX")
OXIDE_PREFILL_TIMING=1 "$BIN" serve --model "$MODEL" --draft "$DRAFT" --host 127.0.0.1 --port "$PORT" >"$LOG" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
i=0
while [ "$i" -lt 400 ]; do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  sleep 0.25
  i=$((i + 1))
done
before=$(curl -sf "http://127.0.0.1:$PORT/status" || printf '{}')
python3 - "$PORT" "$ROOT/prompts/review-find-issues-go.md" <<'PY'
import json, sys, urllib.request
port, path = sys.argv[1], sys.argv[2]
payload = {
    "model": "oxide",
    "messages": [{"role": "user", "content": open(path).read()}],
    "max_tokens": 32,
    "temperature": 0.0,
    "stream": False,
    "reasoning_effort": "xhigh",
}
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
json.load(urllib.request.urlopen(req, timeout=300))
PY
after=$(curl -sf "http://127.0.0.1:$PORT/status" || printf '{}')
kill "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true
trap - EXIT
steps=$(cd "$ROOT" && cargo run --release -p oxide-engine --example profile_steps -- "$MODEL_DIR" 2>/dev/null || true)
python3 - "$OUT" "$before" "$after" "$LOG" "$steps" <<'PY'
import datetime, json, re, sys
out, before, after, log_path, steps = sys.argv[1:6]
log = open(log_path, errors="replace").read()
lines = [line for line in log.splitlines() if any(
    key in line for key in ("chunk ", "batch plan", "ple missing", "tree cycles", "request openai", "admitted"))]
kernels = []
for line in steps.splitlines():
    match = re.match(r"(.+?)\s+([0-9.]+)ms x(\d+)", line)
    if match:
        kernels.append({"name": match.group(1).strip(), "ms": float(match.group(2)), "count": int(match.group(3))})
total = sum(item["ms"] for item in kernels)
data = {
    "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    "model": "Qwen4-35B-A3B-4bit",
    "max_tokens": 32,
    "status_before": json.loads(before),
    "status_after": json.loads(after),
    "phase_lines": lines,
    "profile_steps": kernels,
    "profile_total_ms": round(total, 2),
}
open(out, "w").write(json.dumps(data, indent=2) + "\n")
print(f"wrote {out}")
PY
