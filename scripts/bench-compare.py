#!/usr/bin/env python3
"""Cold and hot benchmark of Oxide against Splash on the same prompt.

Conditions, both recorded in the report:

- cold: each measured request runs on a freshly started server.
- hot: one server handles an unmeasured warmup request, then every measured
  request repeats the identical prompt.

Both engines receive the same chat prompt, max_tokens, reasoning effort and
sampling settings through /v1/chat/completions with stream=false. A background
monitor sums process-tree RSS and polls each engine's public Metal memory gauge.
Reports land in tests/bench/ as <out>.json and <out>.md.
"""

import argparse
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPT = "prompts/review-find-issues-go.md"
DEFAULT_LORA_REPO = "harness-hub/Qwen4-35B-A3B-opencode-adapted-xhigh-preview"


def lora_dir() -> str | None:
    """Newest local snapshot of the benchmark LoRA adapter, when cached."""
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    pattern = "models--" + DEFAULT_LORA_REPO.replace("/", "--")
    snapshots = sorted(hub.glob(f"{pattern}/snapshots/*"))
    return str(snapshots[-1]) if snapshots else None


def default_oxide_cmd(lora: str | None) -> str:
    cmd = (
        "./target/release/oxide serve "
        "--model mlx-community/Qwen4-35B-A3B-4bit "
        "--draft incoai/Qwen4-35B-A3B-DFlash2 "
        "--max-context 32k"
    )
    if lora:
        cmd += f" --lora '{lora}'"
    return cmd + " --host 127.0.0.1 --port {port}"


def default_splash_cmd(lora: str | None) -> str:
    cmd = (
        "splash serve --model mlx-community/Qwen4-35B-A3B-4bit "
        "--draft-model incoai/Qwen4-35B-A3B-DFlash2 "
        "--max-context 32k"
    )
    if lora:
        cmd += f" --lora '{lora}'"
    return cmd + " --served-model-name splash --host 127.0.0.1 --port {port}"


def wait_ready(port: int, proc: subprocess.Popen, timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server on port {port} exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/ready", timeout=2
            ) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.25)
    raise RuntimeError(f"server on port {port} did not become ready in {timeout}s")


def start_server(
    engine: str,
    cmd: str,
    port: int,
    name: str,
    log_dir: Path,
    timeout: float,
    memory_sample_ms: int,
):
    log_path = log_dir / f"{name}-{port}.log"
    log = open(log_path, "wb")
    proc = subprocess.Popen(
        cmd,
        shell=True,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        wait_ready(port, proc, timeout)
    except Exception:
        stop_server(proc)
        log.close()
        raise
    monitor = MemoryMonitor(engine, port, proc.pid, memory_sample_ms)
    monitor.idle = monitor.snapshot()
    return proc, log, log_path, monitor


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


def process_tree_rss_bytes(root_pid: int) -> int | None:
    """Sum resident pages for the launcher and every live descendant."""
    output = subprocess.check_output(
        ["ps", "-axo", "pid=,ppid=,rss="], text=True, stderr=subprocess.DEVNULL
    )
    processes = {}
    children = {}
    for line in output.splitlines():
        fields = line.split()
        if len(fields) != 3:
            continue
        pid, ppid, rss_kib = (int(value) for value in fields)
        processes[pid] = rss_kib * 1024
        children.setdefault(ppid, []).append(pid)
    if root_pid not in processes:
        return None
    descendants = {root_pid}
    pending = [root_pid]
    while pending:
        for child in children.get(pending.pop(), []):
            if child not in descendants:
                descendants.add(child)
                pending.append(child)
    return sum(processes[pid] for pid in descendants)


def read_metal_bytes(engine: str, port: int) -> int | None:
    """Read each engine's live Metal allocation through its public status API."""
    path = "/oxide/v1/usage" if engine == "oxide" else "/status"
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=2) as response:
        body = json.loads(response.read())
    if engine == "oxide":
        value = (body.get("memory") or {}).get("metal_bytes")
    else:
        value = (body.get("memory_actual") or {}).get("current_bytes")
    if isinstance(value, (int, float)) and value > 0:
        return int(value)
    return None


class MemoryMonitor:
    """Poll equivalent RSS and Metal metrics without running inside either server."""

    def __init__(self, engine: str, port: int, root_pid: int, interval_ms: int):
        self.engine = engine
        self.port = port
        self.root_pid = root_pid
        self.interval_seconds = interval_ms / 1000.0
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.tracking = False
        self.latest_rss = None
        self.latest_metal = None
        self.server_peak_rss = None
        self.server_peak_metal = None
        self.request_peak_rss = None
        self.request_peak_metal = None
        self.rss_samples = 0
        self.metal_samples = 0
        self.errors = []
        self.idle = {}
        self._sample()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    @staticmethod
    def _peak(previous, value):
        return value if previous is None else max(previous, value)

    def _sample(self) -> None:
        rss = None
        metal = None
        try:
            rss = process_tree_rss_bytes(self.root_pid)
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            with self.lock:
                self.errors.append(f"RSS: {error}")
        try:
            metal = read_metal_bytes(self.engine, self.port)
        except (OSError, urllib.error.URLError, TimeoutError, ValueError) as error:
            with self.lock:
                self.errors.append(f"Metal: {error}")
        with self.lock:
            if rss is not None:
                self.latest_rss = rss
                self.rss_samples += 1
                self.server_peak_rss = self._peak(self.server_peak_rss, rss)
                if self.tracking:
                    self.request_peak_rss = self._peak(self.request_peak_rss, rss)
            if metal is not None:
                self.latest_metal = metal
                self.metal_samples += 1
                self.server_peak_metal = self._peak(self.server_peak_metal, metal)
                if self.tracking:
                    self.request_peak_metal = self._peak(self.request_peak_metal, metal)

    def _run(self) -> None:
        while not self.closed.wait(self.interval_seconds):
            self._sample()

    def _row_locked(self) -> dict:
        return {
            "rss_bytes": self.latest_rss,
            "metal_bytes": self.latest_metal,
            "request_peak_rss_bytes": self.request_peak_rss,
            "request_peak_metal_bytes": self.request_peak_metal,
            "server_peak_rss_bytes": self.server_peak_rss,
            "server_peak_metal_bytes": self.server_peak_metal,
            "rss_samples": self.rss_samples,
            "metal_samples": self.metal_samples,
            "memory_errors": self.errors[-3:],
        }

    def snapshot(self) -> dict:
        self._sample()
        with self.lock:
            return self._row_locked()

    def begin_request(self) -> None:
        self._sample()
        with self.lock:
            self.request_peak_rss = self.latest_rss
            self.request_peak_metal = self.latest_metal
            self.tracking = True

    def end_request(self) -> dict:
        self._sample()
        with self.lock:
            self.tracking = False
            row = self._row_locked()
            row["idle_rss_bytes"] = self.idle.get("rss_bytes")
            row["idle_metal_bytes"] = self.idle.get("metal_bytes")
            return row

    def close(self) -> None:
        self.closed.set()
        self.thread.join(timeout=3)


def post_chat(port: int, payload: dict, timeout: float) -> tuple[dict, float]:
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read())
    return data, (time.perf_counter() - started) * 1000.0


def extract(engine: str, body: dict, wall_ms: float) -> dict:
    """Pull the engine-reported PP/TG/TTFT plus token counts and cache state."""
    usage = body.get("usage") or {}
    message = ((body.get("choices") or [{}])[0].get("message") or {})
    content_hash = hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()
    if engine == "oxide":
        timing = body.get("oxide") or {}
        return {
            "pp_tps": timing.get("pp_tps"),
            "tg_tps": timing.get("tg_tps"),
            "ttft_ms": timing.get("ttft_ms"),
            "prefill_ms": timing.get("prefill_ms"),
            "decode_ms": timing.get("decode_ms"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "wall_ms": round(wall_ms, 3),
            "content_sha256": content_hash,
        }
    timing = body.get("timings") or {}
    return {
        "pp_tps": timing.get("prompt_per_second"),
        "tg_tps": timing.get("predicted_per_second"),
        "ttft_ms": timing.get("prompt_ms"),
        "prefill_ms": timing.get("prompt_ms"),
        "decode_ms": timing.get("predicted_ms"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": timing.get("cache_n"),
        "wall_ms": round(wall_ms, 3),
        "content_sha256": content_hash,
    }


def measure_request(
    name: str, port: int, payload: dict, timeout: float, monitor: MemoryMonitor
) -> dict:
    monitor.begin_request()
    try:
        body, wall_ms = post_chat(port, payload, timeout)
    finally:
        memory = monitor.end_request()
    row = extract(name, body, wall_ms)
    row.update(memory)
    return row


def measure_cold(name: str, cmd: str, port: int, payload: dict, runs: int, args, log_dir: Path):
    results = []
    for index in range(runs):
        proc, log, log_path, monitor = start_server(
            name,
            cmd,
            port,
            f"{name}-cold-{index}",
            log_dir,
            args.startup_timeout,
            args.memory_sample_ms,
        )
        try:
            row = measure_request(name, port, payload, args.request_timeout, monitor)
            row["run"] = index
            results.append(row)
        finally:
            monitor.close()
            stop_server(proc)
            log.close()
    return results


def measure_hot(name: str, cmd: str, port: int, payload: dict, runs: int, args, log_dir: Path):
    results = []
    proc, log, log_path, monitor = start_server(
        name,
        cmd,
        port,
        f"{name}-hot",
        log_dir,
        args.startup_timeout,
        args.memory_sample_ms,
    )
    try:
        warm = measure_request(name, port, payload, args.request_timeout, monitor)
        warm["warmup"] = True
        results.append(warm)
        for index in range(runs):
            row = measure_request(name, port, payload, args.request_timeout, monitor)
            row["run"] = index
            results.append(row)
    finally:
        monitor.close()
        stop_server(proc)
        log.close()
    return results


def median(rows: list[dict], key: str) -> float | None:
    values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
    return statistics.median(values) if values else None


def fmt(value: float | None, places: int = 1) -> str:
    return "-" if value is None else f"{value:.{places}f}"


def fmt_gib(value: float | None) -> str:
    return "-" if value is None else f"{value / 1024**3:.2f}"


def median_gib(rows: list[dict], key: str) -> str:
    return fmt_gib(median(rows, key))


def check_floors(floors_path: Path, results: dict) -> list[str]:
    """Evaluate floor rules against medians from this run."""
    if not floors_path.exists():
        return [f"floors file missing: {floors_path}"]
    spec = json.loads(floors_path.read_text())
    failures = []
    for rule in spec.get("rules", []):
        engine = rule.get("engine", "oxide")
        condition = rule["condition"]
        metric = rule["metric"]
        rows = [r for r in results.get(engine, {}).get(condition, []) if not r.get("warmup")]
        value = median(rows, metric)
        if value is None:
            failures.append(f"{engine} {condition} {metric}: no samples")
            continue
        if rule.get("against") == "splash":
            other_rows = [
                r for r in results.get("splash", {}).get(condition, []) if not r.get("warmup")
            ]
            other = median(other_rows, metric)
            if other is None:
                failures.append(f"{engine} {condition} {metric}: splash missing")
                continue
            slack = float(rule.get("slack", 0.02))
            if rule["compare"] == ">=":
                if rule.get("allow_zero") and value == 0:
                    continue
                required = other * (1.0 - slack)
                if value < required:
                    failures.append(
                        f"{engine} {condition} {metric} {value:.2f} < {required:.2f} "
                        f"(splash {other:.2f}, slack {slack:.0%})"
                    )
            else:
                required = other * (1.0 + slack)
                if value > required:
                    failures.append(
                        f"{engine} {condition} {metric} {value:.2f} > {required:.2f} "
                        f"(splash {other:.2f}, slack {slack:.0%})"
                    )
        else:
            threshold = float(rule["value"])
            if rule["compare"] == ">=" and value < threshold:
                failures.append(f"{engine} {condition} {metric} {value:.2f} < floor {threshold:.2f}")
            if rule["compare"] == "<=" and value > threshold:
                failures.append(f"{engine} {condition} {metric} {value:.2f} > floor {threshold:.2f}")
    return failures


def render_markdown(meta: dict, results: dict) -> str:
    lines = [
        "# Oxide vs Splash benchmark",
        "",
        f"- timestamp: {meta['timestamp']}",
        f"- prompt: `{meta['prompt_file']}` sha256 `{meta['prompt_sha256']}` ({meta['prompt_chars']} chars)",
        f"- max_tokens: {meta['max_tokens']}, reasoning_effort: {meta['reasoning']}, temperature: {meta['temperature']}",
        f"- cold: {meta['cold_runs']} fresh servers per engine; hot: {meta['hot_runs']} repeated identical requests after one warmup",
        f"- oxide command: `{meta['oxide_cmd']}`",
        f"- splash command: `{meta['splash_cmd']}`",
        f"- memory: process-tree RSS and live Metal allocations sampled every {meta['memory_sample_ms']} ms; peaks cover each measured request",
        "",
        "| Engine | Condition | Median PP (tok/s) | Median TG (tok/s) | Median TTFT (ms) | Median cached | RSS GiB | Peak RSS GiB | Metal GiB | Peak Metal GiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for engine in meta["engines"]:
        for condition in ("cold", "hot"):
            rows = [r for r in results[engine][condition] if not r.get("warmup")]
            lines.append(
                "| {engine} | {condition} | {pp} | {tg} | {ttft} | {cached} | {rss} | {peak_rss} | {metal} | {peak_metal} |".format(
                    engine=engine,
                    condition=condition,
                    pp=fmt(median(rows, "pp_tps")),
                    tg=fmt(median(rows, "tg_tps")),
                    ttft=fmt(median(rows, "ttft_ms")),
                    cached=fmt(median(rows, "cached_tokens"), 0),
                    rss=median_gib(rows, "rss_bytes"),
                    peak_rss=median_gib(rows, "request_peak_rss_bytes"),
                    metal=median_gib(rows, "metal_bytes"),
                    peak_metal=median_gib(rows, "request_peak_metal_bytes"),
                )
            )
    lines += [
        "",
        "| Engine | Condition | Run | PP (tok/s) | TG (tok/s) | TTFT (ms) | cached | wall (ms) | RSS GiB | Peak RSS GiB | Metal GiB | Peak Metal GiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for engine in meta["engines"]:
        for condition in ("cold", "hot"):
            for row in results[engine][condition]:
                label = "warmup" if row.get("warmup") else str(row.get("run"))
                lines.append(
                    "| {engine} | {condition} | {label} | {pp} | {tg} | {ttft} | {cached} | {wall} | {rss} | {peak_rss} | {metal} | {peak_metal} |".format(
                        engine=engine,
                        condition=condition,
                        label=label,
                        pp=fmt(row.get("pp_tps")),
                        tg=fmt(row.get("tg_tps")),
                        ttft=fmt(row.get("ttft_ms")),
                        cached=fmt(row.get("cached_tokens"), 0),
                        wall=fmt(row.get("wall_ms")),
                        rss=fmt_gib(row.get("rss_bytes")),
                        peak_rss=fmt_gib(row.get("request_peak_rss_bytes")),
                        metal=fmt_gib(row.get("metal_bytes")),
                        peak_metal=fmt_gib(row.get("request_peak_metal_bytes")),
                    )
                )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", default="oxide,splash", help="comma list of engines to measure")
    parser.add_argument("--prompt-file", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--reasoning", default="xhigh")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--cold-runs", type=int, default=3)
    parser.add_argument("--hot-runs", type=int, default=3)
    parser.add_argument("--oxide-port", type=int, default=1234)
    parser.add_argument("--splash-port", type=int, default=8000)
    parser.add_argument("--oxide-cmd", default=None, help="shell command with {port} placeholder")
    parser.add_argument("--splash-cmd", default=None, help="shell command with {port} placeholder")
    parser.add_argument("--lora-dir", default=None, help="adapter directory; defaults to the cached harness LoRA")
    parser.add_argument("--no-lora", action="store_true")
    parser.add_argument("--out", default="tests/bench/splash-parity")
    parser.add_argument("--log-dir", default="target/bench-compare")
    parser.add_argument("--startup-timeout", type=float, default=300.0)
    parser.add_argument("--request-timeout", type=float, default=900.0)
    parser.add_argument("--memory-sample-ms", type=int, default=100)
    parser.add_argument("--gate", action="store_true", help="enforce floor rules after measuring")
    parser.add_argument("--floors", default="tests/bench/floors.json")
    args = parser.parse_args()
    if args.memory_sample_ms <= 0:
        parser.error("--memory-sample-ms must be positive")

    prompt_path = Path(args.prompt_file)
    if not prompt_path.is_absolute():
        prompt_path = ROOT / prompt_path
    prompt = prompt_path.read_text()
    lora = None if args.no_lora else (args.lora_dir or lora_dir())
    oxide_cmd = args.oxide_cmd or default_oxide_cmd(lora)
    splash_cmd = args.splash_cmd or default_splash_cmd(lora)
    commands = {"oxide": oxide_cmd, "splash": splash_cmd}
    ports = {"oxide": args.oxide_port, "splash": args.splash_port}
    engines = [name.strip() for name in args.engines.split(",") if name.strip()]

    log_dir = ROOT / args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    payload_for = {
        "oxide": {
            "model": "oxide",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "stream": False,
            "reasoning_effort": args.reasoning,
        },
        "splash": {
            "model": "splash",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "stream": False,
            "reasoning_effort": args.reasoning,
        },
    }

    results = {}
    for engine in engines:
        cmd = commands[engine].replace("{port}", str(ports[engine]))
        results[engine] = {"cold": [], "hot": []}
        if args.cold_runs > 0:
            results[engine]["cold"] = measure_cold(
                engine, cmd, ports[engine], payload_for[engine], args.cold_runs, args, log_dir
            )
        if args.hot_runs > 0:
            results[engine]["hot"] = measure_hot(
                engine, cmd, ports[engine], payload_for[engine], args.hot_runs, args, log_dir
            )

    meta = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prompt_file": str(prompt_path.relative_to(ROOT)) if prompt_path.is_relative_to(ROOT) else str(prompt_path),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "prompt_chars": len(prompt),
        "max_tokens": args.max_tokens,
        "reasoning": args.reasoning,
        "temperature": args.temperature,
        "cold_runs": args.cold_runs,
        "hot_runs": args.hot_runs,
        "memory_sample_ms": args.memory_sample_ms,
        "rss_method": "sum of ps RSS across each server process tree",
        "metal_method": {
            "oxide": "/oxide/v1/usage memory.metal_bytes",
            "splash": "/status memory_actual.current_bytes",
        },
        "engines": engines,
        "oxide_cmd": oxide_cmd.replace("{port}", str(args.oxide_port)),
        "splash_cmd": splash_cmd.replace("{port}", str(args.splash_port)),
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"meta": meta, "results": results}, indent=2) + "\n")
    markdown = render_markdown(meta, results)
    out.with_suffix(".md").write_text(markdown)
    print(markdown, end="")
    print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.md')}", file=sys.stderr)
    if args.gate:
        floors = Path(args.floors)
        if not floors.is_absolute():
            floors = ROOT / floors
        failures = check_floors(floors, results)
        if failures:
            for failure in failures:
                print(f"floor fail: {failure}", file=sys.stderr)
            return 1
        print("floors ok", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
