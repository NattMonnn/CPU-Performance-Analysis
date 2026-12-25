import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def percentile(values: list[float], q: float) -> float:
    if not values:
        return math.nan
    return float(np.percentile(np.array(values, dtype=np.float64), q))


def peak_rss_mb() -> float:
    proc = psutil.Process(os.getpid())
    mem = proc.memory_info()
    peak = getattr(mem, "peak_wset", None) or getattr(mem, "rss", 0)
    return float(peak) / (1024 * 1024)


def run_python_pure_matmul(dim: int, repeats: int, rng: np.random.Generator) -> float:
    a = rng.random((dim, dim), dtype=np.float64).tolist()
    b = rng.random((dim, dim), dtype=np.float64).tolist()
    # Transpose b for cache-friendlier pure Python access
    b_t = list(zip(*b))
    total = 0.0
    for _ in range(repeats):
        for i in range(dim):
            row_a = a[i]
            for j in range(dim):
                col_b = b_t[j]
                s = 0.0
                for k in range(dim):
                    s += row_a[k] * col_b[k]
                total += s
    return total


def run_numpy_matmul(dim: int, repeats: int, rng: np.random.Generator) -> float:
    a = rng.random((dim, dim), dtype=np.float64)
    b = rng.random((dim, dim), dtype=np.float64)
    total = 0.0
    for _ in range(repeats):
        c = a @ b
        total += float(c[0, 0])
    return total


def run_python_pure_reduction(length: int, rng: np.random.Generator) -> float:
    arr = rng.random(length, dtype=np.float64).tolist()
    total = 0.0
    for x in arr:
        total += x * 1.000001
    return total


def run_numpy_reduction(length: int, rng: np.random.Generator) -> float:
    arr = rng.random(length, dtype=np.float64)
    return float(np.sum(arr * 1.000001))


def execute_condition(condition: str, cfg: dict, seed: int) -> tuple[float, list[float]]:
    workloads = cfg["workloads"]
    dim = int(workloads["matrix_multiply"]["dimension"])
    repeats = int(workloads["matrix_multiply"]["repeats"])
    length = int(workloads["reduction_sum"]["length"])

    if condition == "python_pure":
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        run_python_pure_matmul(min(dim, 128), 1, rng)  # capped for sanity in PoC
        run_python_pure_reduction(min(length, 500_000), rng)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return elapsed_ms, []

    if condition == "numpy_vectorized":
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        run_numpy_matmul(dim, repeats, rng)
        run_numpy_reduction(length, rng)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return elapsed_ms, []

    raise NotImplementedError(f"Condition '{condition}' is not wired yet.")


def collect_metadata(repo_root: Path, config_path: Path, machine_tag: str, cfg: dict) -> dict:
    freq = psutil.cpu_freq()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "machine_tag": machine_tag,
        "git_commit": get_git_commit(repo_root),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "cpu_freq_mhz_current": freq.current if freq else None,
        "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "protocol": cfg["protocol"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CPE-202 CPU benchmark runner")
    parser.add_argument("--config", default="configs/baseline.json", help="Path to config JSON")
    parser.add_argument("--machine-tag", required=True, help="Short ID for this PC (e.g. pc-a-ryzen5)")
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["numpy_vectorized"],
        help="Subset of Phase 1 conditions to run (default: numpy_vectorized)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    config_path = (repo_root / args.config).resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))

    protocol = cfg["protocol"]
    base_seed = int(protocol["seed"])
    warmup_runs = int(protocol["warmup_runs"])
    measured_trials = int(protocol["measured_trials"])
    cooldown_s = float(protocol.get("cooldown_seconds", 0.0))

    raw_dir = repo_root / cfg["output"]["raw_dir"] / args.machine_tag
    summary_dir = repo_root / cfg["output"]["summary_dir"] / args.machine_tag
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    metadata = collect_metadata(repo_root, config_path, args.machine_tag, cfg)
    (summary_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    raw_path = raw_dir / "trials.jsonl"
    summary_rows = []

    with raw_path.open("w", encoding="utf-8") as raw_f:
        for cond in args.conditions:
            try:
                # Warm-up runs (discarded)
                for w in range(warmup_runs):
                    execute_condition(cond, cfg, base_seed + w)
                    if cooldown_s > 0:
                        time.sleep(cooldown_s)

                durations_ms: list[float] = []
                for t in range(measured_trials):
                    trial_seed = base_seed + 10_000 + t
                    ms, _ = execute_condition(cond, cfg, trial_seed)
                    durations_ms.append(ms)
                    raw_f.write(
                        json.dumps(
                            {
                                "machine_tag": args.machine_tag,
                                "condition": cond,
                                "trial": t,
                                "latency_ms": ms,
                                "rss_mb": peak_rss_mb(),
                            }
                        )
                        + "\n"
                    )
                    if cooldown_s > 0:
                        time.sleep(cooldown_s)

                arr = np.array(durations_ms, dtype=np.float64)
                median_ms = float(np.median(arr))
                mean_ms = float(np.mean(arr))
                std_ms = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
                p95_ms = percentile(durations_ms, 95)
                p99_ms = percentile(durations_ms, 99)
                throughput_ops_s = 1000.0 / median_ms if median_ms > 0 else 0.0

                summary_rows.append(
                    {
                        "machine_tag": args.machine_tag,
                        "condition": cond,
                        "trials": measured_trials,
                        "median_ms": round(median_ms, 3),
                        "mean_ms": round(mean_ms, 3),
                        "std_ms": round(std_ms, 3),
                        "p95_ms": round(p95_ms, 3),
                        "p99_ms": round(p99_ms, 3),
                        "throughput_runs_per_s": round(throughput_ops_s, 3),
                        "peak_rss_mb": round(peak_rss_mb(), 2),
                        "status": "ok",
                    }
                )
                print(f"[OK] {cond}: median={median_ms:.2f} ms, p95={p95_ms:.2f} ms, rss={peak_rss_mb():.1f} MB")

            except NotImplementedError as exc:
                print(f"[SKIP] {cond}: {exc}")
                summary_rows.append(
                    {
                        "machine_tag": args.machine_tag,
                        "condition": cond,
                        "trials": 0,
                        "median_ms": "",
                        "mean_ms": "",
                        "std_ms": "",
                        "p95_ms": "",
                        "p99_ms": "",
                        "throughput_runs_per_s": "",
                        "peak_rss_mb": round(peak_rss_mb(), 2),
                        "status": "not_implemented",
                    }
                )

    csv_path = summary_dir / "results.csv"
    fieldnames = list(summary_rows[0].keys()) if summary_rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Wrote {summary_dir / 'metadata.json'} and {csv_path}")


if __name__ == "__main__":
    main()