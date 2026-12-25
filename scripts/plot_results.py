import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_machine_summaries(summary_root: Path) -> list[dict]:
    rows: list[dict] = []
    for csv_path in sorted(summary_root.glob("*/results.csv")):
        machine_tag = csv_path.parent.name
        meta_path = csv_path.parent / "metadata.json"
        processor = machine_tag
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            processor = meta.get("processor") or machine_tag

        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("status") != "ok":
                    continue
                rows.append(
                    {
                        "machine_tag": machine_tag,
                        "label": f"{machine_tag}\n({processor[:28]})",
                        "condition": r["condition"],
                        "median_ms": float(r["median_ms"]),
                        "p95_ms": float(r["p95_ms"]),
                        "peak_rss_mb": float(r["peak_rss_mb"]),
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot CPE-202 benchmark summaries")
    parser.add_argument("--summary-dir", default="results/summary", help="Summary root folder")
    parser.add_argument("--out-dir", default="results/summary/plots", help="Output chart folder")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    summary_root = repo_root / args.summary_dir
    out_dir = repo_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_machine_summaries(summary_root)
    if not rows:
        print(f"No 'ok' rows found under {summary_root}")
        return

    conditions = sorted({r["condition"] for r in rows})
    labels = sorted({r["label"] for r in rows})

    # 1. Median latency comparison
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(conditions))
    width = 0.8 / max(len(labels), 1)

    for idx, label in enumerate(labels):
        vals = []
        for cond in conditions:
            match = next((r["median_ms"] for r in rows if r["label"] == label and r["condition"] == cond), 0.0)
            vals.append(match)
        offsets = [i + (idx - (len(labels) - 1) / 2) * width for i in x]
        ax.bar(offsets, vals, width=width, label=label)

    ax.set_title("CPE-202 CPU Benchmark: Median Latency")
    ax.set_xticks(list(x))
    ax.set_xticklabels(conditions)
    ax.set_ylabel("Median Latency (ms)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    latency_path = out_dir / "median_latency.png"
    fig.savefig(latency_path, dpi=150)
    plt.close(fig)

    # 2. Peak RSS memory comparison
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for idx, label in enumerate(labels):
        vals = []
        for cond in conditions:
            match = next((r["peak_rss_mb"] for r in rows if r["label"] == label and r["condition"] == cond), 0.0)
            vals.append(match)
        offsets = [i + (idx - (len(labels) - 1) / 2) * width for i in x]
        ax.bar(offsets, vals, width=width, label=label)

    ax.set_title("CPE-202 CPU Benchmark: Peak Memory Footprint")
    ax.set_xticks(list(x))
    ax.set_xticklabels(conditions)
    ax.set_ylabel("Peak RSS (MB)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    rss_path = out_dir / "peak_rss_mb.png"
    fig.savefig(rss_path, dpi=150)
    plt.close(fig)

    print(f"Saved charts to {latency_path} and {rss_path}")


if __name__ == "__main__":
    main()