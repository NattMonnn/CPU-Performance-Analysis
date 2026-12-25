# CPU-Performance-Analysis

Reproducible benchmark harness for **CPE-202 (Computer Organization and Architecture)** at Thai-Nichi Institute of Technology[cite: 1, 2].
- **Phase 1 (Baseline):** Compiler/workload variants (e.g., Python loop vs. NumPy, and C++ `-O0` / `-O2` / `-O3` / `-Os` when compiled)[cite: 2, 6].
- **Phase 2 (Extension):** Thread/core scaling sweeps (`1 -> N` threads) and optional affinity/contention checks[cite: 2, 6].

## Repository Layout
- `configs/baseline.json` — Fixed seed, warm-up, trial count, workload sizes, and comparison conditions.
- `requirements.txt` — Pinned Python dependencies for `.venv` (e.g., `numpy`, `psutil`, `matplotlib`).
- `scripts/` — Runner, metadata/telemetry collector, and plotting scripts (in progress).
- `results/raw/` — Ignored local raw traces (keep out of Git).
- `results/summary/<machine-tag>/` — Tracked per-machine CSV/JSON summaries for charts and the report.

## Setup (Windows / VS Code)
1. Clone the repository and open the folder in VS Code.
2. Create and activate the virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1