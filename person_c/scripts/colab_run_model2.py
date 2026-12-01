"""Run Model 2 (BLIP ITC + ITM) on Flowers-102 and CUB-200, then aggregate results."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = "/content/fine_grained_retrieval"

for dataset in ["flowers102", "cub200"]:
    print(f"\n=== Evaluating BLIP (ITC + ITM) on {dataset} ===", flush=True)
    cmd = [
        sys.executable,
        "-m",
        "scripts.eval_blip",
        "--dataset",
        dataset,
        "--data-dir",
        f"{ROOT}/datasets/{dataset}",
        "--results-dir",
        f"{ROOT}/results",
        "--top-k",
        "16",
        "--max-eval-caps",
        "1",
        "--max-images",
        "1000",
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)

print("\n=== Aggregating Unified Results ===", flush=True)
subprocess.run(
    [sys.executable, "-m", "eval.results_aggregator", "--results-dir", f"{ROOT}/results"],
    cwd=ROOT,
    check=True,
)

for p in sorted(Path(f"{ROOT}/results").glob("*.json")):
    print(f"\n--- {p.name} ---")
    print(p.read_text(encoding="utf-8"))
