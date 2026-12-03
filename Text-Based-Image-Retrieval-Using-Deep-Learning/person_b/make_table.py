"""Collect results/*.json into one table (markdown + csv) for the report.

    python make_table.py            # reads <output_dir>/results
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from config import Config

COLUMNS = ["i2t_r1", "i2t_r5", "i2t_r10", "t2i_r1", "t2i_r5", "t2i_r10", "mean_recall"]
HEADER = ["Dataset", "Model", "i2t R@1", "i2t R@5", "i2t R@10", "t2i R@1", "t2i R@5", "t2i R@10", "mRecall"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default=Config().output_dir)
    args = parser.parse_args()

    results_dir = Path(args.output_dir) / "results"
    rows = []
    for path in sorted(results_dir.glob("*.json")):
        if path.stem.endswith("_debug"):
            continue
        r = json.loads(path.read_text())
        cfg = r["config"]
        rows.append([cfg["dataset"].upper(), cfg["model"]] + [f"{r['test'][c]:.2f}" for c in COLUMNS])
    if not rows:
        raise SystemExit(f"No result files found in {results_dir}")

    lines = ["| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    table = "\n".join(lines)
    print(table)

    out_dir = Path(args.output_dir)
    (out_dir / "results_table.md").write_text(table + "\n")
    with open(out_dir / "results_table.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
