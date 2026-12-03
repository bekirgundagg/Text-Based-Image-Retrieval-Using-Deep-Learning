"""Collect every `test_metrics.json` under a runs folder into one table.

Usage:
    python scripts/make_table.py --runs runs             # Markdown
    python scripts/make_table.py --runs runs --latex     # LaTeX tabular for the report
    python scripts/make_table.py --runs runs --csv results.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

COLUMNS = ["t2i_R@1", "t2i_R@5", "t2i_R@10", "i2t_R@1", "i2t_R@5", "i2t_R@10", "rsum"]
HEADERS = ["T2I R@1", "T2I R@5", "T2I R@10", "I2T R@1", "I2T R@5", "I2T R@10", "rSum"]


def collect(runs: Path) -> List[Dict]:
    rows = []
    for path in sorted(runs.glob("*/test_metrics.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        rows.append({
            "dataset": data["dataset"],
            "model": data["model"],
            "setting": data.get("setting", ""),
            "experiment": data["experiment"],
            **{c: data["metrics"][c] for c in COLUMNS},
        })
    return sorted(rows, key=lambda r: (r["dataset"], r["model"], r["setting"]))


def to_markdown(rows: List[Dict]) -> str:
    head = "| Dataset | Model | Setting | " + " | ".join(HEADERS) + " |"
    sep = "|" + "---|" * (3 + len(HEADERS))
    body = [
        f"| {r['dataset']} | {r['model']} | {r['setting']} | " + " | ".join(f"{r[c]:.1f}" for c in COLUMNS) + " |"
        for r in rows
    ]
    return "\n".join([head, sep, *body])


def to_latex(rows: List[Dict]) -> str:
    lines = [
        "\\begin{tabular}{lll" + "r" * len(HEADERS) + "}",
        "\\hline",
        "Dataset & Model & Setting & " + " & ".join(HEADERS) + " \\\\",
        "\\hline",
    ]
    for r in rows:
        values = " & ".join(f"{r[c]:.1f}" for c in COLUMNS)
        lines.append(f"{r['dataset']} & {r['model']} & {r['setting']} & {values} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--latex", action="store_true")
    parser.add_argument("--csv", default=None)
    args = parser.parse_args()
    rows = collect(Path(args.runs))
    if not rows:
        raise SystemExit(f"No test_metrics.json found under {args.runs}")
    print(to_latex(rows) if args.latex else to_markdown(rows))
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
