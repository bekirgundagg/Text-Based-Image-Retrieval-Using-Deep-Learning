"""Aggregate the result JSON files of part C into CSV, Markdown and LaTeX tables.

The team-wide table (parts A, B and C) is built by ``tools/collect_results.py``
at the repository root; this script only covers the fine-grained experiments.

    python -m eval.results_aggregator --results-dir results
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

BASE_COLUMNS = ["Dataset", "Model", "Test images", "Test captions"]
METRIC_COLUMNS = [
    "i2t_r1",
    "i2t_r5",
    "i2t_r10",
    "i2t_medr",
    "t2i_r1",
    "t2i_r5",
    "t2i_r10",
    "t2i_medr",
    "rsum",
]
ALL_COLUMNS = BASE_COLUMNS + METRIC_COLUMNS
DATASET_NAMES = {"cub200": "CUB-200", "flowers102": "Oxford-102"}


def aggregate_results(results_dir: str | Path) -> list[dict[str, Any]]:
    """Load every ``*.json`` result file in ``results_dir`` into sorted table rows."""
    rows: list[dict[str, Any]] = []
    for json_file in sorted(Path(results_dir).glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        if "metrics" not in data:
            continue
        row: dict[str, Any] = {
            "Dataset": DATASET_NAMES.get(data.get("dataset", ""), data.get("dataset", "")),
            "Model": data.get("model", ""),
            "Test images": data.get("n_images"),
            "Test captions": data.get("n_captions"),
        }
        for col in METRIC_COLUMNS:
            val = data["metrics"].get(col)
            row[col] = round(float(val), 2) if val is not None else None
        rows.append(row)
    rows.sort(key=lambda r: (r["Dataset"], r["Model"]))
    return rows


def _fmt(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:.2f}"
    return str(val)


def to_markdown(rows: list[dict[str, Any]]) -> str:
    header = "| " + " | ".join(ALL_COLUMNS) + " |"
    sep = "|" + "---|" * len(ALL_COLUMNS)
    body = ["| " + " | ".join(_fmt(r.get(col)) for col in ALL_COLUMNS) + " |" for r in rows]
    return "\n".join([header, sep, *body])


def to_latex(rows: list[dict[str, Any]]) -> str:
    col_spec = "ll" + "r" * (len(ALL_COLUMNS) - 2)
    lines = [
        "\\begin{tabular}{" + col_spec + "}",
        "\\hline",
        " & ".join(col.replace("_", "\\_") for col in ALL_COLUMNS) + " \\\\",
        "\\hline",
    ]
    for r in rows:
        lines.append(" & ".join(_fmt(r.get(col)).replace("_", "\\_") for col in ALL_COLUMNS) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    rows = aggregate_results(res_dir)

    with (res_dir / "results_person_c.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ALL_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    md = "# Part C results (test split)\n\n" + to_markdown(rows) + "\n"
    (res_dir / "results_person_c.md").write_text(md, encoding="utf-8")
    (res_dir / "results_person_c.tex").write_text(to_latex(rows) + "\n", encoding="utf-8")
    print(md)
    print(f"Saved results_person_c.{{csv,md,tex}} to {res_dir}")


if __name__ == "__main__":
    main()
