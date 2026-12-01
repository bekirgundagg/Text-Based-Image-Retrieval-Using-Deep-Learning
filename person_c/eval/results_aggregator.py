"""Aggregate retrieval experiment JSON files into unified CSV, Markdown, and LaTeX tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

TEAM_PLACEHOLDERS: list[dict[str, Any]] = [
    {"person": "Kişi A", "domain": "Genel alan", "dataset": "Flickr8k", "model": "VSE++ (ResNet-50 + GRU)"},
    {"person": "Kişi A", "domain": "Genel alan", "dataset": "Flickr8k", "model": "CLIP ViT-B/32 (fine-tune)"},
    {"person": "Kişi A", "domain": "Genel alan", "dataset": "Flickr30k", "model": "VSE++ (ResNet-50 + GRU)"},
    {"person": "Kişi A", "domain": "Genel alan", "dataset": "Flickr30k", "model": "CLIP ViT-B/32 (fine-tune)"},
    {"person": "Kişi B", "domain": "Uzaktan algılama", "dataset": "RSICD", "model": "Dual-encoder (ResNet-50 + DistilBERT)"},
    {"person": "Kişi B", "domain": "Uzaktan algılama", "dataset": "RSICD", "model": "SigLIP-base (fine-tune)"},
    {"person": "Kişi B", "domain": "Uzaktan algılama", "dataset": "RSITMD", "model": "Dual-encoder (ResNet-50 + DistilBERT)"},
    {"person": "Kişi B", "domain": "Uzaktan algılama", "dataset": "RSITMD", "model": "SigLIP-base (fine-tune)"},
]

BASE_COLUMNS = ["Kişi", "Alan", "Veri Seti", "Model"]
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


def aggregate_results(
    results_dir: str | Path,
    include_team_placeholders: bool = True,
) -> list[dict[str, Any]]:
    """Load all JSON result files in results_dir and build sorted unified rows."""
    res_path = Path(results_dir)
    rows: list[dict[str, Any]] = []

    for json_file in sorted(res_path.glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        metrics = data.get("metrics", {})
        row: dict[str, Any] = {
            "Kişi": data.get("person", "Kişi C"),
            "Alan": data.get("domain", "İnce taneli"),
            "Veri Seti": data.get("dataset", ""),
            "Model": data.get("model", ""),
        }
        for col in METRIC_COLUMNS:
            val = metrics.get(col)
            row[col] = round(float(val), 2) if val is not None else None
        rows.append(row)

    if include_team_placeholders:
        existing_keys = {(r["Kişi"], r["Veri Seti"], r["Model"]) for r in rows}
        for ph in TEAM_PLACEHOLDERS:
            key = (ph["person"], ph["dataset"], ph["model"])
            if key not in existing_keys:
                row = {
                    "Kişi": ph["person"],
                    "Alan": ph["domain"],
                    "Veri Seti": ph["dataset"],
                    "Model": ph["model"],
                }
                for col in METRIC_COLUMNS:
                    row[col] = None
                rows.append(row)

    rows.sort(key=lambda r: (r["Kişi"], r["Veri Seti"], r["Model"]))
    return rows


def _fmt(val: Any) -> str:
    if val is None:
        return "TBD"
    if isinstance(val, float):
        return f"{val:.2f}"
    return str(val)


def to_markdown(rows: list[dict[str, Any]]) -> str:
    header = "| " + " | ".join(ALL_COLUMNS) + " |"
    sep = "| " + " | ".join(["---"] * len(ALL_COLUMNS)) + " |"
    body = [
        "| " + " | ".join(_fmt(r.get(col)) for col in ALL_COLUMNS) + " |"
        for r in rows
    ]
    return "\n".join([header, sep, *body])


def to_latex(rows: list[dict[str, Any]]) -> str:
    col_spec = "l" * len(BASE_COLUMNS) + "r" * len(METRIC_COLUMNS)
    lines = [
        "\\begin{tabular}{" + col_spec + "}",
        "\\hline",
        " & ".join(col.replace("_", "\\_") for col in ALL_COLUMNS) + " \\\\",
        "\\hline",
    ]
    for r in rows:
        vals = [_fmt(r.get(col)).replace("_", "\\_") for col in ALL_COLUMNS]
        lines.append(" & ".join(vals) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--no-placeholders", action="store_true")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    rows = aggregate_results(
        res_dir, include_team_placeholders=not args.no_placeholders
    )

    csv_path = res_dir / "unified_results.csv"
    md_path = res_dir / "unified_results.md"
    tex_path = res_dir / "unified_results.tex"

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ALL_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: _fmt(r.get(k)) for k in ALL_COLUMNS})

    md_text = "# Birleşik Görsel-Metin Erişim Sonuç Tablosu\n\n" + to_markdown(rows)
    md_path.write_text(md_text + "\n", encoding="utf-8")
    tex_path.write_text(to_latex(rows) + "\n", encoding="utf-8")

    print(f"Wrote:\n- {csv_path}\n- {md_path}\n- {tex_path}")


if __name__ == "__main__":
    main()
