"""Collect the test results of all three parts into one unified table.

Each part keeps its own result format; this script only reads them:

* person_a/results/results_person_a.csv      (general domain: Flickr8k, Flickr30k)
* person_b/results/*.json                    (remote sensing: RSICD, RSITMD)
* person_c/results/*.json                    (fine-grained: CUB-200, Oxford-102 Flowers)

All parts use the same metric definition: text-to-image Recall@K counts a hit
when the caption's own image is in the top K; image-to-text Recall@K counts a
hit when any caption of the image is in the top K. rSum is the sum of the six
recalls (= 6 x the "mean recall" reported by person B).

Usage (from the repository root):
    python tools/collect_results.py                 # writes results/unified_results.{md,csv,tex}
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
RECALLS = ["t2i_r1", "t2i_r5", "t2i_r10", "i2t_r1", "i2t_r5", "i2t_r10"]

DATASET_NAMES = {
    "flickr8k": "Flickr8k",
    "flickr30k": "Flickr30k",
    "rsicd": "RSICD",
    "rsitmd": "RSITMD",
    "cub200": "CUB-200",
    "flowers102": "Oxford-102",
}
DOMAINS = {
    "flickr8k": "General",
    "flickr30k": "General",
    "rsicd": "Remote sensing",
    "rsitmd": "Remote sensing",
    "cub200": "Fine-grained",
    "flowers102": "Fine-grained",
}
MODEL_NAMES = {
    "clip": "CLIP ViT-B/32",
    "vsepp": "VSE++ (ResNet-50 + GRU)",
    "dual_encoder": "Dual encoder (ResNet-50 + DistilBERT)",
    "siglip": "SigLIP-base",
}
# Test gallery (images / captions) of parts A and B.
GALLERIES = {
    ("flickr8k", "*"): "1000 / 5000",
    ("flickr30k", "*"): "1000 / 5000",
    ("rsicd", "*"): "1093 / 5465",
    ("rsitmd", "*"): "452 / 2260",
}  # part C stores n_images / n_captions in its result files


@dataclass
class Row:
    part: str
    domain: str
    dataset: str
    model: str
    setting: str
    gallery: str
    t2i_r1: float
    t2i_r5: float
    t2i_r10: float
    i2t_r1: float
    i2t_r5: float
    i2t_r10: float
    rsum: float


def _gallery(dataset: str, model: str) -> str:
    key = model.lower()
    for (ds, family), value in GALLERIES.items():
        if ds == dataset and (family == "*" or family in key):
            return value
    return "n/a"


def _row(part: str, dataset: str, model: str, setting: str, recalls: List[float],
         rsum: float | None = None) -> Row:
    """rsum defaults to the sum of the recalls; pass the stored value when the recalls are rounded."""
    return Row(part, DOMAINS[dataset], DATASET_NAMES[dataset], MODEL_NAMES.get(model, model), setting,
               _gallery(dataset, model), *recalls, sum(recalls) if rsum is None else rsum)


def read_person_a(path: Path) -> List[Row]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            recalls = [float(r[k]) for k in ["t2i_R@1", "t2i_R@5", "t2i_R@10", "i2t_R@1", "i2t_R@5", "i2t_R@10"]]
            rows.append(_row("A", r["dataset"], r["model"], r["setting"], recalls, float(r["rsum"])))
    return rows


def read_person_b(folder: Path) -> List[Row]:
    rows = []
    for path in sorted(folder.glob("*.json")):
        if path.stem.endswith("_debug"):
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        cfg = r["config"]
        setting = f"fine-tune, {cfg['epochs']} ep (best {r['best_epoch']})"
        rows.append(_row("B", cfg["dataset"], cfg["model"], setting, [r["test"][k] for k in RECALLS]))
    return rows


def read_person_c(folder: Path) -> List[Row]:
    rows = []
    for path in sorted(folder.glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        model = r["model"]
        if "fine-tuned" in model:
            setting = f"ITC fine-tuned (best {r['best_epoch']})" if "best_epoch" in r else "ITC fine-tuned"
        elif "BLIP" in model:
            setting = "zero-shot (COCO pre-trained)"
        else:
            setting = f"trained, rescue (best {r['best_epoch']})" if "best_epoch" in r else "trained"
        row = _row("C", r["dataset"], model, setting, [r["metrics"][k] for k in RECALLS])
        if "n_images" in r:
            row.gallery = f"{r['n_images']} / {r['n_captions']}"
        rows.append(row)
    return rows


def to_markdown(rows: List[Row]) -> str:
    head = ["Part", "Domain", "Dataset", "Model", "Setting", "Test img / cap",
            "T2I R@1", "T2I R@5", "T2I R@10", "I2T R@1", "I2T R@5", "I2T R@10", "rSum"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        nums = [getattr(r, k) for k in RECALLS] + [r.rsum]
        lines.append(f"| {r.part} | {r.domain} | {r.dataset} | {r.model} | {r.setting} | {r.gallery} | "
                     + " | ".join(f"{v:.1f}" for v in nums) + " |")
    return "\n".join(lines) + "\n"


def to_latex(rows: List[Row]) -> str:
    lines = [
        "\\begin{tabular}{llllrrrrrrr}",
        "\\hline",
        "Domain & Dataset & Model & Setting & T2I R@1 & T2I R@5 & T2I R@10 & I2T R@1 & I2T R@5 & I2T R@10 & rSum \\\\",
        "\\hline",
    ]
    previous = None
    for r in rows:
        if previous is not None and r.domain != previous:
            lines.append("\\hline")
        previous = r.domain
        nums = " & ".join(f"{getattr(r, k):.1f}" for k in RECALLS + ["rsum"])
        lines.append(f"{r.domain} & {r.dataset} & {r.model} & {r.setting} & {nums} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    return "\n".join(lines).replace("%", "\\%") + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", default=str(ROOT / "results"))
    args = parser.parse_args()

    rows = (read_person_a(ROOT / "person_a/results/results_person_a.csv")
            + read_person_b(ROOT / "person_b/results")
            + read_person_c(ROOT / "person_c/results"))
    order = list(DATASET_NAMES.values())
    rows.sort(key=lambda r: (order.index(r.dataset), r.model, -r.rsum))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "unified_results.md").write_text(to_markdown(rows), encoding="utf-8")
    (out / "unified_results.tex").write_text(to_latex(rows), encoding="utf-8")
    with open(out / "unified_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([fld.name for fld in fields(Row)])
        for r in rows:
            writer.writerow([getattr(r, fld.name) if not isinstance(getattr(r, fld.name), float)
                             else round(getattr(r, fld.name), 2) for fld in fields(Row)])
    print(to_markdown(rows))
    print(f"written to {out}/unified_results.{{md,csv,tex}}")


if __name__ == "__main__":
    main()
