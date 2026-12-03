"""Convert a CSV-packed dataset into the standard layout used by data.py.

Some Kaggle uploads (e.g. ``thedevastator/rsicd-image-caption-dataset``) store each split as
one CSV with the columns ``filename, captions, image`` where

* ``captions`` is the printed form of a numpy string array: ``['a b.' 'c d.' ...]``
* ``image``    is the printed form of a dict holding the raw file: ``{'bytes': b'\\xff\\xd8...'}``

This module unpacks them once into::

    <out_dir>/images/<file>.jpg
    <out_dir>/dataset_<name>.json      (Karpathy style: images -> sentences/split)

``ensure_standard_layout`` is called by run.py and does nothing for datasets that already
have a usable layout.
"""
from __future__ import annotations

import ast
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

REQUIRED_COLUMNS = {"filename", "captions", "image"}
SPLIT_OF = (("train", "train"), ("test", "test"), ("valid", "val"), ("val", "val"), ("dev", "val"))
_QUOTED = re.compile(r"""'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)\"""")


def _raise_csv_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def parse_captions(cell: str) -> List[str]:
    """Parse a numpy-style string array (no commas between items) into a list of str."""
    cell = cell.strip()
    if cell.startswith("[") and cell.endswith("]"):
        # A normal Python list literal (with commas) also works.
        try:
            parsed = ast.literal_eval(cell)
            if isinstance(parsed, (list, tuple)) and all(isinstance(x, str) for x in parsed) and len(parsed) != 1:
                return [x.strip() for x in parsed if x.strip()]
        except (ValueError, SyntaxError):
            pass
    out = []
    for m in _QUOTED.finditer(cell):
        text = m.group(1) if m.group(1) is not None else m.group(2)
        text = bytes(text, "utf-8").decode("unicode_escape") if "\\" in text else text
        text = " ".join(text.split())
        if text:
            out.append(text)
    return out


def parse_image_bytes(cell: str) -> Optional[bytes]:
    try:
        value = ast.literal_eval(cell)
    except (ValueError, SyntaxError, MemoryError):
        return None
    if isinstance(value, dict) and isinstance(value.get("bytes"), (bytes, bytearray)):
        return bytes(value["bytes"])
    return None


def _split_of(path: Path) -> Optional[str]:
    name = path.name.lower()
    for keyword, split in SPLIT_OF:
        if keyword in name:
            return split
    return None


def find_packed_csvs(root: Path) -> Dict[str, Path]:
    """Return {split: csv_path} for CSVs that have the filename/captions/image columns."""
    _raise_csv_limit()
    found: Dict[str, Path] = {}
    for path in sorted(root.rglob("*.csv")):
        split = _split_of(path)
        if split is None or split in found:
            continue
        try:
            with open(path, newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), [])
        except (OSError, UnicodeDecodeError):
            continue
        if REQUIRED_COLUMNS.issubset(set(header)):
            found[split] = path
    return found


def prepare(root: Path, out_dir: Path, name: str) -> Path:
    """Unpack the CSVs under ``root`` into ``out_dir`` and return ``out_dir``."""
    _raise_csv_limit()
    csvs = find_packed_csvs(root)
    if "train" not in csvs:
        raise ValueError(f"No train CSV with columns {sorted(REQUIRED_COLUMNS)} under {root}")
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    items: List[dict] = []
    skipped = 0
    for split, path in csvs.items():
        count = 0
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                data = parse_image_bytes(row["image"])
                captions = parse_captions(row["captions"])
                if data is None or not captions:
                    skipped += 1
                    continue
                filename = Path(row["filename"]).name
                (image_dir / filename).write_bytes(data)
                items.append({"filename": filename, "split": split,
                              "sentences": [{"raw": c} for c in captions]})
                count += 1
        print(f"[prepare] {split}: {count} images from {path.name}")
    if skipped:
        print(f"[prepare] WARNING: skipped {skipped} rows with unreadable image or captions")

    (out_dir / f"dataset_{name}.json").write_text(json.dumps({"images": items}), encoding="utf-8")
    return out_dir


def ensure_standard_layout(root: str | Path, name: str) -> Path:
    """Return a directory data.py can read; unpack CSV-packed datasets on first use."""
    root = Path(root)
    if not find_packed_csvs(root):
        return root
    scratch = Path("/kaggle/temp") if Path("/kaggle/temp").is_dir() else Path("prepared")
    out_dir = scratch / f"{name}_prepared"
    marker = out_dir / f"dataset_{name}.json"
    if marker.exists():
        print(f"[prepare] reusing {out_dir}")
        return out_dir
    print(f"[prepare] unpacking CSV dataset {root} -> {out_dir} (one-time, takes a few minutes)")
    return prepare(root, out_dir, name)


if __name__ == "__main__":
    # python prepare_csv.py <dataset_root> <name>
    result = ensure_standard_layout(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "dataset")
    print("ready:", result)
