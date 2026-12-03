"""Print what is inside /kaggle/input so the data layout can be checked.

    python inspect_data.py [root]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def summarize_dir(root: Path, max_depth: int = 3) -> None:
    for path in sorted(root.rglob("*")):
        depth = len(path.relative_to(root).parts)
        if path.is_dir() and depth <= max_depth:
            files = [p for p in path.iterdir() if p.is_file()]
            exts = Counter(p.suffix.lower() for p in files)
            print(f"{'  ' * (depth - 1)}{path.name}/  files={dict(exts)}")


def show_json(path: Path) -> None:
    print(f"\n--- {path} ---")
    if path.stat().st_size > 500e6:
        print("(too large to preview)")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        print("top-level keys:", list(data.keys()))
        first_list = next((v for v in data.values() if isinstance(v, list) and v), None)
        if first_list:
            print("first item:", json.dumps(first_list[0], ensure_ascii=False)[:600])
            print("split counts:", Counter(i.get("split") for i in first_list if isinstance(i, dict)))
    elif isinstance(data, list) and data:
        print("first item:", json.dumps(data[0], ensure_ascii=False)[:600])


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/kaggle/input")
    print(f"=== folder tree of {root} ===")
    summarize_dir(root)
    for path in sorted(root.rglob("*.json"))[:6]:
        show_json(path)
    for path in sorted(root.rglob("*.csv"))[:4]:
        print(f"\n--- {path} ---")
        with open(path, encoding="utf-8", errors="replace") as f:
            for _ in range(4):
                print(f.readline().rstrip()[:300])


if __name__ == "__main__":
    main()
