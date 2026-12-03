"""Download Flickr8k / Flickr30k (+ Karpathy splits) from Kaggle and link them to data/.

Usage (Colab / Kaggle):
    python scripts/download_data.py --datasets flickr8k flickr30k karpathy

Public Kaggle datasets usually download without login. If you get a 401/403,
set KAGGLE_USERNAME and KAGGLE_KEY (Kaggle -> Settings -> API -> Create token).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

KAGGLE_SLUGS = {
    "flickr8k": "adityajn105/flickr8k",
    "flickr30k": "hsankesara/flickr-image-dataset",
    "karpathy": "shtvkumar/karpathy-splits",
}


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        print(f"  {dst} already exists, leaving it.")
        return
    os.symlink(src, dst, target_is_directory=True)
    print(f"  linked {dst} -> {src}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["flickr8k", "flickr30k", "karpathy"],
                        choices=sorted(KAGGLE_SLUGS))
    parser.add_argument("--data_dir", default="data")
    args = parser.parse_args()

    import kagglehub  # imported here so the rest of the project does not need it

    for name in args.datasets:
        print(f"Downloading {name} ({KAGGLE_SLUGS[name]}) ...")
        try:
            path = Path(kagglehub.dataset_download(KAGGLE_SLUGS[name]))
        except Exception as exc:  # network/auth problems should not stop the others
            print(f"  FAILED: {exc}")
            if name == "karpathy":
                print("  -> training will fall back to a seeded random split (mention this in the report).")
            continue
        link(path, Path(args.data_dir) / name)
    print("Done. Contents of data/:")
    for p in sorted(Path(args.data_dir).iterdir()):
        print("  ", p, "->", os.listdir(p)[:6])


if __name__ == "__main__":
    main()
