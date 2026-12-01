"""CLI entry point to prepare CUB-200 and Oxford-102 Flowers datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

from data.cub200 import prepare_cub200_from_archives, prepare_cub200_from_hf
from data.flowers102 import prepare_flowers102_from_archives


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["cub200", "flowers102"])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--images-root", default=None)
    parser.add_argument("--captions-root", default=None)
    args = parser.parse_args()

    out = Path(args.output_dir)
    if args.dataset == "cub200":
        if args.images_root and args.captions_root:
            prepare_cub200_from_archives(args.images_root, args.captions_root, out)
        else:
            prepare_cub200_from_hf(out)
    else:
        if not (args.images_root and args.captions_root):
            raise ValueError(
                "For flowers102, pass --images-root (jpg dir) and --captions-root (text_c10 dir)."
            )
        prepare_flowers102_from_archives(args.images_root, args.captions_root, out)


if __name__ == "__main__":
    main()
