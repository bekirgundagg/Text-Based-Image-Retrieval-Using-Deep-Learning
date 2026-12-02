"""Evaluate a trained checkpoint, or a pre-trained model zero-shot.

Examples:
    python evaluate.py --config configs/flickr8k_clip.yaml                # uses runs/<exp>/best.pt
    python evaluate.py --config configs/flickr8k_clip.yaml --zero_shot    # no fine-tuning
"""
from __future__ import annotations

import argparse
from pathlib import Path

from tbir.config import load_config
from tbir.data import build_corpus
from tbir.experiment import experiment_dir, load_trained_model, run_test, train_captions
from tbir.models import build_model
from tbir.utils import get_device, set_seed, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--output_root", default=None)
    parser.add_argument("--checkpoint", default=None, help="Defaults to <output_root>/<experiment>/best.pt")
    parser.add_argument("--zero_shot", action="store_true", help="Evaluate the pre-trained model as is.")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.set)
    if args.output_root:
        cfg["output_root"] = args.output_root
    set_seed(cfg["seed"])
    device = get_device()

    if args.zero_shot:
        cfg["experiment_name"] = f"{cfg['experiment_name']}_zeroshot"
        cfg["setting"] = "zero-shot"
        out_dir = experiment_dir(cfg)
        setup_logging(out_dir)
        corpus = build_corpus(cfg["data"], cfg["seed"])
        model = build_model(cfg["model"], train_captions(corpus)).to(device)
    else:
        out_dir = experiment_dir(cfg)
        setup_logging(out_dir)
        corpus = build_corpus(cfg["data"], cfg["seed"])
        checkpoint = Path(args.checkpoint) if args.checkpoint else out_dir / "best.pt"
        model = load_trained_model(cfg, corpus, checkpoint, device)

    run_test(cfg, corpus, model, device, out_dir, args.split)


if __name__ == "__main__":
    main()
