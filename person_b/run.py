"""Entry point: train one model on one dataset and save its results.

Examples
--------
    python run.py --dataset rsicd  --model dual_encoder
    python run.py --dataset rsitmd --model siglip
    python run.py --dataset rsicd  --model siglip --debug    # quick smoke test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from config import Config
from data import RetrievalCorpus, find_dataset_root
from engine import Trainer, set_seed
from models import build_model
from prepare_csv import ensure_standard_layout


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Remote sensing image-text retrieval")
    p.add_argument("--dataset", choices=["rsicd", "rsitmd"], required=True)
    p.add_argument("--model", choices=["dual_encoder", "siglip"], required=True)
    p.add_argument("--data_root", default=None, help="dataset folder; auto-detected under /kaggle/input if omitted")
    p.add_argument("--output_dir", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no_amp", action="store_true", help="disable mixed precision")
    p.add_argument("--debug", action="store_true", help="tiny subset, 1 epoch, to check that everything runs")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config(dataset=args.dataset, model=args.model, data_root=args.data_root)
    for name in ("output_dir", "epochs", "batch_size", "lr", "num_workers", "seed"):
        value = getattr(args, name)
        if value is not None:
            setattr(cfg, name, value)
    if args.no_amp:
        cfg.amp = False
    if args.debug:
        cfg.limit_images = 256
        cfg.epochs = 1
    return cfg.resolve()


def main() -> None:
    cfg = build_config(parse_args())
    set_seed(cfg.seed)
    print(f"[run] {cfg.dataset} / {cfg.model}  epochs={cfg.epochs} lr={cfg.lr} batch={cfg.batch_size}")
    if torch.cuda.is_available():
        print(f"[run] GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[run] WARNING: no GPU found, this will be very slow")

    root = cfg.data_root or find_dataset_root(cfg.dataset)
    root = ensure_standard_layout(root, cfg.dataset)  # unpacks CSV-packed datasets (RSICD on Kaggle)
    corpus = RetrievalCorpus(root)
    bundle = build_model(cfg)
    trainer = Trainer(cfg, bundle, corpus)
    result = trainer.fit()
    result["config"] = cfg.to_dict()

    out_path = Path(cfg.output_dir) / "results" / f"{trainer.run_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(f"[run] results saved to {out_path}")


if __name__ == "__main__":
    main()
