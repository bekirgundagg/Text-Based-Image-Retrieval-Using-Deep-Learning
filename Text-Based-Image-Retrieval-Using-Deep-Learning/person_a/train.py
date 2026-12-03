"""Train a retrieval model from a YAML config, then evaluate it on the test split.

Example:
    python train.py --config configs/flickr8k_clip.yaml
    python train.py --config configs/flickr8k_vsepp.yaml --set train.epochs=2 data.max_images=200
"""
from __future__ import annotations

import argparse
import os

from torch.utils.data import DataLoader

from tbir.config import load_config, save_config
from tbir.data.loaders import TrainCollator, TrainPairDataset
from tbir.engine import Trainer
from tbir.experiment import build_for_training, experiment_dir, load_trained_model, run_test
from tbir.losses import build_loss
from tbir.utils import count_parameters, get_device, set_seed, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to a YAML config.")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Override config values.")
    parser.add_argument("--output_root", default=None, help="Where runs are stored (e.g. a Drive folder).")
    parser.add_argument("--skip_test", action="store_true", help="Do not evaluate on the test split.")
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # tokenizers + DataLoader workers
    args = parse_args()
    cfg = load_config(args.config, args.set)
    if args.output_root:
        cfg["output_root"] = args.output_root
    out_dir = experiment_dir(cfg)
    logger = setup_logging(out_dir)
    save_config(cfg, out_dir / "config.yaml")
    set_seed(cfg["seed"])
    device = get_device()
    logger.info("experiment %s on %s", cfg["experiment_name"], device)

    corpus, model = build_for_training(cfg)
    model = model.to(device)
    logger.info("split source: %s | parameters: %s", corpus.split_source, count_parameters(model))

    tcfg = cfg["train"]
    train_set = TrainPairDataset(
        corpus.split("train"), model.image_transform(train=True), cfg["data"]["sample_mode"]
    )
    train_loader = DataLoader(
        train_set,
        batch_size=tcfg["batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=tcfg["num_workers"],
        pin_memory=device.type == "cuda",
        persistent_workers=tcfg["num_workers"] > 0,
        collate_fn=TrainCollator(model.tokenizer),
    )
    trainer = Trainer(model, build_loss(cfg["loss"]), train_loader, corpus.split("val"), cfg, out_dir, device)
    summary = trainer.fit()
    logger.info("best val rSum: %.2f", summary["best_val_rsum"])

    if not args.skip_test:
        best_model = load_trained_model(cfg, corpus, out_dir / "best.pt", device)
        run_test(cfg, corpus, best_model, device, out_dir, "test")


if __name__ == "__main__":
    main()
