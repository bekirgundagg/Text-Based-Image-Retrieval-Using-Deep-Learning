"""Glue used by the command-line scripts: build everything from a config."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from .data import CaptionCorpus, build_corpus
from .engine import evaluate_model, format_metrics, load_checkpoint
from .models import BaseRetrievalModel, build_model
from .utils import count_parameters, get_logger, save_json


def experiment_dir(cfg: Dict[str, Any], suffix: str = "") -> Path:
    path = Path(cfg["output_root"]) / f"{cfg['experiment_name']}{suffix}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def train_captions(corpus: CaptionCorpus):
    return [c for record in corpus.split("train") for c in record.captions]


def load_trained_model(cfg: Dict[str, Any], corpus: CaptionCorpus, checkpoint: Path,
                       device: torch.device) -> BaseRetrievalModel:
    captions = train_captions(corpus)
    model, _ = load_checkpoint(
        checkpoint, device, lambda state: build_model(cfg["model"], captions, state)
    )
    return model


def run_test(
    cfg: Dict[str, Any],
    corpus: CaptionCorpus,
    model: BaseRetrievalModel,
    device: torch.device,
    out_dir: Path,
    split: str = "test",
    note: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluate on a split and write `<split>_metrics.json` for the results table."""
    logger = get_logger()
    tcfg = cfg["train"]
    metrics = evaluate_model(
        model, corpus.split(split), device, tcfg["eval_batch_size"], tcfg["num_workers"], tcfg["amp"]
    )
    logger.info("%s %s: %s", cfg["experiment_name"], split, format_metrics(metrics))
    save_json(
        {
            "experiment": cfg["experiment_name"],
            "dataset": cfg["data"]["name"],
            "model": cfg["model"]["name"],
            "setting": note or cfg.get("setting", ""),
            "split": split,
            "split_source": corpus.split_source,
            "num_images": len(corpus.split(split)),
            "parameters": count_parameters(model),
            "metrics": metrics,
        },
        out_dir / f"{split}_metrics.json",
    )
    return metrics


def build_for_training(cfg: Dict[str, Any]) -> Tuple[CaptionCorpus, BaseRetrievalModel]:
    corpus = build_corpus(cfg["data"], cfg["seed"])
    model = build_model(cfg["model"], train_captions(corpus))
    return corpus, model
