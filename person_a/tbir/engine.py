"""Training loop, embedding extraction and evaluation."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data.base import ImageRecord
from .data.loaders import ImageDataset, flatten_captions
from .metrics import retrieval_metrics
from .models.base import BaseRetrievalModel
from .utils import autocast, get_logger, save_json, to_device


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
@torch.no_grad()
def encode_records(
    model: BaseRetrievalModel,
    records: Sequence[ImageRecord],
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 2,
    amp: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Embed every image and every caption of a split (returned on CPU)."""
    model.eval()
    loader = DataLoader(
        ImageDataset(records, model.image_transform(train=False)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    image_embs: List[torch.Tensor] = []
    for images, _ in tqdm(loader, desc="encode images", leave=False):
        with autocast(device, amp):
            image_embs.append(model.encode_image(images.to(device, non_blocking=True)).float().cpu())

    captions, cap2img = flatten_captions(records)
    text_embs: List[torch.Tensor] = []
    for start in tqdm(range(0, len(captions), batch_size), desc="encode texts", leave=False):
        inputs = to_device(model.tokenizer(captions[start : start + batch_size]), device)
        with autocast(device, amp):
            text_embs.append(model.encode_text(inputs).float().cpu())
    return torch.cat(image_embs), torch.cat(text_embs), cap2img


def evaluate_model(
    model: BaseRetrievalModel,
    records: Sequence[ImageRecord],
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 2,
    amp: bool = True,
) -> Dict[str, float]:
    image_embs, text_embs, cap2img = encode_records(model, records, device, batch_size, num_workers, amp)
    sim = (image_embs @ text_embs.t()).numpy()
    return retrieval_metrics(sim, cap2img)


def format_metrics(m: Dict[str, float]) -> str:
    return (
        f"t2i R@1/5/10 {m['t2i_R@1']:.1f}/{m['t2i_R@5']:.1f}/{m['t2i_R@10']:.1f} | "
        f"i2t R@1/5/10 {m['i2t_R@1']:.1f}/{m['i2t_R@5']:.1f}/{m['i2t_R@10']:.1f} | "
        f"rSum {m['rsum']:.1f}"
    )


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def warmup_cosine(total_steps: int, warmup_steps: int):
    def schedule(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return schedule


class Trainer:
    """Epoch-based trainer with AMP, warmup+cosine LR, checkpoint/resume.

    Model selection uses validation rSum; `best.pt` holds the best weights and
    `last.pt` the full training state for resuming after a Colab disconnect.
    """

    def __init__(
        self,
        model: BaseRetrievalModel,
        loss_fn: torch.nn.Module,
        train_loader: DataLoader,
        val_records: Sequence[ImageRecord],
        cfg: Dict[str, Any],
        out_dir: Path,
        device: torch.device,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.val_records = val_records
        self.cfg = cfg
        self.tcfg = cfg["train"]
        self.out_dir = out_dir
        self.device = device
        self.logger = get_logger()
        self.use_amp = bool(self.tcfg["amp"]) and device.type == "cuda"

        self.optimizer = torch.optim.AdamW(
            model.param_groups(self.tcfg["lr"]), lr=self.tcfg["lr"], weight_decay=self.tcfg["weight_decay"]
        )
        total_steps = self.tcfg["epochs"] * len(train_loader)
        warmup_steps = int(self.tcfg["warmup_ratio"] * total_steps)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, warmup_cosine(total_steps, warmup_steps)
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.trainable = [p for p in model.parameters() if p.requires_grad]
        self.start_epoch = 0
        self.best_rsum = -1.0
        self.history: List[Dict[str, Any]] = []

    # ------------------------------------------------------------ public
    def fit(self) -> Dict[str, Any]:
        if self.tcfg.get("resume", True):
            self._maybe_resume()
        for epoch in range(self.start_epoch, self.tcfg["epochs"]):
            start = time.time()
            if hasattr(self.loss_fn, "set_epoch"):
                self.loss_fn.set_epoch(epoch)
            train_loss = self._train_one_epoch(epoch)
            val = evaluate_model(
                self.model, self.val_records, self.device,
                self.tcfg["eval_batch_size"], self.tcfg["num_workers"], self.use_amp,
            )
            elapsed = time.time() - start
            self.history.append({"epoch": epoch + 1, "train_loss": train_loss, "time_s": elapsed, **val})
            self.logger.info("epoch %d | loss %.4f | %.0fs | val %s", epoch + 1, train_loss, elapsed, format_metrics(val))
            if val["rsum"] > self.best_rsum:
                self.best_rsum = val["rsum"]
                self._save_best(epoch + 1, val)
                self.logger.info("new best model (val rSum %.2f)", self.best_rsum)
            if self.tcfg.get("save_last", True):
                self._save_last(epoch + 1)
            save_json(self.history, self.out_dir / "history.json")
        return {"best_val_rsum": self.best_rsum, "history": self.history}

    # ---------------------------------------------------------- internals
    def _train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        running, steps = 0.0, 0
        progress = tqdm(self.train_loader, desc=f"epoch {epoch + 1}/{self.tcfg['epochs']}", leave=False)
        for images, text_inputs, image_idx in progress:
            images = images.to(self.device, non_blocking=True)
            text_inputs = to_device(text_inputs, self.device)
            image_idx = image_idx.to(self.device)

            with autocast(self.device, self.use_amp):
                img_emb, txt_emb = self.model(images, text_inputs)
            loss = self.loss_fn(img_emb, txt_emb, image_idx, self.model.logit_scale())

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            if self.tcfg.get("grad_clip"):
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.trainable, self.tcfg["grad_clip"])
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            running += loss.item()
            steps += 1
            progress.set_postfix(loss=f"{running / steps:.4f}")
        return running / max(1, steps)

    def _save_best(self, epoch: int, val: Dict[str, float]) -> None:
        torch.save(
            {
                "model": self.model.state_dict(),
                "build_state": self.model.build_state(),
                "config": self.cfg,
                "epoch": epoch,
                "val_metrics": val,
            },
            self.out_dir / "best.pt",
        )

    def _save_last(self, epoch: int) -> None:
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict(),
                "epoch": epoch,
                "best_rsum": self.best_rsum,
                "history": self.history,
            },
            self.out_dir / "last.pt",
        )

    def _maybe_resume(self) -> None:
        path = self.out_dir / "last.pt"
        if not path.is_file():
            return
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.start_epoch = state["epoch"]
        self.best_rsum = state["best_rsum"]
        self.history = state["history"]
        self.logger.info("resumed from %s at epoch %d", path, self.start_epoch)


def load_checkpoint(path: Path, device: torch.device, model_builder) -> Tuple[BaseRetrievalModel, Dict[str, Any]]:
    """Rebuild a model from `best.pt`. `model_builder(build_state)` creates it."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = model_builder(state.get("build_state"))
    model.load_state_dict(state["model"])
    return model.to(device), state
