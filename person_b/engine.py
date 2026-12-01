"""Training and evaluation loop."""
from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup

from config import Config
from data import RetrievalCorpus, build_transforms, make_eval_loaders, make_train_loader
from metrics import compute_retrieval_metrics
from models import ModelBundle


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Trainer:
    """Trains one model on one dataset, selecting the epoch by validation mean recall."""

    def __init__(self, cfg: Config, bundle: ModelBundle, corpus: RetrievalCorpus):
        self.cfg = cfg
        self.bundle = bundle
        self.corpus = corpus
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = cfg.amp and self.device.type == "cuda"
        self.model = bundle.model.to(self.device)

        suffix = "_debug" if cfg.limit_images else ""
        self.run_name = f"{cfg.dataset}_{cfg.model}{suffix}"
        self.ckpt_path = Path(cfg.output_dir) / "checkpoints" / f"{self.run_name}.pt"
        self.ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        self._samples: Dict[str, list] = {}
        self._eval_loaders: Dict[str, tuple] = {}

    # ---- data ------------------------------------------------------------- #
    def _split(self, split: str):
        if split not in self._samples:
            self._samples[split] = self.corpus.samples(split, limit=self.cfg.limit_images)
        return self._samples[split]

    def _transform(self, train: bool):
        b = self.bundle
        return build_transforms(train, b.image_size, b.image_mean, b.image_std)

    def _train_loader(self):
        return make_train_loader(
            self._split("train"), self._transform(True), self.bundle.tokenizer,
            self.cfg.batch_size, self.cfg.max_text_len, self.bundle.text_padding, self.cfg.num_workers,
        )

    def _eval_loader(self, split: str):
        if split not in self._eval_loaders:
            self._eval_loaders[split] = make_eval_loaders(
                self._split(split), self._transform(False), self.bundle.tokenizer,
                self.cfg.batch_size, self.cfg.max_text_len, self.bundle.text_padding, self.cfg.num_workers,
            )
        return self._eval_loaders[split]

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp)

    # ---- evaluation ------------------------------------------------------- #
    @torch.no_grad()
    def evaluate(self, split: str) -> Dict[str, float]:
        self.model.eval()
        image_loader, text_loader, text_to_image = self._eval_loader(split)

        image_emb: List[torch.Tensor] = []
        for images in tqdm(image_loader, desc=f"encode {split} images", leave=False):
            with self._autocast():
                image_emb.append(self.model.encode_image(images.to(self.device, non_blocking=True)).float())

        text_emb: List[torch.Tensor] = []
        for tokens in tqdm(text_loader, desc=f"encode {split} texts", leave=False):
            tokens = {k: v.to(self.device) for k, v in tokens.items()}
            with self._autocast():
                text_emb.append(self.model.encode_text(tokens).float())

        sim = torch.cat(image_emb) @ torch.cat(text_emb).t()
        return compute_retrieval_metrics(sim, text_to_image)

    # ---- training --------------------------------------------------------- #
    def fit(self) -> dict:
        cfg = self.cfg
        train_loader = self._train_loader()
        optimizer = torch.optim.AdamW(self.model.parameter_groups(cfg.lr, cfg.lr_head, cfg.weight_decay))
        total_steps = len(train_loader) * cfg.epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total_steps), total_steps)
        scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        history, best_score, best_epoch = [], -1.0, 0
        start = time.time()

        for epoch in range(1, cfg.epochs + 1):
            self.model.train()
            running, steps = 0.0, 0
            for images, tokens in tqdm(train_loader, desc=f"epoch {epoch}/{cfg.epochs}", leave=False):
                images = images.to(self.device, non_blocking=True)
                tokens = {k: v.to(self.device) for k, v in tokens.items()}

                optimizer.zero_grad(set_to_none=True)
                with self._autocast():
                    loss = self.model.compute_loss(images, tokens)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                running += loss.item()
                steps += 1

            val = self.evaluate("val")
            record = {"epoch": epoch, "train_loss": running / max(steps, 1), **{f"val_{k}": v for k, v in val.items()}}
            history.append(record)
            print(f"[{self.run_name}] epoch {epoch:02d}  loss={record['train_loss']:.4f}  "
                  f"val mean recall={val['mean_recall']:.2f}  "
                  f"(i2t R@1={val['i2t_r1']:.1f}, t2i R@1={val['t2i_r1']:.1f})")

            if val["mean_recall"] > best_score:
                best_score, best_epoch = val["mean_recall"], epoch
                torch.save(self.model.state_dict(), self.ckpt_path)

        train_seconds = time.time() - start
        self.model.load_state_dict(torch.load(self.ckpt_path, map_location=self.device))
        val_metrics = self.evaluate("val")
        test_metrics = self.evaluate("test")
        print(f"[{self.run_name}] best epoch={best_epoch}  TEST mean recall={test_metrics['mean_recall']:.2f}")

        return {
            "run": self.run_name,
            "best_epoch": best_epoch,
            "train_seconds": round(train_seconds, 1),
            "val": val_metrics,
            "test": test_metrics,
            "history": history,
        }
