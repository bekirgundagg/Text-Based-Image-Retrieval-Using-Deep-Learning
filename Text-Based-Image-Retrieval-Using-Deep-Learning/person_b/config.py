"""Experiment configuration shared by every script."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Optional

# Per-model defaults. Any value can be overridden from the command line.
MODEL_DEFAULTS = {
    "dual_encoder": {"epochs": 25, "lr": 5e-5},
    "siglip": {"epochs": 10, "lr": 1e-5},
}

_DEFAULT_OUTPUT = "/kaggle/working/outputs" if os.path.isdir("/kaggle/working") else "outputs"


@dataclass
class Config:
    dataset: str = "rsicd"                 # rsicd | rsitmd
    model: str = "dual_encoder"            # dual_encoder | siglip
    data_root: Optional[str] = None        # auto-detected under /kaggle/input when None
    output_dir: str = _DEFAULT_OUTPUT

    epochs: Optional[int] = None           # None -> MODEL_DEFAULTS
    lr: Optional[float] = None             # lr of the pretrained encoders; None -> MODEL_DEFAULTS
    lr_head: float = 1e-3                  # lr of projection heads / temperature (dual_encoder only)
    batch_size: int = 64
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0

    max_text_len: int = 64
    embed_dim: int = 512                   # dual_encoder shared embedding size
    text_model: str = "distilbert-base-uncased"
    siglip_model: str = "google/siglip-base-patch16-224"

    num_workers: int = 4
    amp: bool = True
    seed: int = 42
    limit_images: Optional[int] = None     # use only N images per split (smoke test)

    def resolve(self) -> "Config":
        """Fill in unset values from the per-model defaults."""
        if self.model not in MODEL_DEFAULTS:
            raise ValueError(f"Unknown model '{self.model}'. Choose from {list(MODEL_DEFAULTS)}.")
        defaults = MODEL_DEFAULTS[self.model]
        if self.epochs is None:
            self.epochs = defaults["epochs"]
        if self.lr is None:
            self.lr = defaults["lr"]
        return self

    def to_dict(self) -> dict:
        return asdict(self)
