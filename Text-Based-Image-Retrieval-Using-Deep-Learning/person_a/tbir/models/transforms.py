"""Image transforms shared by the models."""
from __future__ import annotations

from typing import Sequence

from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def build_transform(size: int, mean: Sequence[float], std: Sequence[float], train: bool) -> T.Compose:
    """Light augmentation for training; resize + center crop for evaluation.

    Horizontal flips are deliberately not used: captions often contain
    "left"/"right", which a flip would contradict.
    """
    if train:
        ops = [
            T.RandomResizedCrop(size, scale=(0.7, 1.0), interpolation=T.InterpolationMode.BICUBIC),
            T.ColorJitter(0.1, 0.1, 0.1),
        ]
    else:
        ops = [T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size)]
    return T.Compose(ops + [T.ToTensor(), T.Normalize(mean, std)])
