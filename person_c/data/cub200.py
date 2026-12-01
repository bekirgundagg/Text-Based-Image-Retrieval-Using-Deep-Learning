"""CUB-200-2011 + Scott Reed captions preparation script/module."""

from __future__ import annotations

import os
import random
import tarfile
import urllib.request
from pathlib import Path

from data.base import RetrievalSample, save_manifest

# Standard CaltechDATA / HuggingFace mirrors for CUB-200-2011
CUB_IMAGES_URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz"
# Scott Reed CVPR 2016 CUB captions mirror (text_c10)
CUB_CAPTIONS_HF_DATASET = "lixin4ever/CUB-200-2011-with-captions"


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    print(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)


def prepare_cub200_from_hf(output_dir: str | Path, seed: int = 42) -> dict[str, Path]:
    """Prepare CUB-200-2011 with Reed captions via HuggingFace `datasets` if available,
    falling back to standard archive + caption text files.

    Saves images locally and writes train/val/test manifests.
    """
    from datasets import load_dataset

    out = Path(output_dir)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Try well-known HF dataset with CUB + Reed captions first
    ds = load_dataset("alkzar90/CC6204-Hackaton-Cub-Dataset")

    def _export_split(split_name: str, hf_split: str) -> list[RetrievalSample]:
        samples: list[RetrievalSample] = []
        for idx, row in enumerate(ds[hf_split]):
            img = row["image"].convert("RGB")
            img_path = img_dir / f"{split_name}_{idx:05d}.jpg"
            if not img_path.exists():
                img.save(img_path, format="JPEG", quality=95)
            raw_caps = row.get("description") or row.get("captions") or row.get("text")
            if isinstance(raw_caps, str):
                captions = [line.strip() for line in raw_caps.splitlines() if line.strip()]
            else:
                captions = [str(c).strip() for c in raw_caps if str(c).strip()]
            label = int(row.get("label", -1))
            samples.append(
                RetrievalSample(
                    image_path=str(img_path),
                    captions=captions,
                    label=label,
                    class_name=str(label),
                )
            )
        return samples

    train_all = _export_split("train", "train")
    rng = random.Random(seed)
    rng.shuffle(train_all)
    val_count = max(1, int(0.1 * len(train_all)))
    val_samples = train_all[:val_count]
    train_samples = train_all[val_count:]
    test_samples = _export_split("test", "test")

    manifests = {
        "train": out / "train.json",
        "val": out / "val.json",
        "test": out / "test.json",
    }
    save_manifest(train_samples, manifests["train"])
    save_manifest(val_samples, manifests["val"])
    save_manifest(test_samples, manifests["test"])
    print(
        f"CUB-200 prepared: train={len(train_samples)}, "
        f"val={len(val_samples)}, test={len(test_samples)}"
    )
    return manifests


def prepare_cub200_from_archives(
    cub_root: str | Path,
    captions_root: str | Path,
    output_dir: str | Path,
    seed: int = 42,
) -> dict[str, Path]:
    """Prepare manifests from local CUB_200_2011 directory and Reed's text_c10 directory."""
    cub = Path(cub_root)
    caps_dir = Path(captions_root)
    out = Path(output_dir)

    images_txt = (cub / "images.txt").read_text(encoding="utf-8").splitlines()
    split_txt = (cub / "train_test_split.txt").read_text(encoding="utf-8").splitlines()
    labels_txt = (cub / "image_class_labels.txt").read_text(encoding="utf-8").splitlines()

    id_to_rel = dict(line.split(maxsplit=1) for line in images_txt)
    id_to_train = {k: int(v) for k, v in (line.split() for line in split_txt)}
    id_to_label = {k: int(v) - 1 for k, v in (line.split() for line in labels_txt)}

    train_all: list[RetrievalSample] = []
    test_samples: list[RetrievalSample] = []

    for img_id, rel_path in id_to_rel.items():
        img_path = cub / "images" / rel_path
        cap_file = caps_dir / Path(rel_path).with_suffix(".txt")
        if not img_path.exists() or not cap_file.exists():
            continue
        captions = [c.strip() for c in cap_file.read_text(encoding="utf-8").splitlines() if c.strip()]
        if not captions:
            continue
        class_name = Path(rel_path).parent.name
        sample = RetrievalSample(
            image_path=str(img_path),
            captions=captions,
            label=id_to_label[img_id],
            class_name=class_name,
        )
        if id_to_train[img_id] == 1:
            train_all.append(sample)
        else:
            test_samples.append(sample)

    rng = random.Random(seed)
    rng.shuffle(train_all)
    val_count = max(1, int(0.1 * len(train_all)))
    val_samples = train_all[:val_count]
    train_samples = train_all[val_count:]

    manifests = {
        "train": out / "train.json",
        "val": out / "val.json",
        "test": out / "test.json",
    }
    save_manifest(train_samples, manifests["train"])
    save_manifest(val_samples, manifests["val"])
    save_manifest(test_samples, manifests["test"])
    return manifests
