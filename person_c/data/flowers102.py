"""Oxford-102 Flowers + Scott Reed captions preparation module."""

from __future__ import annotations

import random
from pathlib import Path

from data.base import RetrievalSample, save_manifest


def prepare_flowers102_from_archives(
    flowers_images_dir: str | Path,
    captions_root: str | Path,
    output_dir: str | Path,
    seed: int = 42,
) -> dict[str, Path]:
    """Prepare manifests from local Oxford-102 Flowers jpg/ directory and Reed's text_c10 directory."""
    img_root = Path(flowers_images_dir)
    caps_root = Path(captions_root)
    out = Path(output_dir)

    all_samples: list[RetrievalSample] = []
    for class_dir in sorted(caps_root.iterdir()):
        if not class_dir.is_dir():
            continue
        class_name = class_dir.name
        try:
            label = int(class_name.split("_")[-1]) - 1
        except ValueError:
            label = -1
        for cap_file in sorted(class_dir.glob("*.txt")):
            img_path = img_root / f"{cap_file.stem}.jpg"
            if not img_path.exists():
                continue
            captions = [
                c.strip()
                for c in cap_file.read_text(encoding="utf-8").splitlines()
                if c.strip()
            ]
            if not captions:
                continue
            all_samples.append(
                RetrievalSample(
                    image_path=str(img_path),
                    captions=captions,
                    label=label,
                    class_name=class_name,
                )
            )

    rng = random.Random(seed)
    rng.shuffle(all_samples)
    n = len(all_samples)
    n_test = max(1, int(0.15 * n))
    n_val = max(1, int(0.10 * n))
    test_samples = all_samples[:n_test]
    val_samples = all_samples[n_test : n_test + n_val]
    train_samples = all_samples[n_test + n_val :]

    manifests = {
        "train": out / "train.json",
        "val": out / "val.json",
        "test": out / "test.json",
    }
    save_manifest(train_samples, manifests["train"])
    save_manifest(val_samples, manifests["val"])
    save_manifest(test_samples, manifests["test"])
    print(
        f"Oxford-102 Flowers prepared: train={len(train_samples)}, "
        f"val={len(val_samples)}, test={len(test_samples)}"
    )
    return manifests
