"""Train and evaluate ConvNeXt + BERT Dual-Encoder on fine-grained datasets."""

from __future__ import annotations
import os
import sys
import random
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from data.base import FineGrainedEvalCorpus, FineGrainedTrainDataset, load_manifest
from eval.metrics import compute_retrieval_metrics
from models.dual_encoder import ConvNeXtBertDualEncoder, build_tokenizer


def build_transforms(image_size: int = 224, is_train: bool = True) -> transforms.Compose:
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


@torch.no_grad()
def evaluate_dual_encoder(
    model: ConvNeXtBertDualEncoder,
    tokenizer,
    corpus: FineGrainedEvalCorpus,
    eval_transform: transforms.Compose,
    device: str,
    batch_size: int = 64,
) -> dict[str, float]:
    """Compute similarity matrix and retrieval metrics for an eval corpus."""
    model.eval()

    img_embeds: list[torch.Tensor] = []
    for start in range(0, len(corpus.image_paths), batch_size):
        paths = corpus.image_paths[start : start + batch_size]
        imgs = torch.stack([eval_transform(Image.open(p).convert("RGB")) for p in paths]).to(device)
        img_embeds.append(model.encode_image(imgs).cpu())
    all_img = torch.cat(img_embeds, dim=0)

    txt_embeds: list[torch.Tensor] = []
    for start in range(0, len(corpus.captions), batch_size):
        caps = corpus.captions[start : start + batch_size]
        tok = tokenizer(
            caps, padding=True, truncation=True, max_length=64, return_tensors="pt"
        ).to(device)
        txt_embeds.append(model.encode_text(tok["input_ids"], tok["attention_mask"]).cpu())
    all_txt = torch.cat(txt_embeds, dim=0)

    sim = (all_img @ all_txt.t()).numpy()
    return compute_retrieval_metrics(sim, corpus.caption_to_image_index)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="cub200", choices=["cub200"])
    parser.add_argument("--data-dir", default="datasets/cub200")
    parser.add_argument("--output-dir", default="checkpoints/cub_rescue")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--vision-model", default="convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--text-model", default="bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-eval-caps", type=int, default=1)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "GPU required"
    assert not (Path(args.output_dir) / args.dataset / "best.pt").exists(), "Existing rescue checkpoint: do not rerun/overwrite this experiment."
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    device = "cuda"
    data_dir = Path(args.data_dir)
    train_samples = load_manifest(data_dir / "train.json")
    val_samples = load_manifest(data_dir / "val.json")
    test_samples = load_manifest(data_dir / "test.json")

    assert [len(train_samples), len(val_samples), len(test_samples)] == [5395, 599, 5794], "Unexpected split sizes"
    train_tf = build_transforms(is_train=True)
    eval_tf = build_transforms(is_train=False)

    train_ds = FineGrainedTrainDataset(train_samples, image_transform=train_tf)
    val_corpus = FineGrainedEvalCorpus(val_samples, max_captions_per_image=args.max_eval_caps)
    test_corpus = FineGrainedEvalCorpus(test_samples, max_captions_per_image=args.max_eval_caps)

    tokenizer = build_tokenizer(args.text_model)
    model = ConvNeXtBertDualEncoder(
        vision_model_name=args.vision_model,
        text_model_name=args.text_model,
    ).to(device)

    def _collate(batch):
        images = torch.stack([b["image"] for b in batch])
        captions = [b["caption"] for b in batch]
        tok = tokenizer(
            captions, padding=True, truncation=True, max_length=64, return_tensors="pt"
        )
        return images, tok["input_ids"], tok["attention_mask"]

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
        collate_fn=_collate,
        drop_last=True,
    )

    backbone = list(model.vision_encoder.parameters()) + list(model.text_encoder.parameters())
    heads = list(model.vision_proj.parameters()) + list(model.text_proj.parameters()) + [model.logit_scale]
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": 1e-5},
        {"params": heads, "lr": 1e-3},
    ], weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    ckpt_dir = Path(args.output_dir) / args.dataset
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "best.pt"
    best_rsum, best_epoch, history = -1.0, 0, []

    for epoch in range(1, args.epochs + 1):
        model.train()
        for param in backbone:
            param.requires_grad_(epoch > 1)
        if epoch == 1:
            model.vision_encoder.eval(); model.text_encoder.eval()
        optimizer.param_groups[0]["lr"] = 1e-5
        optimizer.param_groups[1]["lr"] = 1e-3 if epoch == 1 else 1e-4
        print(f"STAGE: epoch={epoch}, backbone_trainable={epoch > 1}", flush=True)
        total_loss = 0.0
        for images, input_ids, attention_mask in tqdm(
            train_loader, desc=f"Epoch {epoch}/{args.epochs}"
        ):
            images = images.to(device, non_blocking=True)
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                out = model(images, input_ids, attention_mask)
                loss = out["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss; stopping to preserve GPU quota")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            # Fixed per-stage learning rates; no per-step scheduler.
            total_loss += float(loss.item())

        val_metrics = evaluate_dual_encoder(model, tokenizer, val_corpus, eval_tf, device)
        avg_loss = total_loss / max(1, len(train_loader))
        print(
            f"Epoch {epoch}: loss={avg_loss:.4f} | "
            f"val I2T R@1={val_metrics['i2t_r1']:.2f} T2I R@1={val_metrics['t2i_r1']:.2f} "
            f"rsum={val_metrics['rsum']:.2f}"
        )
        history.append({"epoch": epoch, "train_loss": avg_loss, **val_metrics})
        (ckpt_dir / "history.json").write_text(json.dumps(history, indent=2))
        if val_metrics["rsum"] > best_rsum:
            best_rsum, best_epoch = val_metrics["rsum"], epoch
            temporary = best_ckpt.with_suffix(".pt.tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(best_ckpt)
        # A heuristic quota-saving guard, based only on validation (chance rSum ~5.34).
        if epoch == 2 and best_rsum < 10:
            raise RuntimeError("LEARNING_CHECK_FAILED: validation remains close to chance; stopped after two epochs. Do not run again unchanged.")

    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    test_metrics = evaluate_dual_encoder(model, tokenizer, test_corpus, eval_tf, device)
    print("Test metrics:", json.dumps(test_metrics, indent=2))

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = results_dir / f"{args.dataset}_convnext_bert.json"
    payload = {
        "person": "Person C",
        "domain": "Fine-grained",
        "dataset": args.dataset,
        "model": "ConvNeXt + BERT Dual-Encoder",
        "n_images": len(test_corpus.image_paths),
        "n_captions": len(test_corpus.captions),
        "metrics": test_metrics,
        "best_epoch": best_epoch,
        "history": history,
        "config": {**vars(args), "seed": 42, "warmup_epochs": 1,
                   "encoder_lr": 1e-5, "head_warmup_lr": 1e-3,
                   "head_finetune_lr": 1e-4, "grad_clip": 1.0,
                   "schedule": "fixed_per_stage", "validation_guard_rsum": 10},
    }
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved results to {out_file}")
    print("CUB_RESCUE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
