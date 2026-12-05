"""Fine-tune BLIP's image-text contrastive (ITC) branch on a fine-grained dataset.

The COCO retrieval checkpoint (``Salesforce/blip-itm-base-coco``) is fine-tuned with
a symmetric InfoNCE loss on (image, caption) pairs from the training split:

* image side: the last ``--train-vision-layers`` ViT blocks, the post-layernorm and
  ``vision_proj`` are trained; earlier ViT blocks stay frozen (memory on a T4 GPU);
* text side: the uni-modal text encoder and ``text_proj`` are trained;
* the cross-attention layers and the ITM head are not updated (they are not used by
  the ITC loss) and are re-used unchanged for ITM re-ranking at test time.

The best epoch is selected on validation rSum (ITC-only). The best weights are then
evaluated on the full test split with ITC-only and with ITC + ITM re-ranking,
exactly like the zero-shot baseline in ``scripts/eval_blip.py``.

Example (from the ``person_c`` folder):

    python -m scripts.train_blip --dataset cub200 --data-dir datasets/cub200
    python -m scripts.train_blip --dataset cub200 --data-dir datasets/cub200 \
        --epochs 1 --max-train-images 256 --max-eval-images 128      # smoke test
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.base import FineGrainedEvalCorpus, FineGrainedTrainDataset, load_manifest
from eval.metrics import compute_retrieval_metrics
from models.blip_retrieval import BlipITCRetriever
from scripts.eval_blip import evaluate_blip, write_result


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_trainable(model: nn.Module, train_vision_layers: int) -> list[nn.Parameter]:
    """Freeze everything, then unfreeze the parts used by the ITC loss."""
    model.requires_grad_(False)
    vision_layers = model.vision_model.encoder.layers
    n_train = len(vision_layers) if train_vision_layers < 0 else min(train_vision_layers, len(vision_layers))
    for layer in vision_layers[len(vision_layers) - n_train:]:
        layer.requires_grad_(True)
    model.vision_model.post_layernorm.requires_grad_(True)
    model.vision_proj.requires_grad_(True)
    model.text_encoder.requires_grad_(True)
    model.text_proj.requires_grad_(True)
    # cross-attention blocks only run in multimodal (ITM) mode -> keep them frozen
    for name, param in model.text_encoder.named_parameters():
        if "crossattention" in name:
            param.requires_grad_(False)
    return [p for p in model.parameters() if p.requires_grad]


def itc_embeddings(model: nn.Module, pixel_values: torch.Tensor, input_ids: torch.Tensor,
                   attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """L2-normalised ITC embeddings, computed the same way as BlipITCRetriever."""
    vision_out = model.vision_model(pixel_values=pixel_values)
    img = model.vision_proj(vision_out.last_hidden_state[:, 0, :])
    text_out = model.text_encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
    txt = model.text_proj(text_out.last_hidden_state[:, 0, :])
    return F.normalize(img.float(), dim=-1), F.normalize(txt.float(), dim=-1)


def info_nce(img: torch.Tensor, txt: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    logits = logit_scale.exp().clamp(max=100.0) * img @ txt.t()
    targets = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets))


def val_rsum(retriever: BlipITCRetriever, corpus: FineGrainedEvalCorpus) -> dict[str, float]:
    sim = retriever.compute_itc_similarity(corpus.image_paths, corpus.captions)
    return compute_retrieval_metrics(sim, corpus.caption_to_image_index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["cub200", "flowers102"])
    parser.add_argument("--data-dir", required=True, help="Directory with train/val/test.json")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default="checkpoints/blip", help="Where best.pt is saved")
    parser.add_argument("--model-name", default="Salesforce/blip-itm-base-coco")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--init-temperature", type=float, default=0.07)
    parser.add_argument("--train-vision-layers", type=int, default=4,
                        help="Number of last ViT blocks to train (-1 = all)")
    parser.add_argument("--top-k", type=int, default=16, help="Candidates re-ranked by ITM at test time")
    parser.add_argument("--max-eval-caps", type=int, default=1)
    parser.add_argument("--max-train-images", type=int, default=None, help="Smoke tests only")
    parser.add_argument("--max-eval-images", type=int, default=None, help="Smoke tests only")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-save-checkpoint", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    train_samples = load_manifest(data_dir / "train.json")[: args.max_train_images]
    val_samples = load_manifest(data_dir / "val.json")[: args.max_eval_images]
    test_samples = load_manifest(data_dir / "test.json")[: args.max_eval_images]
    print(f"[data] train={len(train_samples)} val={len(val_samples)} test={len(test_samples)} images")

    retriever = BlipITCRetriever(model_name=args.model_name)
    model, processor, device = retriever.model, retriever.processor, retriever.device
    trainable = configure_trainable(model, args.train_vision_layers)
    logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / args.init_temperature), device=device))
    n_trainable = sum(p.numel() for p in trainable)
    print(f"[model] {args.model_name}: {n_trainable / 1e6:.1f}M trainable parameters")

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return processor(images=[b["image"] for b in batch], text=[b["caption"] for b in batch],
                         padding=True, truncation=True, max_length=64, return_tensors="pt")

    train_loader = DataLoader(
        FineGrainedTrainDataset(train_samples, image_transform=None, seed=args.seed),
        batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers,
        pin_memory=device == "cuda", collate_fn=collate,
    )
    val_corpus = FineGrainedEvalCorpus(val_samples, max_captions_per_image=args.max_eval_caps)

    optimizer = torch.optim.AdamW(
        [{"params": trainable, "weight_decay": args.weight_decay},
         {"params": [logit_scale], "weight_decay": 0.0}], lr=args.lr)
    total_steps = max(1, args.epochs * len(train_loader))
    warmup = int(args.warmup_ratio * total_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / max(1, warmup) if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    zero_shot_val = val_rsum(retriever, val_corpus)
    print(f"[val] epoch 0 (zero-shot) rsum={zero_shot_val['rsum']:.2f}")
    history = [{"epoch": 0, "train_loss": None, **zero_shot_val}]
    # REVIEWED_TRAINED_SELECTION: epoch 0 stays in history, not fine-tuned candidates.
    best_rsum, best_epoch = float("-inf"), -1
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, start = 0.0, time.time()
        for batch in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}"):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                img, txt = itc_embeddings(model, batch["pixel_values"], batch["input_ids"],
                                          batch["attention_mask"])
            loss = info_nce(img, txt, logit_scale)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()

        val = val_rsum(retriever, val_corpus)
        avg_loss = running / max(1, len(train_loader))
        history.append({"epoch": epoch, "train_loss": avg_loss, **val})
        print(f"[val] epoch {epoch} loss={avg_loss:.4f} rsum={val['rsum']:.2f} "
              f"(i2t R@1={val['i2t_r1']:.1f}, t2i R@1={val['t2i_r1']:.1f}) {time.time() - start:.0f}s")
        if val["rsum"] > best_rsum:
            best_rsum, best_epoch = val["rsum"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if not args.no_save_checkpoint:
                checkpoint_path = Path(args.output_dir) / args.dataset / "best.pt"
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = checkpoint_path.with_suffix(".pt.tmp")
                torch.save(best_state, temp_path)
                temp_path.replace(checkpoint_path)


    print(f"[train] best epoch {best_epoch} (val rsum {best_rsum:.2f})")
    if best_state is None:
        raise RuntimeError("No valid trained checkpoint; check losses and validation")
    model.load_state_dict(best_state)
    if not args.no_save_checkpoint:
        ckpt = Path(args.output_dir) / args.dataset / "best.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, ckpt)
        print(f"[train] saved {ckpt}")

    test_corpus = FineGrainedEvalCorpus(test_samples, max_captions_per_image=args.max_eval_caps)
    itc_metrics, itm_metrics = evaluate_blip(retriever, test_corpus, top_k=args.top_k)
    extra = {"best_epoch": best_epoch, "history": history,
             "config": {k: v for k, v in vars(args).items()}}
    write_result(args.results_dir, args.dataset, "blip_ft_itc", "BLIP fine-tuned (ITC-only)",
                 itc_metrics, test_corpus, extra)
    write_result(args.results_dir, args.dataset, "blip_ft_itc_itm", f"BLIP fine-tuned (ITC + ITM@{args.top_k})",
                 itm_metrics, test_corpus, extra)


if __name__ == "__main__":
    main()
