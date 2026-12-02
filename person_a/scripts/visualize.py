"""Qualitative text-to-image retrieval figure (for the report and the demo).

Examples:
    # free-text query on the test gallery
    python scripts/visualize.py --config configs/flickr8k_clip.yaml --query "a dog jumping into water"
    # use test caption #12 as the query; its ground-truth image gets a green frame
    python scripts/visualize.py --config configs/flickr8k_vsepp.yaml --caption_index 12
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from tbir.config import load_config  # noqa: E402
from tbir.data import build_corpus  # noqa: E402
from tbir.data.loaders import flatten_captions, load_image  # noqa: E402
from tbir.engine import encode_records  # noqa: E402
from tbir.experiment import experiment_dir, load_trained_model, train_captions  # noqa: E402
from tbir.models import build_model  # noqa: E402
from tbir.utils import autocast, get_device, setup_logging, to_device  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_root", default=None)
    parser.add_argument("--zero_shot", action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--query", help="Free-text query.")
    group.add_argument("--caption_index", type=int, help="Index of a test caption to use as query.")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--out", default=None, help="Output PNG path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.output_root:
        cfg["output_root"] = args.output_root
    setup_logging()
    device = get_device()
    out_dir = experiment_dir(cfg)
    corpus = build_corpus(cfg["data"], cfg["seed"])
    if args.zero_shot:
        model = build_model(cfg["model"], train_captions(corpus)).to(device)
    else:
        model = load_trained_model(cfg, corpus, out_dir / "best.pt", device)

    records = corpus.split("test")
    cache = out_dir / ("test_image_embs_zeroshot.pt" if args.zero_shot else "test_image_embs.pt")
    if cache.is_file():
        image_embs = torch.load(cache)
    else:
        image_embs, _, _ = encode_records(model, records, device, cfg["train"]["eval_batch_size"],
                                          cfg["train"]["num_workers"], cfg["train"]["amp"])
        torch.save(image_embs, cache)

    target = None
    if args.caption_index is not None:
        captions, cap2img = flatten_captions(records)
        query, target = captions[args.caption_index], int(cap2img[args.caption_index])
    else:
        query = args.query

    model.eval()
    with torch.no_grad(), autocast(device, cfg["train"]["amp"]):
        q = model.encode_text(to_device(model.tokenizer([query]), device)).float().cpu()
    scores = (image_embs @ q.t()).squeeze(1)
    top = torch.topk(scores, args.topk).indices.tolist()

    fig, axes = plt.subplots(1, args.topk, figsize=(3 * args.topk, 3.4))
    for rank, (ax, idx) in enumerate(zip(axes, top), start=1):
        ax.imshow(load_image(records[idx].image_path))
        ax.set_title(f"#{rank}  {scores[idx]:.3f}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        if idx == target:
            for spine in ax.spines.values():
                spine.set_edgecolor("limegreen")
                spine.set_linewidth(5)
    fig.suptitle(f'"{query}"  ({cfg["model"]["name"]}, {cfg["data"]["name"]})', fontsize=11)
    fig.tight_layout()
    out = Path(args.out) if args.out else out_dir / f"retrieval_{abs(hash(query)) % 10**6}.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
