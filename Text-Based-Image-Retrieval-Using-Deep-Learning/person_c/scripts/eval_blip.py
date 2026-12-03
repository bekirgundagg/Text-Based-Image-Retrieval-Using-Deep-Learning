"""Evaluate pre-trained BLIP (zero-shot) on a fine-grained test split.

Two settings are reported:

* ITC-only: cosine similarity of the image and text projections;
* ITC + ITM@K: the top-K ITC candidates of every query are re-scored by BLIP's
  image-text matching (ITM) head.

The fine-tuned model (``scripts/train_blip.py``) is evaluated with the same
functions, so both use the same test gallery.

Example (from the ``person_c`` folder):

    python -m scripts.eval_blip --dataset cub200 --data-dir datasets/cub200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from data.base import FineGrainedEvalCorpus, load_manifest
from eval.metrics import compute_retrieval_metrics
from models.blip_retrieval import BlipITCRetriever

RECALL_KEYS = ("r1", "r5", "r10", "medr", "meanr")


def evaluate_blip(
    retriever: BlipITCRetriever, corpus: FineGrainedEvalCorpus, top_k: int = 16
) -> tuple[dict[str, float], dict[str, float]]:
    """Return (ITC-only metrics, ITC + ITM re-ranking metrics) on a corpus."""
    pixel_values = retriever._preprocess_images(corpus.image_paths)
    itc_sim = retriever.compute_itc_similarity(
        corpus.image_paths, corpus.captions, pixel_values_cache=pixel_values
    )
    itc_metrics = compute_retrieval_metrics(itc_sim, corpus.caption_to_image_index)
    print("BLIP ITC-only:", json.dumps(itc_metrics, indent=2))

    i2t_scores, t2i_scores = retriever.rerank_with_itm(
        corpus.image_paths, corpus.captions, itc_sim, top_k=top_k,
        pixel_values_cache=pixel_values,
    )
    i2t_part = compute_retrieval_metrics(i2t_scores, corpus.caption_to_image_index)
    t2i_part = compute_retrieval_metrics(t2i_scores, corpus.caption_to_image_index)
    itm_metrics = {f"i2t_{k}": i2t_part[f"i2t_{k}"] for k in RECALL_KEYS}
    itm_metrics.update({f"t2i_{k}": t2i_part[f"t2i_{k}"] for k in RECALL_KEYS})
    itm_metrics["rsum"] = float(sum(itm_metrics[f"{d}_{k}"] for d in ("i2t", "t2i") for k in ("r1", "r5", "r10")))
    print(f"BLIP ITC + ITM@{top_k}:", json.dumps(itm_metrics, indent=2))
    return itc_metrics, itm_metrics


def write_result(
    results_dir: str | Path,
    dataset: str,
    tag: str,
    model_label: str,
    metrics: dict[str, float],
    corpus: FineGrainedEvalCorpus,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write one result file in the format read by eval/results_aggregator.py."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "person": "Person C",
        "domain": "Fine-grained",
        "dataset": dataset,
        "model": model_label,
        "n_images": len(corpus.image_paths),
        "n_captions": len(corpus.captions),
        "metrics": {k: float(v) for k, v in metrics.items()},
        **(extra or {}),
    }
    out_file = out_dir / f"{dataset}_{tag}.json"
    out_file.write_text(json.dumps(payload, indent=2, default=_to_builtin), encoding="utf-8")
    print(f"Saved results to {out_file}")
    return out_file


def _to_builtin(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serialisable: {type(obj)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["cub200", "flowers102"])
    parser.add_argument("--data-dir", required=True, help="Directory with test.json")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--model-name", default="Salesforce/blip-itm-base-coco")
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--max-eval-caps", type=int, default=1)
    parser.add_argument("--max-images", type=int, default=None,
                        help="Optional cap on test images (smoke tests only; results are then not comparable).")
    args = parser.parse_args()

    test_samples = load_manifest(Path(args.data_dir) / "test.json")[: args.max_images]
    corpus = FineGrainedEvalCorpus(test_samples, max_captions_per_image=args.max_eval_caps)
    retriever = BlipITCRetriever(model_name=args.model_name)
    itc_metrics, itm_metrics = evaluate_blip(retriever, corpus, top_k=args.top_k)

    write_result(args.results_dir, args.dataset, "blip_itc", "BLIP zero-shot (ITC-only)", itc_metrics, corpus)
    write_result(args.results_dir, args.dataset, "blip_itc_itm", f"BLIP zero-shot (ITC + ITM@{args.top_k})",
                 itm_metrics, corpus)


if __name__ == "__main__":
    main()
