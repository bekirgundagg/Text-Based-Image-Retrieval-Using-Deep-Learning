"""Evaluate BLIP (ITC search + ITM reranking) on fine-grained datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.base import FineGrainedEvalCorpus, load_manifest
from eval.metrics import compute_retrieval_metrics
from models.blip_retrieval import BlipITCRetriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["cub200", "flowers102"])
    parser.add_argument("--data-dir", required=True, help="Directory with test.json")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--model-name", default="Salesforce/blip-itm-base-coco")
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--max-eval-caps", type=int, default=5)
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on test images for fast smoke tests.",
    )
    args = parser.parse_args()

    test_samples = load_manifest(Path(args.data_dir) / "test.json")
    if args.max_images is not None:
        test_samples = test_samples[: args.max_images]

    corpus = FineGrainedEvalCorpus(
        test_samples, max_captions_per_image=args.max_eval_caps
    )
    retriever = BlipITCRetriever(model_name=args.model_name)

    itc_sim = retriever.compute_itc_similarity(corpus.image_paths, corpus.captions)
    itc_metrics = compute_retrieval_metrics(itc_sim, corpus.caption_to_image_index)
    print("BLIP ITC-only metrics:", json.dumps(itc_metrics, indent=2))

    i2t_scores, t2i_scores = retriever.rerank_with_itm(
        corpus.image_paths, corpus.captions, itc_sim, top_k=args.top_k
    )
    i2t_part = compute_retrieval_metrics(i2t_scores, corpus.caption_to_image_index)
    t2i_part = compute_retrieval_metrics(t2i_scores, corpus.caption_to_image_index)

    itm_metrics = {
        "i2t_r1": i2t_part["i2t_r1"],
        "i2t_r5": i2t_part["i2t_r5"],
        "i2t_r10": i2t_part["i2t_r10"],
        "i2t_medr": i2t_part["i2t_medr"],
        "i2t_meanr": i2t_part["i2t_meanr"],
        "t2i_r1": t2i_part["t2i_r1"],
        "t2i_r5": t2i_part["t2i_r5"],
        "t2i_r10": t2i_part["t2i_r10"],
        "t2i_medr": t2i_part["t2i_medr"],
        "t2i_meanr": t2i_part["t2i_meanr"],
    }
    itm_metrics["rsum"] = (
        itm_metrics["i2t_r1"]
        + itm_metrics["i2t_r5"]
        + itm_metrics["i2t_r10"]
        + itm_metrics["t2i_r1"]
        + itm_metrics["t2i_r5"]
        + itm_metrics["t2i_r10"]
    )
    print("BLIP ITC+ITM metrics:", json.dumps(itm_metrics, indent=2))

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    for tag, model_label, metrics in [
        ("blip_itc", "BLIP (ITC-only)", itc_metrics),
        ("blip_itc_itm", f"BLIP (ITC + ITM@{args.top_k})", itm_metrics),
    ]:
        out_file = results_dir / f"{args.dataset}_{tag}.json"
        payload = {
            "person": "Kişi C",
            "domain": "İnce taneli",
            "dataset": args.dataset,
            "model": model_label,
            "metrics": metrics,
        }
        out_file.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Saved results to {out_file}")


if __name__ == "__main__":
    main()
