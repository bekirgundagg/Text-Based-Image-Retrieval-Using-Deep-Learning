"""Run the experiments of part C on one common test protocol and rebuild the tables.

Protocol: every model is evaluated on the full test split of each dataset with the
first caption of every image (``--max-eval-caps 1``), so all numbers of a dataset
share the same gallery.

Steps (run in this order, each can be selected with ``--steps``):

* ``zeroshot``      - pre-trained BLIP, ITC-only and ITC + ITM re-ranking
* ``finetune``      - BLIP with its ITC branch fine-tuned (scripts/train_blip.py)
* ``dual_encoder``  - ConvNeXt + BERT dual encoder (ImageNet / BERT initialisation)

All three steps run by default so that every number comes from the same manifests.

Example (from the ``person_c`` folder, datasets prepared with scripts/prepare_datasets.py):

    python -m scripts.run_experiments --data-root datasets
    python -m scripts.run_experiments --data-root datasets --steps zeroshot finetune
    python -m scripts.run_experiments --data-root /content/fine_grained_retrieval/datasets   # Colab
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

DATASETS = ("flowers102", "cub200")
STEPS = ("zeroshot", "finetune", "dual_encoder")


def run(module: str, *args: str) -> None:
    cmd = [sys.executable, "-m", module, *args]
    print("\n+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True, help="Folder with cub200/ and flowers102/ manifests")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    parser.add_argument("--steps", nargs="+", default=list(STEPS), choices=STEPS)
    parser.add_argument("--top-k", default="16", help="ITM re-ranking depth")
    args = parser.parse_args()

    common = ["--results-dir", args.results_dir, "--max-eval-caps", "1"]
    for dataset in args.datasets:
        data_dir = str(Path(args.data_root) / dataset)
        if "zeroshot" in args.steps:
            run("scripts.eval_blip", "--dataset", dataset, "--data-dir", data_dir, "--top-k", args.top_k, *common)
        if "finetune" in args.steps:
            run("scripts.train_blip", "--dataset", dataset, "--data-dir", data_dir, "--top-k", args.top_k, *common)
        if "dual_encoder" in args.steps:
            module = "scripts.train_dual_encoder_rescue" if dataset == "cub200" else "scripts.train_dual_encoder"
            epochs = "4" if dataset == "cub200" else "8"
            run(module, "--dataset", dataset, "--data-dir", data_dir,
                "--epochs", epochs, "--batch-size", "32", "--lr", "1e-4", *common)

    run("eval.results_aggregator", "--results-dir", args.results_dir)


if __name__ == "__main__":
    main()
