"""Run Model 1 (ConvNeXt + BERT Dual-Encoder) on Flowers-102 and CUB-200 on Colab."""

import subprocess
import sys

ROOT = "/content/fine_grained_retrieval"

for dataset in ["flowers102", "cub200"]:
    print(f"\n=== Training ConvNeXt + BERT Dual-Encoder on {dataset} ===", flush=True)
    cmd = [
        sys.executable,
        "-m",
        "scripts.train_dual_encoder",
        "--dataset",
        dataset,
        "--data-dir",
        f"{ROOT}/datasets/{dataset}",
        "--output-dir",
        f"{ROOT}/checkpoints/dual_encoder",
        "--results-dir",
        f"{ROOT}/results",
        "--epochs",
        "8",
        "--batch-size",
        "32",
        "--lr",
        "1e-4",
        "--max-eval-caps",
        "1",
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
