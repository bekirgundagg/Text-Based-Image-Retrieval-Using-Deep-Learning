"""Run all experiments of part C on Colab (project unpacked to /content/fine_grained_retrieval).

Equivalent to ``python -m scripts.run_experiments --data-root datasets`` from the project folder:
zero-shot BLIP, fine-tuned BLIP and the ConvNeXt + BERT dual encoder, all on the full test split.
Extra arguments are passed through, e.g. ``--steps finetune``.
"""

import subprocess
import sys

ROOT = "/content/fine_grained_retrieval"

subprocess.run(
    [sys.executable, "-m", "scripts.run_experiments",
     "--data-root", f"{ROOT}/datasets", "--results-dir", f"{ROOT}/results", *sys.argv[1:]],
    cwd=ROOT,
    check=True,
)
