"""Run a group of experiments one after another (resumable).

* Experiments that already have `test_metrics.json` are skipped.
* After every experiment `last.pt` is deleted (disk quota), the results table
  is rebuilt and `results.zip` (everything except model weights) is refreshed,
  so partial results are never lost.

Usage:
    python scripts/run_all.py --group flickr8k  --output_root /kaggle/working/runs
    python scripts/run_all.py --group flickr30k --output_root /kaggle/working/runs
    python scripts/run_all.py --group all       --output_root /kaggle/working/runs
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (kind, config, run-folder name)
GROUPS = {
    "flickr8k": [
        ("zeroshot", "flickr8k_clip", "flickr8k_clip_zeroshot"),
        ("train", "flickr8k_clip", "flickr8k_clip"),
        ("train", "flickr8k_vsepp", "flickr8k_vsepp"),
        ("train", "flickr8k_vsepp_warmup", "flickr8k_vsepp_warmup"),
        ("train", "flickr8k_clip_frozen_vision", "flickr8k_clip_frozen_vision"),
        ("train", "flickr8k_vsepp_sum", "flickr8k_vsepp_sum"),
        ("train", "flickr8k_vsepp_frozen_cnn", "flickr8k_vsepp_frozen_cnn"),
    ],
    "flickr30k": [
        ("zeroshot", "flickr30k_clip", "flickr30k_clip_zeroshot"),
        ("train", "flickr30k_clip", "flickr30k_clip"),
        ("train", "flickr30k_vsepp", "flickr30k_vsepp"),
    ],
}
GROUPS["all"] = GROUPS["flickr8k"] + GROUPS["flickr30k"]


def sh(cmd: str) -> int:
    print("\n" + "=" * 80 + f"\n{cmd}\n" + "=" * 80, flush=True)
    return subprocess.run(cmd, shell=True, cwd=ROOT).returncode


def refresh_outputs(runs: Path) -> None:
    # delete resume checkpoints only of finished experiments; unfinished ones
    # must keep last.pt so that they can resume after a disconnect
    for ckpt in runs.rglob("last.pt"):
        if (ckpt.parent / "test_metrics.json").is_file():
            ckpt.unlink()
    py = sys.executable
    if any(runs.glob("*/test_metrics.json")):
        sh(f"{py} scripts/make_table.py --runs {runs} --csv {runs}/results.csv > {runs}/results.md")
        sh(f"{py} scripts/make_table.py --runs {runs} --latex > {runs}/results.tex")
        print((runs / "results.md").read_text(), flush=True)
    # everything except model weights
    sh(f'cd {runs.parent} && rm -f results.zip && zip -rq results.zip {runs.name} -x "*.pt"')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True, choices=sorted(GROUPS))
    parser.add_argument("--output_root", default="runs")
    args = parser.parse_args()
    runs = Path(args.output_root).resolve()
    runs.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    summary = []
    for kind, cfg, folder in GROUPS[args.group]:
        if (runs / folder / "test_metrics.json").is_file():
            print(f"[skip] {folder} already finished", flush=True)
            summary.append((folder, "skipped (done)"))
            continue
        start = time.time()
        if kind == "zeroshot":
            code = sh(f"{py} evaluate.py --config configs/{cfg}.yaml --zero_shot --output_root {runs}")
        else:
            code = sh(f"{py} train.py --config configs/{cfg}.yaml --output_root {runs}")
        status = "ok" if code == 0 else f"FAILED (exit {code})"
        summary.append((folder, f"{status}, {(time.time() - start) / 60:.0f} min"))
        refresh_outputs(runs)

    print("\nSUMMARY")
    for folder, status in summary:
        print(f"  {folder:35s} {status}")
    print(f"\nResults archive: {runs.parent / 'results.zip'}")


if __name__ == "__main__":
    main()
