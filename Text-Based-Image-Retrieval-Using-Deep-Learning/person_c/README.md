# Fine-grained image-text retrieval (Person C)

Text-to-image and image-to-text retrieval where queries describe subtle visual details
(beak shape, wing pattern, petal colour). Datasets: **CUB-200-2011** and **Oxford-102 Flowers**, both with the
fine-grained captions of Reed et al. (CVPR 2016, 10 captions per image).
Models: a **ConvNeXt + BERT dual encoder** trained with InfoNCE, and **BLIP** (ITC search + ITM re-ranking),
evaluated zero-shot and after fine-tuning its ITC branch.
Metrics: Recall@1/5/10, median and mean rank for image-to-text (I2T) and text-to-image (T2I), and rSum.

## Repository contents

| Path | Purpose |
|---|---|
| `data/base.py` | `RetrievalSample`, JSON manifests, `FineGrainedTrainDataset` (random caption per image), `FineGrainedEvalCorpus` |
| `data/cub200.py`, `data/flowers102.py` | Build train/val/test manifests from the raw images and Reed's `text_c10` captions |
| `models/dual_encoder.py` | `ConvNeXtBertDualEncoder`: `convnext_small` + `bert-base-uncased`, 512-d projections, learnable temperature |
| `models/blip_retrieval.py` | `BlipITCRetriever`: ITC embeddings / similarity and ITM re-ranking of the top-K candidates |
| `eval/metrics.py` | Recall@K, median and mean rank in both directions, rSum |
| `eval/results_aggregator.py` | Collects `results/*.json` into `results/results_person_c.{csv,md,tex}` |
| `scripts/prepare_datasets.py` | Command-line entry point for the manifest builders |
| `scripts/train_dual_encoder.py` | Original Flowers dual-encoder training |
| `scripts/train_dual_encoder_rescue.py` | Final CUB dual-encoder run: 1 frozen + 3 full fine-tuning epochs |
| `scripts/eval_blip.py` | Zero-shot BLIP evaluation (ITC-only and ITC + ITM) |
| `scripts/train_blip.py` | Fine-tunes BLIP's ITC branch, then tests it like the zero-shot model |
| `scripts/run_experiments.py` | Runs all experiments on the common test protocol and rebuilds the table |
| `scripts/colab/` | Helpers for our Google Colab sessions (paths under `/content`) |
| `demo/app.py` | Gradio demo: text-to-image and image-to-text search with optional ITM re-ranking |
| `tests/test_metrics.py` | Unit tests for the metrics (`pytest tests`) |
| `results/` | Result JSON files and the part C table |

Run every command from this folder. Datasets and model weights are **not** part of this repository.

## Data preparation

```bash
pip install -r requirements.txt

# CUB-200-2011: images from CUB_200_2011/, captions from Reed's cvpr2016_cub/text_c10
python -m scripts.prepare_datasets --dataset cub200 --output-dir datasets/cub200 \
    --images-root /path/to/CUB_200_2011 --captions-root /path/to/cvpr2016_cub/text_c10

# Oxford-102 Flowers: images from jpg/, captions from Reed's cvpr2016_flowers/text_c10
python -m scripts.prepare_datasets --dataset flowers102 --output-dir datasets/flowers102 \
    --images-root /path/to/flowers/jpg --captions-root /path/to/cvpr2016_flowers/text_c10
```

Each call writes `train.json`, `val.json` and `test.json` (one entry per image with all its captions).
CUB uses the official train/test split, with 10 % of the training images held out for validation;
Oxford-102 uses a seeded random 75 / 10 / 15 % train / validation / test split.
`scripts/colab/colab_prepare_datasets.py` and `colab_build_manifests.py` download and prepare both datasets on Colab.

## Experiments

```bash
python -m scripts.run_experiments --data-root datasets                       # everything
python -m scripts.run_experiments --data-root datasets --steps finetune      # one step
python -m scripts.train_blip --dataset cub200 --data-dir datasets/cub200 \
    --epochs 1 --max-train-images 256 --max-eval-images 128 --no-save-checkpoint   # smoke test
```

| Step | Script | Setting |
|---|---|---|
| `zeroshot` | `eval_blip.py` | `Salesforce/blip-itm-base-coco` as released; ITC-only and ITC + ITM re-ranking of the top 16 |
| `finetune` | `train_blip.py` | ITC branch fine-tuned with symmetric InfoNCE: last 4 ViT blocks, text encoder and projections; 5 epochs, lr 1e-5, batch 24, AdamW, warm-up + cosine; best epoch on validation rSum; ITM head reused unchanged |
| `dual_encoder` | `train_dual_encoder.py` | ConvNeXt-small (ImageNet-22k) + BERT-base, 8 epochs, lr 1e-4, batch 32, AdamW + cosine; best epoch on validation rSum |

**Test protocol.** Every model is evaluated on the full test split of a dataset with the first caption of each
image (`--max-eval-caps 1`), so all numbers of a dataset share one gallery. Each result file records the gallery
size (`n_images`, `n_captions`). Experiments run on a single Tesla T4 GPU with mixed precision.

Results are written to `results/<dataset>_<model>.json`; `python -m eval.results_aggregator` rebuilds the table.

## Results (test split)

See [results/results_person_c.md](results/results_person_c.md) for all ten final rows.
Every model uses 5794 CUB images/captions or 1228 Flowers images/captions.

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| CUB | 5395 | 599 | 5794 |
| Flowers | 6143 | 818 | 1228 |

CUB retains the official image test split and reserves 10% of the training split for validation (seed 42).
Flowers uses a random 75/10/15 image split (seed 42), **not** the official Oxford split or a class-disjoint Reed protocol.
Training samples a caption; evaluation uses the first caption only. Recall values are percentages.

### Final CUB dual-encoder run

The original eight-epoch CUB run stayed near chance in validation and test. It is preserved under
`experiments/archive/cub200_dual_failed.json` and excluded from the final table.
The replacement run used four epochs: frozen backbones with head LR 1e-3 for epoch 1;
full backbone LR 1e-5 and head LR 1e-4 for epochs 2–4, AdamW weight decay 1e-2,
batch 32, gradient clipping 1, seed 42 and fixed stage learning rates.
Epoch 4 was selected by validation rSum (114.02); test rSum is 20.31.
This is a documented exploratory rerun after an unsuccessful run, not a multi-seed estimate.
`--lr` is retained for compatibility in the rescue script; its recorded per-stage learning rates above govern training.
Flowers retains its original eight-epoch training. The experiment runner selects the rescue script only for CUB.

BLIP was ITC fine-tuned for five epochs, selecting best validation checkpoints (CUB epoch 4, Flowers epoch 5).
The ITM head and cross-attention were not separately trained with an ITM loss; shared encoder weights changed.
ITM@16 improved CUB T2I R@1 (3.02 → 3.38), but reduced Flowers T2I R@1 (9.53 → 7.98).
Do not claim re-ranking consistently improves retrieval.
Logs, manifest hashes and the supplied environment snapshot are under `experiments/`.
The environment snapshot is session evidence, not proof of identical dependencies across every run.

## Demo with trained BLIP

```bash
python -m demo.app --data-root datasets --checkpoint-root /path/to/run_v1/checkpoints/blip --share
```

Required weights: `<checkpoint-root>/cub200/best.pt` and/or `flowers102/best.pt`, matching the datasets available
under `data-root`. Missing or incompatible weights cause an error. `--zero-shot` explicitly selects the original COCO model.
Queries are serialized so switching datasets cannot mix model weights and cached embeddings.
The demo uses the first 300 test images and one caption per image; full-test scores are reported separately.
The T2I tab supports optional ITM@16; the I2T tab uses ITC only.

Open the supplied `person_c_demo.ipynb` in Colab for a no-training demo using saved Drive manifests and weights.
The notebook downloads images to temporary Colab storage, validates weight loading and runs a sample query before launching.
Local syntax, result consistency and checkpoint-routing checks passed. Bekir reported completing the Colab demo test on 2026-12-05; runtime logs/screenshots were not included in this repository.

## Delivery

Commit code, result JSON/CSV/Markdown/LaTeX, logs and documentation. Keep datasets, checkpoints and model caches outside Git.
Preserve the BLIP weights in `CMPE460_C_final/run_v1/checkpoints/blip/` and the rescued dual weights in
`CMPE460_C_final/cub_rescue_v1/checkpoints/cub200/best.pt` in Drive; do not delete them after submission.
