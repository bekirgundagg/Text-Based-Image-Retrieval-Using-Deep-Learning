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
| `scripts/train_dual_encoder.py` | Trains and tests the dual encoder |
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

See `results/results_person_c.md`. The current BLIP numbers were computed on the first 1000 test images and the
dual-encoder numbers on the full split (CUB 5794, Flowers 614 images); `scripts/run_experiments.py` re-evaluates
all models on the same gallery and adds the fine-tuned BLIP rows.

## Demo

```bash
python -m demo.app --data-root datasets --share
```

Opens a Gradio interface with a text-to-image tab (optional ITM re-ranking) and an image-to-text tab over a
subset of the test images (`--max-images`, default 300).
