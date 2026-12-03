# Text-Based Image Retrieval Using Deep Learning

CMPE 460 Deep Learning, final project.

**Task:** cross-modal retrieval. Given a natural-language query, rank a gallery of images (text-to-image, T2I),
and given an image, rank a set of captions (image-to-text, I2T). Every model embeds images and texts into a
shared space and ranks by similarity.

**Study:** the same task in three domains with increasingly specialised vocabulary. Each team member covers one
domain with two datasets and two models, one trained from (mostly) uni-modal initialisation and one
built on a large image-text pre-trained model.

| Part | Domain | Datasets | Models | Folder |
|---|---|---|---|---|
| A | General photographs | Flickr8k, Flickr30k | VSE++ (ResNet-50 + GRU), CLIP ViT-B/32 | [`person_a/`](person_a/) |
| B | Remote sensing | RSICD, RSITMD | Dual encoder (ResNet-50 + DistilBERT), SigLIP-base | [`person_b/`](person_b/) |
| C | Fine-grained (birds, flowers) | CUB-200-2011, Oxford-102 Flowers | Dual encoder (ConvNeXt + BERT), BLIP (ITC + ITM re-ranking) | [`person_c/`](person_c/) |

## Repository layout

```
person_a/   general domain       - package `tbir/`, YAML configs, train.py / evaluate.py, results/
person_b/   remote sensing       - run.py + modules (config, data, models, losses, engine, metrics), results/
person_c/   fine-grained         - data/, models/, eval/, scripts/, tests/, demo/, results/
tools/      collect_results.py   - builds the unified results table from the three parts
results/    unified_results.{md,csv,tex}
presentation/                    - slide drafts (not part of the code submission)
```

Each part is self-contained and has its own `README.md` (data preparation, commands, hyper-parameters) and
`requirements.txt`. Run the commands of a part from inside its folder. Datasets and model weights are not part
of the repository.

## Common evaluation protocol

* **T2I Recall@K:** fraction of caption queries whose own image is in the top K.
* **I2T Recall@K:** fraction of image queries for which *any* of their captions is in the top K.
* **rSum:** sum of the six recalls (T2I and I2T at K = 1, 5, 10); part B's *mean recall* equals rSum / 6.
* The checkpoint used for testing is chosen on the validation split.

Recall depends on the gallery size, so absolute numbers are only directly comparable within the same test set
(column *Test img / cap* below).

## Unified results (test split)

| Part | Domain | Dataset | Model | Setting | Test img / cap | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 | rSum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | General | Flickr8k | CLIP ViT-B/32 | full fine-tune | 1000 / 5000 | 68.1 | 90.9 | 95.8 | 82.7 | 95.4 | 98.0 | 530.9 |
| A | General | Flickr8k | CLIP ViT-B/32 | frozen image tower | 1000 / 5000 | 65.6 | 88.6 | 94.1 | 79.8 | 94.3 | 97.2 | 519.6 |
| A | General | Flickr8k | CLIP ViT-B/32 | zero-shot | 1000 / 5000 | 53.8 | 80.7 | 88.7 | 70.6 | 91.8 | 95.7 | 481.2 |
| A | General | Flickr8k | VSE++ (ResNet-50 + GRU) | max-violation after 2 warm-up epochs | 1000 / 5000 | 21.8 | 47.6 | 61.1 | 28.7 | 61.1 | 71.0 | 291.2 |
| A | General | Flickr8k | VSE++ (ResNet-50 + GRU) | max-violation, CNN fine-tuned | 1000 / 5000 | 8.7 | 26.5 | 37.9 | 9.1 | 30.6 | 43.6 | 156.4 |
| A | General | Flickr30k | CLIP ViT-B/32 | full fine-tune | 1000 / 5000 | 74.5 | 93.6 | 96.9 | 88.2 | 98.1 | 99.1 | 550.4 |
| A | General | Flickr30k | CLIP ViT-B/32 | zero-shot | 1000 / 5000 | 58.8 | 83.5 | 90.0 | 78.8 | 94.9 | 98.2 | 504.2 |
| A | General | Flickr30k | VSE++ (ResNet-50 + GRU) | warm-up 2 ep, stopped at epoch 3/6 | 1000 / 5000 | 26.1 | 56.7 | 68.8 | 37.4 | 65.4 | 77.7 | 332.0 |
| B | Remote sensing | RSICD | Dual encoder (ResNet-50 + DistilBERT) | fine-tune, 25 ep (best 20) | 1093 / 5465 | 7.5 | 25.2 | 41.2 | 10.2 | 25.9 | 38.5 | 148.4 |
| B | Remote sensing | RSICD | SigLIP-base | fine-tune, 10 ep (best 9) | 1093 / 5465 | 17.7 | 45.3 | 60.6 | 23.4 | 46.9 | 61.0 | 255.1 |
| B | Remote sensing | RSITMD | Dual encoder (ResNet-50 + DistilBERT) | fine-tune, 25 ep (best 21) | 452 / 2260 | 10.4 | 37.0 | 55.2 | 12.2 | 29.4 | 42.3 | 186.4 |
| B | Remote sensing | RSITMD | SigLIP-base | fine-tune, 10 ep (best 8) | 452 / 2260 | 25.8 | 60.1 | 76.3 | 31.9 | 55.3 | 65.5 | 314.8 |
| C | Fine-grained | CUB-200 | BLIP zero-shot (ITC + ITM@16) | zero-shot (COCO pre-trained) | 1000 / 1000 | 3.5 | 14.2 | 20.6 | 4.4 | 14.3 | 20.9 | 77.9 |
| C | Fine-grained | CUB-200 | BLIP zero-shot (ITC-only) | zero-shot (COCO pre-trained) | 1000 / 1000 | 2.6 | 10.1 | 16.1 | 2.3 | 11.4 | 19.4 | 61.9 |
| C | Fine-grained | CUB-200 | ConvNeXt + BERT Dual-Encoder | trained | 5794 / 5794 | 3.0 | 10.0 | 16.8 | 3.0 | 10.9 | 17.6 | 61.3 |
| C | Fine-grained | Oxford-102 | BLIP zero-shot (ITC + ITM@16) | zero-shot (COCO pre-trained) | 1000 / 1000 | 3.8 | 12.8 | 16.9 | 4.5 | 13.3 | 19.3 | 70.6 |
| C | Fine-grained | Oxford-102 | BLIP zero-shot (ITC-only) | zero-shot (COCO pre-trained) | 1000 / 1000 | 2.1 | 8.1 | 14.4 | 3.3 | 11.0 | 17.6 | 56.5 |
| C | Fine-grained | Oxford-102 | ConvNeXt + BERT Dual-Encoder | trained | 614 / 614 | 9.4 | 28.5 | 43.8 | 9.4 | 29.8 | 43.8 | 164.8 |

Regenerate the table (Markdown, CSV and LaTeX) from the per-part result files with

```bash
python tools/collect_results.py
```

Notes:

* Part A: the Flickr30k VSE++ run stopped after 3 of 6 epochs (GPU quota); the best epoch-3 checkpoint is reported.
* Part C: the current BLIP rows are zero-shot and were computed on the first 1000 test images, the dual-encoder
  rows on the full test split, so they are not directly comparable yet. `person_c/scripts/run_experiments.py`
  re-evaluates every model on the full test split (one caption per image) and adds BLIP with a fine-tuned ITC
  branch; afterwards run `python tools/collect_results.py` and update this table.

## Hardware

All experiments were run on a single NVIDIA Tesla T4 (Google Colab or Kaggle) with mixed precision.
