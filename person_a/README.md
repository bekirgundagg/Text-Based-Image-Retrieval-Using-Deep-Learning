# General-domain image-text retrieval (Person A)

Text-to-image and image-to-text retrieval on everyday photographs. Datasets: **Flickr8k** and **Flickr30k**.
Models: **VSE++** (ImageNet ResNet-50 + GRU, hinge triplet loss with hardest negatives) and a fine-tuned **CLIP ViT-B/32** (symmetric InfoNCE).
Metrics: Recall@1/5/10 for text-to-image (T2I) and image-to-text (I2T), and their sum (rSum = 6 × mean recall).

## Repository contents

| Path | Purpose |
|---|---|
| `train.py` | Entry point: trains one experiment from a YAML config, then evaluates the best checkpoint on the test split |
| `evaluate.py` | Evaluates a checkpoint, or a pre-trained model zero-shot (`--zero_shot`) |
| `configs/` | One YAML per experiment; `base:` inherits shared settings (`_base_clip.yaml`, `_base_vsepp.yaml`) |
| `tbir/registry.py` | Name → class registries for datasets, models and losses |
| `tbir/config.py` | YAML loading, inheritance and `--set key=value` overrides |
| `tbir/data/` | `CaptionCorpus` base class, Flickr8k/Flickr30k readers, Karpathy splits, PyTorch datasets |
| `tbir/models/` | `BaseRetrievalModel` interface, `CLIPRetrieval`, `VSEPP` (ResNet-50 + GRU), vocabulary, transforms |
| `tbir/losses.py` | Symmetric InfoNCE and the VSE/VSE++ hinge triplet loss (optional sum-loss warm-up) |
| `tbir/metrics.py` | Recall@K, median/mean rank, rSum |
| `tbir/engine.py` | Training loop (AMP, warm-up + cosine LR, checkpoint/resume) and evaluation |
| `scripts/download_data.py` | Downloads Flickr8k, Flickr30k and the Karpathy splits from Kaggle into `data/` |
| `scripts/run_all.py` | Runs a group of experiments in order, skips finished ones, resumes unfinished ones |
| `scripts/make_table.py` | Collects every `test_metrics.json` into a Markdown / LaTeX / CSV table |
| `scripts/visualize.py` | Qualitative figure: top-k images retrieved for a text query |
| `results/` | Final test results of this part and the VSE++ warm-up training curve |

Datasets, model weights and run folders are **not** part of this repository.

## Setup and data

```bash
pip install -r requirements.txt
python scripts/download_data.py --datasets flickr8k flickr30k karpathy
```

Sources (Kaggle): `adityajn105/flickr8k`, `hsankesara/flickr-image-dataset` (Flickr30k) and `shtvkumar/karpathy-splits`.
The standard Karpathy splits are used: Flickr8k 6000/1000/1000 and Flickr30k 29000/1014/1000 images, 5 captions each.
If the split file is missing, a seeded random split is used instead and recorded as `split_source` in the results.

## Running

Run every command from this folder.

```bash
# quick check (200 images, 1 epoch)
python train.py --config configs/flickr8k_clip.yaml --output_root smoke --set train.epochs=1 data.max_images=200

# one experiment
python train.py --config configs/flickr8k_clip.yaml --output_root runs
python evaluate.py --config configs/flickr8k_clip.yaml --zero_shot --output_root runs

# all experiments of a dataset (resumable)
python scripts/run_all.py --group flickr8k  --output_root runs
python scripts/run_all.py --group flickr30k --output_root runs

# results table
python scripts/make_table.py --runs runs --latex
```

Each run folder contains `config.yaml`, `log.txt`, `history.json` (per-epoch validation metrics), `best.pt`,
and `test_metrics.json`. The best epoch is selected by validation rSum. All experiments use seed 42.

## Experiments

| Config | Model | Setting |
|---|---|---|
| `flickr8k_clip` / `flickr30k_clip` (`--zero_shot`) | CLIP ViT-B/32 | pre-trained, no fine-tuning |
| `flickr8k_clip` / `flickr30k_clip` | CLIP ViT-B/32 | full fine-tuning, 5 epochs, lr 1e-5, batch 128 |
| `flickr8k_clip_frozen_vision` | CLIP ViT-B/32 | ablation: image tower frozen |
| `flickr8k_vsepp` | VSE++ | hardest negative from the first epoch, 10 epochs, lr 2e-4 |
| `flickr8k_vsepp_warmup` / `flickr30k_vsepp` | VSE++ | 2 warm-up epochs with the sum-over-negatives loss, then hardest negatives |
| `flickr8k_vsepp_sum`, `flickr8k_vsepp_frozen_cnn` | VSE++ | further ablations (configs provided, not run) |

## Results (test split)

| Dataset | Model | Setting | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 | rSum |
|---|---|---|---|---|---|---|---|---|---|
| Flickr8k | CLIP | zero-shot | 53.8 | 80.7 | 88.7 | 70.6 | 91.8 | 95.7 | 481.2 |
| Flickr8k | CLIP | full fine-tune | 68.1 | 90.9 | 95.8 | 82.7 | 95.4 | 98.0 | 530.9 |
| Flickr8k | CLIP | frozen image tower | 65.6 | 88.6 | 94.1 | 79.8 | 94.3 | 97.2 | 519.6 |
| Flickr8k | VSE++ | hardest negative, no warm-up | 8.7 | 26.5 | 37.9 | 9.1 | 30.6 | 43.6 | 156.4 |
| Flickr8k | VSE++ | 2 warm-up epochs | 21.8 | 47.6 | 61.1 | 28.7 | 61.1 | 71.0 | 291.2 |
| Flickr30k | CLIP | zero-shot | 58.8 | 83.5 | 90.0 | 78.8 | 94.9 | 98.2 | 504.2 |
| Flickr30k | CLIP | full fine-tune | 74.5 | 93.6 | 96.9 | 88.2 | 98.1 | 99.1 | 550.4 |
| Flickr30k | VSE++ | 2 warm-up epochs, stopped at epoch 3 of 6 | 26.1 | 56.7 | 68.8 | 37.4 | 65.4 | 77.7 | 332.0 |

The same table is in `results/results_person_a.{md,csv,tex}`.
The Flickr30k VSE++ run was stopped after 3 of its 6 epochs because the free GPU quota ran out;
the reported number is the best (epoch-3) checkpoint, while the validation curve was still rising.
`results/vsepp_warmup_curve.pdf` shows validation rSum and training loss per epoch for the Flickr8k warm-up run.
