---
marp: true
theme: default
paginate: true
---

# Fine-grained Image–Text Retrieval
## Part C — CUB-200 and Oxford-102 Flowers

ConvNeXt + BERT dual encoder and BLIP with ITC search / ITM re-ranking.

---

## Evaluation protocol

| Dataset | Train | Validation | Test images / captions |
|---|---:|---:|---:|
| CUB | 5395 | 599 | 5794 / 5794 |
| Flowers | 6143 | 818 | 1228 / 1228 |

CUB: official image test split; Flowers: random image split (seed 42), not official or class-disjoint.
All models use the same full gallery per dataset, first caption per image; checkpoints selected on validation.

---

## Training

| Model | CUB | Flowers |
|---|---|---|
| ConvNeXt-small + BERT | 1 frozen + 3 fine-tuning epochs | 8 fine-tuning epochs |
| BLIP ITC branch | 5 epochs, best 4 | 5 epochs, best 5 |

The initial CUB dual run failed to learn and is archived; the final table uses its documented rescue run.
BLIP reuses the ITM head without a separate ITM training loss.

---

## CUB-200 — full test results

| Model | T2I R@1 (%) | rSum |
|---|---:|---:|
| BLIP FT ITC | 3.02 | 61.27 |
| BLIP FT + ITM | 3.38 | 64.74 |
| BLIP zero ITC | 0.74 | 18.59 |
| BLIP zero + ITM | 1.35 | 24.84 |
| Dual encoder | 0.78 | 20.31 |

<!-- Source: person_c/results/*.json; generated from the final run artifacts. -->

---

## Oxford-102 Flowers — full test results

| Model | T2I R@1 (%) | rSum |
|---|---:|---:|
| BLIP FT ITC | 9.53 | 162.21 |
| BLIP FT + ITM | 7.98 | 156.27 |
| BLIP zero ITC | 1.71 | 47.72 |
| BLIP zero + ITM | 3.75 | 62.21 |
| Dual encoder | 7.25 | 153.66 |

<!-- Source: person_c/results/*.json; generated from the final run artifacts. -->

---

## Findings and demo

Fine-tuning improves BLIP retrieval; ITM re-ranking helps CUB T2I R@1 but hurts Flowers.
The demo loads dataset-specific trained BLIP weights and searches a 300-image subset, separate from full-test evaluation.

- T2I: English descriptions, optional ITM@16
- I2T: uploaded image, ITC-ranked captions
- No repeated training required; Colab demo tested by Bekir
