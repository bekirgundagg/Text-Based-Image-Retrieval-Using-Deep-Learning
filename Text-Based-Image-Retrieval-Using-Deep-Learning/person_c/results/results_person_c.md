# Part C results (test split)

| Dataset | Model | Test images | Test captions | i2t_r1 | i2t_r5 | i2t_r10 | i2t_medr | t2i_r1 | t2i_r5 | t2i_r10 | t2i_medr | rsum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CUB-200 | BLIP zero-shot (ITC + ITM@16) | 1000 | 1000 | 4.40 | 14.30 | 20.90 | 45.00 | 3.50 | 14.20 | 20.60 | 58.00 | 77.90 |
| CUB-200 | BLIP zero-shot (ITC-only) | 1000 | 1000 | 2.30 | 11.40 | 19.40 | 45.00 | 2.60 | 10.10 | 16.10 | 58.00 | 61.90 |
| CUB-200 | ConvNeXt + BERT Dual-Encoder | 5794 | 5794 | 2.99 | 10.86 | 17.57 | 73.00 | 2.99 | 10.03 | 16.85 | 73.00 | 61.27 |
| Oxford-102 | BLIP zero-shot (ITC + ITM@16) | 1000 | 1000 | 4.50 | 13.30 | 19.30 | 51.00 | 3.80 | 12.80 | 16.90 | 73.00 | 70.60 |
| Oxford-102 | BLIP zero-shot (ITC-only) | 1000 | 1000 | 3.30 | 11.00 | 17.60 | 51.00 | 2.10 | 8.10 | 14.40 | 73.00 | 56.50 |
| Oxford-102 | ConvNeXt + BERT Dual-Encoder | 614 | 614 | 9.45 | 29.80 | 43.81 | 13.00 | 9.45 | 28.50 | 43.81 | 14.50 | 164.82 |
