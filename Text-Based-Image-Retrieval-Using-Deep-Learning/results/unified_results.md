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
