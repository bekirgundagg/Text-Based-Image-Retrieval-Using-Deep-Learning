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
| C | Fine-grained | CUB-200 | BLIP fine-tuned (ITC + ITM@16) | ITC fine-tuned (best 4) | 5794 / 5794 | 3.4 | 12.0 | 18.5 | 3.1 | 10.8 | 16.9 | 64.7 |
| C | Fine-grained | CUB-200 | BLIP fine-tuned (ITC-only) | ITC fine-tuned (best 4) | 5794 / 5794 | 3.0 | 10.6 | 17.3 | 3.3 | 10.5 | 16.4 | 61.3 |
| C | Fine-grained | CUB-200 | BLIP zero-shot (ITC + ITM@16) | zero-shot (COCO pre-trained) | 5794 / 5794 | 1.3 | 4.2 | 6.1 | 1.8 | 4.7 | 6.8 | 24.8 |
| C | Fine-grained | CUB-200 | BLIP zero-shot (ITC-only) | zero-shot (COCO pre-trained) | 5794 / 5794 | 0.7 | 2.8 | 5.0 | 1.0 | 3.3 | 5.7 | 18.6 |
| C | Fine-grained | CUB-200 | ConvNeXt + BERT Dual-Encoder | trained, rescue (best 4) | 5794 / 5794 | 0.8 | 3.1 | 5.6 | 0.9 | 3.5 | 6.5 | 20.3 |
| C | Fine-grained | Oxford-102 | BLIP fine-tuned (ITC + ITM@16) | ITC fine-tuned (best 5) | 1228 / 1228 | 8.0 | 27.2 | 43.2 | 7.7 | 27.9 | 42.3 | 156.3 |
| C | Fine-grained | Oxford-102 | BLIP fine-tuned (ITC-only) | ITC fine-tuned (best 5) | 1228 / 1228 | 9.5 | 27.9 | 42.6 | 9.0 | 29.2 | 44.1 | 162.2 |
| C | Fine-grained | Oxford-102 | BLIP zero-shot (ITC + ITM@16) | zero-shot (COCO pre-trained) | 1228 / 1228 | 3.7 | 11.3 | 14.6 | 4.0 | 11.7 | 16.9 | 62.2 |
| C | Fine-grained | Oxford-102 | BLIP zero-shot (ITC-only) | zero-shot (COCO pre-trained) | 1228 / 1228 | 1.7 | 6.5 | 12.1 | 2.7 | 9.9 | 14.9 | 47.7 |
| C | Fine-grained | Oxford-102 | ConvNeXt + BERT Dual-Encoder | trained | 1228 / 1228 | 7.2 | 26.6 | 40.8 | 8.1 | 27.4 | 43.4 | 153.7 |
