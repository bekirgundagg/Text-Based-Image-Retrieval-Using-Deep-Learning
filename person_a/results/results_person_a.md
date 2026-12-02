| Dataset | Model | Setting | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 | rSum |
|---|---|---|---|---|---|---|---|---|---|
| flickr30k | clip | full fine-tune | 74.5 | 93.6 | 96.9 | 88.2 | 98.1 | 99.1 | 550.4 |
| flickr30k | clip | zero-shot | 58.8 | 83.5 | 90.0 | 78.8 | 94.9 | 98.2 | 504.2 |
| flickr30k | vsepp | warm-up 2 ep, stopped at epoch 3/6 | 26.1 | 56.7 | 68.8 | 37.4 | 65.4 | 77.7 | 332.0 |
| flickr8k | clip | frozen image tower | 65.6 | 88.6 | 94.1 | 79.8 | 94.3 | 97.2 | 519.6 |
| flickr8k | clip | full fine-tune | 68.1 | 90.9 | 95.8 | 82.7 | 95.4 | 98.0 | 530.9 |
| flickr8k | clip | zero-shot | 53.8 | 80.7 | 88.7 | 70.6 | 91.8 | 95.7 | 481.2 |
| flickr8k | vsepp | max-violation after 2 warm-up epochs | 21.8 | 47.6 | 61.1 | 28.7 | 61.1 | 71.0 | 291.2 |
| flickr8k | vsepp | max-violation, CNN fine-tuned | 8.7 | 26.5 | 37.9 | 9.1 | 30.6 | 43.6 | 156.4 |
