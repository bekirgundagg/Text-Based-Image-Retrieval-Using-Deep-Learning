# Remote-sensing image-text retrieval (Person B)

Image-text retrieval on remote-sensing data. Datasets: **RSICD** and **RSITMD**.
Models: a **ResNet-50 + DistilBERT dual-encoder** baseline trained with InfoNCE, and a fine-tuned **SigLIP-base**.
Metrics: Recall@1/5/10 for image-to-text and text-to-image, and their mean (mRecall).

## Repository contents

| File | Purpose |
|---|---|
| `run.py` | Entry point: trains one model on one dataset and saves a results JSON |
| `config.py` | All hyper-parameters and per-model defaults |
| `data.py` | Locates the dataset and builds datasets and dataloaders (Karpathy-style JSON or one JSON per split) |
| `prepare_csv.py` | Unpacks CSV-packed datasets (the Kaggle RSICD upload) into image files and a JSON |
| `models.py` | `DualEncoder` (ResNet-50 + DistilBERT) and `SigLIPRetrieval`, both behind the same interface |
| `losses.py` | Symmetric InfoNCE and the SigLIP pairwise sigmoid loss |
| `metrics.py` | Recall@K and mean recall |
| `engine.py` | Training and evaluation loop; the best epoch is chosen by validation mean recall |
| `make_table.py` | Collects `results/*.json` into one markdown and CSV table |
| `inspect_data.py` | Prints the folder layout and annotation format of a dataset |

All files live in one folder and import each other directly, so run every command from that folder.
Datasets and model weights are **not** part of this repository.

## Data preparation

### RSICD

1. Use the Kaggle dataset [`thedevastator/rsicd-image-caption-dataset`](https://www.kaggle.com/datasets/thedevastator/rsicd-image-caption-dataset).
   It contains `train.csv`, `valid.csv` and `test.csv` with the columns `filename, captions, image`;
   the images are embedded in the CSV as raw bytes.
2. On Kaggle, add it to the notebook with **Add Input**. Choose the entry of type *Dataset*, not a notebook.
3. Nothing else to do: `run.py` unpacks the CSVs automatically on first use (a few minutes) into
   `/kaggle/temp/rsicd_prepared` (or `./prepared/rsicd_prepared` outside Kaggle) and reuses that folder afterwards.
   Expected result: 8734 train, 1094 val and 1093 test images, 5 captions each.

### RSITMD

1. Download the dataset from the authors: <https://github.com/xiaoyuan1996/AMFMN/tree/master/RSITMD>
   (the README there links to Google Drive and Baidu Netdisk).
2. We used a copy organised as one JSON file per split plus the images:
   ```
   rsitmd-dataset/
     rsitmd_train.json     # one entry per caption: {"image": "train/bridge_942.tif", "caption": "..."}
     rsitmd_val.json       # one entry per image:   {"image": "val/farmland_1767.tif", "caption": [5 captions]}
     rsitmd_test.json
     rsitmd/train/*.tif   rsitmd/val/*.tif   rsitmd/test/*.tif
   ```
   Expected result: 3435 train, 856 val and 452 test images, 5 captions each (4743 images in total).
   If a `train1.json` / `test1.json` variant with extra keyword fields is present, the shorter file name is used.
3. On Kaggle: **Create -> New Dataset**, upload the folder, and give the dataset a name containing `rsitmd`
   (for example `rsitmd-dataset`), then add it to the notebook with **Add Input**.
4. Images are matched by file name, so the folder layout does not matter as long as the file names in the
   JSON exist somewhere under the dataset folder.

### Checking a dataset

```bash
python inspect_data.py /kaggle/input/datasets/<owner>/<dataset-name>
```

prints the folder tree and the first entries of the annotation files. If the loader reports that it cannot find a
usable annotation file, run this command first and compare the output with the layouts above.

## Running on Kaggle (step by step)

1. Create a new notebook. In the right panel set **Accelerator = GPU T4** and **Internet = On**
   (model weights are downloaded from the internet; GPU and internet may require phone verification of the Kaggle account).
2. Upload the code files of this repository as a Kaggle dataset (**Upload -> New Dataset**) and add it to the notebook,
   together with the RSICD and RSITMD datasets from the previous section.
3. First cell - locate the code:
   ```python
   import glob, os
   cands = [p for p in glob.glob("/kaggle/input/**/run.py", recursive=True)
            if os.path.exists(os.path.join(os.path.dirname(p), "prepare_csv.py"))]
   CODE = cands[0]
   SRC = os.path.dirname(CODE)
   print(CODE)
   ```
4. Smoke test (about a minute; 256 images, 1 epoch):
   ```
   !python "$CODE" --dataset rsitmd --model dual_encoder --debug
   ```
5. Full experiments, one cell each:
   ```
   !python "$CODE" --dataset rsitmd --model dual_encoder
   !python "$CODE" --dataset rsicd  --model dual_encoder
   !python "$CODE" --dataset rsitmd --model siglip
   !python "$CODE" --dataset rsicd  --model siglip
   ```
   Keep the quotes around `"$CODE"`: the path can contain spaces and parentheses.
6. Results table: `!python "$SRC/make_table.py"`.
7. Results are written to `/kaggle/working/outputs/results/`. Download the JSON files before the session ends
   (or use **Save Version**), because the working directory is not kept after the session.

If you hit `CUDA out of memory` with SigLIP, add `--batch_size 32` and report the change.

## Running locally

```bash
pip install -r requirements.txt
python run.py --dataset rsitmd --model dual_encoder --data_root /path/to/rsitmd-dataset --debug
python run.py --dataset rsitmd --model siglip       --data_root /path/to/rsitmd-dataset
python make_table.py --output_dir outputs
```

A CUDA GPU is strongly recommended. Useful flags: `--epochs`, `--batch_size`, `--lr`, `--data_root`, `--output_dir`, `--no_amp`.
Defaults: baseline 25 epochs at lr 5e-5, SigLIP 10 epochs at lr 1e-5, batch size 64, mixed precision (fp16) on GPU.

## Results (test mean recall, %)

| Dataset | Dual-encoder baseline | SigLIP-base (fine-tuned) |
|---|---|---|
| RSITMD | 31.07 (best epoch 21) | 52.46 (best epoch 8) |
| RSICD | 24.73 (best epoch 20) | 42.51 (best epoch 9) |

The best epoch is selected on validation mean recall. `make_table.py` produces the full R@K breakdown.
Recall depends on the gallery size: the RSITMD test split has 452 images and 2260 captions,
the RSICD test split 1093 images and 5465 captions.

## Implementation notes

* Training uses one item per image and draws a random caption each step, so a batch never contains the same image
  twice (this avoids false negatives in the contrastive loss).
* Image to text counts a hit when any of the image's five captions is in the top K.
* SigLIP is fine-tuned end to end with its pairwise sigmoid loss; its text input is padded to a fixed length.
* Experiments were run on a Kaggle Tesla T4 GPU.
