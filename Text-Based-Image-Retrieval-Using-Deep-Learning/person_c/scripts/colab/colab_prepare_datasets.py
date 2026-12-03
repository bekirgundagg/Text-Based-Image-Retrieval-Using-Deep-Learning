"""Download and inspect CUB-200 and Oxford-102 Flowers + Reed captions on Colab."""

import subprocess
from pathlib import Path

raw_dir = Path("/content/raw_data")
raw_dir.mkdir(parents=True, exist_ok=True)

def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)

# 1. Download Reed CVPR 2016 captions for CUB and Flowers via gdown
cub_caps_tar = raw_dir / "cvpr2016_cub.tar.gz"
flowers_caps_tar = raw_dir / "cvpr2016_flowers.tar.gz"

if not cub_caps_tar.exists():
    run(["gdown", "0B0ywwgffWnLLZW9uVHNjb2JmNlE", "-O", str(cub_caps_tar)])
if not flowers_caps_tar.exists():
    run(["gdown", "0B0ywwgffWnLLcms2WWJQRFNSWXM", "-O", str(flowers_caps_tar)])

# 2. Extract caption archives
cub_caps_dir = raw_dir / "cvpr2016_cub"
flowers_caps_dir = raw_dir / "cvpr2016_flowers"
if not cub_caps_dir.exists():
    cub_caps_dir.mkdir(parents=True, exist_ok=True)
    run(["tar", "-xzf", str(cub_caps_tar), "-C", str(cub_caps_dir)])
if not flowers_caps_dir.exists():
    flowers_caps_dir.mkdir(parents=True, exist_ok=True)
    run(["tar", "-xzf", str(flowers_caps_tar), "-C", str(flowers_caps_dir)])

print("CUB caps contents:", [p.name for p in cub_caps_dir.iterdir()])
print("Flowers caps contents:", [p.name for p in flowers_caps_dir.iterdir()])

# 3. Download Oxford-102 Flowers images
flowers_tgz = raw_dir / "102flowers.tgz"
flowers_img_dir = raw_dir / "flowers_images"
if not flowers_tgz.exists():
    run([
        "wget", "-q",
        "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz",
        "-O", str(flowers_tgz),
    ])
if not flowers_img_dir.exists():
    flowers_img_dir.mkdir(parents=True, exist_ok=True)
    run(["tar", "-xzf", str(flowers_tgz), "-C", str(flowers_img_dir)])

# 4. Download CUB-200-2011 images
cub_tgz = raw_dir / "CUB_200_2011.tgz"
cub_img_dir = raw_dir / "cub_raw"
if not cub_tgz.exists():
    run([
        "wget", "-q",
        "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz",
        "-O", str(cub_tgz),
    ])
if not cub_img_dir.exists():
    cub_img_dir.mkdir(parents=True, exist_ok=True)
    run(["tar", "-xzf", str(cub_tgz), "-C", str(cub_img_dir)])

print("All raw archives downloaded and extracted!")
