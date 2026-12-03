"""Build train/val/test JSON manifests for CUB-200 and Oxford-102 Flowers on Colab."""

import sys
sys.path.insert(0, "/content/fine_grained_retrieval")

from data.cub200 import prepare_cub200_from_archives
from data.flowers102 import prepare_flowers102_from_archives

prepare_cub200_from_archives(
    cub_root="/content/raw_data/cub_raw/CUB_200_2011",
    captions_root="/content/raw_data/cvpr2016_cub/text_c10",
    output_dir="/content/fine_grained_retrieval/datasets/cub200",
)

prepare_flowers102_from_archives(
    flowers_images_dir="/content/raw_data/flowers_images/jpg",
    captions_root="/content/raw_data/cvpr2016_flowers/text_c10",
    output_dir="/content/fine_grained_retrieval/datasets/flowers102",
)
