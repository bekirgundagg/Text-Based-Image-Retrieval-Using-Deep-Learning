"""Check dataset manifests on Colab and complete setup if needed."""

import subprocess
from pathlib import Path

root = Path("/content/fine_grained_retrieval")
if not root.exists():
    subprocess.run(["tar", "-xzf", "/content/fine_grained_retrieval.tar.gz", "-C", "/content"], check=True)

cub_test = root / "datasets/cub200/test.json"
flw_test = root / "datasets/flowers102/test.json"

print("cub200 ready:", cub_test.exists())
print("flowers102 ready:", flw_test.exists())

if not (cub_test.exists() and flw_test.exists()):
    exec(open(root / "scripts/colab/colab_prepare_datasets.py").read())
    exec(open(root / "scripts/colab/colab_build_manifests.py").read())
    print("Setup completed!")
