"""Extract project, download datasets, and build manifests on fresh Colab session."""

import subprocess

subprocess.run(
    ["tar", "-xzf", "/content/fine_grained_retrieval.tar.gz", "-C", "/content"],
    check=True,
)
exec(open("/content/fine_grained_retrieval/scripts/colab_prepare_datasets.py").read())
exec(open("/content/fine_grained_retrieval/scripts/colab_build_manifests.py").read())
print("DEMO SETUP READY!")
