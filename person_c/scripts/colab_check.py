"""Quick environment check on Google Colab."""

import shutil
import subprocess
import sys

print("Python:", sys.version)
print("Disk:", shutil.disk_usage("/content"))
subprocess.run(["nvidia-smi"], check=False)

for pkg in ["torch", "torchvision", "transformers", "timm", "datasets", "gradio", "scipy"]:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "unknown")
        print(f"{pkg}: {ver}")
        if pkg == "torch":
            print("  CUDA available:", mod.cuda.is_available())
            if mod.cuda.is_available():
                print("  Device:", mod.cuda.get_device_name(0))
    except ImportError:
        print(f"{pkg}: NOT INSTALLED")
