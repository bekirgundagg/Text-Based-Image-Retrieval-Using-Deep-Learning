"""Extract project archive on Colab, run unit tests, and fetch reedscot/cvpr2016 README links."""

import subprocess
import urllib.request

subprocess.run(
    ["tar", "-xzf", "/content/fine_grained_retrieval.tar.gz", "-C", "/content"],
    check=True,
)
print("Extracted /content/fine_grained_retrieval")

res = subprocess.run(
    ["python3", "-m", "pytest", "tests/test_metrics.py", "-v"],
    cwd="/content/fine_grained_retrieval",
    capture_output=True,
    text=True,
)
print(res.stdout)
print(res.stderr)
assert res.returncode == 0, "pytest failed!"

# Check reedscot/cvpr2016 README for exact Reed caption links
url = "https://raw.githubusercontent.com/reedscot/cvpr2016/master/README.md"
readme = urllib.request.urlopen(url, timeout=15).read().decode("utf-8")
for line in readme.splitlines():
    if "drive.google.com" in line or "cub" in line.lower() or "flower" in line.lower():
        print(line)
