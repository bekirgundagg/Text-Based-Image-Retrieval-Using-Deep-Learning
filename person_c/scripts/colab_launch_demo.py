"""Launch Gradio demo on Colab with a public share link."""

import sys

sys.path.insert(0, "/content/fine_grained_retrieval")

from demo.app import build_app

app = build_app("/content/fine_grained_retrieval/datasets", max_images=200)
app.launch(share=True, inline=False)
