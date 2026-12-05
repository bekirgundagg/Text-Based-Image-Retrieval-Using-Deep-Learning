"""Interactive Gradio demo for Fine-Grained Image-Text Retrieval (Person C)."""

from __future__ import annotations

import argparse
from functools import wraps
from threading import RLock
from demo.checkpoints import CheckpointRouter
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import torch
from PIL import Image

from data.base import FineGrainedEvalCorpus, load_manifest
from models.blip_retrieval import BlipITCRetriever


def serialized(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)
    return wrapped


class DemoState:
    """Holds cached corpus embeddings for interactive queries."""

    def __init__(self, data_root: str | Path, max_images: int = 300, checkpoint_root=None, zero_shot=False) -> None:
        self.data_root = Path(data_root)
        self.max_images = max_images
        if max_images < 1:
            raise ValueError("max_images must be positive")
        self.router = CheckpointRouter(checkpoint_root, zero_shot)
        self.available = [name for name in ("cub200", "flowers102")
                          if (self.data_root / name / "test.json").is_file()]
        if not self.available:
            raise FileNotFoundError("No prepared test manifests in data_root")
        for name in self.available:
            self.router.path(name)
        self.lock = RLock()
        self.retriever = BlipITCRetriever()
        self.cache: dict[str, dict[str, Any]] = {}

    def _get_corpus(self, dataset_name: str) -> dict[str, Any]:
        self.router.activate(dataset_name, self.retriever.load_checkpoint)
        if dataset_name in self.cache:
            return self.cache[dataset_name]

        manifest = self.data_root / dataset_name / "test.json"
        if not manifest.exists():
            raise FileNotFoundError(
                f"Manifest not found: {manifest}. Prepare the dataset first."
            )
        samples = load_manifest(manifest)[: self.max_images]
        corpus = FineGrainedEvalCorpus(samples, max_captions_per_image=1)
        img_emb = self.retriever.encode_images(corpus.image_paths, batch_size=32)
        txt_emb = self.retriever.encode_texts(corpus.captions, batch_size=64)
        self.cache[dataset_name] = {
            "corpus": corpus,
            "img_emb": img_emb,
            "txt_emb": txt_emb,
        }
        return self.cache[dataset_name]

    @serialized
    def text_to_image(
        self, dataset_name: str, query_text: str, use_itm: bool, top_k: int = 5
    ) -> list[tuple[Image.Image, str]]:
        if not query_text.strip():
            return []
        entry = self._get_corpus(dataset_name)
        corpus: FineGrainedEvalCorpus = entry["corpus"]
        img_emb: torch.Tensor = entry["img_emb"]

        q_emb = self.retriever.encode_texts([query_text], batch_size=1)
        sims = (q_emb @ img_emb.t()).squeeze(0).numpy()

        cand_k = min(max(top_k, 16), len(corpus.image_paths))
        top_indices = np.argsort(-sims)[:cand_k]

        if use_itm:
            scores = []
            for idx in top_indices:
                img = Image.open(corpus.image_paths[idx]).convert("RGB")
                inputs = self.retriever.processor(
                    images=[img],
                    text=[query_text],
                    padding=True,
                    truncation=True,
                    max_length=64,
                    return_tensors="pt",
                ).to(self.retriever.device)
                with torch.no_grad():
                    out = self.retriever.model(**inputs, use_itm_head=True)
                    prob = float(torch.softmax(out.itm_score, dim=-1)[0, 1].item())
                scores.append((idx, prob))
            scores.sort(key=lambda x: x[1], reverse=True)
            chosen = scores[:top_k]
            label_prefix = "ITM Prob"
        else:
            chosen = [(int(idx), float(sims[idx])) for idx in top_indices[:top_k]]
            label_prefix = "ITC Cosine"

        gallery = []
        for idx, score in chosen:
            img = Image.open(corpus.image_paths[idx]).convert("RGB")
            gallery.append((img, f"{label_prefix}: {score:.4f}"))
        return gallery

    @serialized
    def image_to_text(
        self, dataset_name: str, query_image: Image.Image | None, top_k: int = 5
    ) -> str:
        if query_image is None:
            return "Please upload an image."
        entry = self._get_corpus(dataset_name)
        corpus: FineGrainedEvalCorpus = entry["corpus"]
        txt_emb: torch.Tensor = entry["txt_emb"]

        inputs = self.retriever.processor(
            images=[query_image.convert("RGB")], return_tensors="pt"
        ).to(self.retriever.device)
        with torch.no_grad():
            v_out = self.retriever.model.vision_model(pixel_values=inputs["pixel_values"])
            feat = self.retriever.model.vision_proj(v_out.last_hidden_state[:, 0, :])
            feat = torch.nn.functional.normalize(feat, dim=-1).cpu()

        sims = (feat @ txt_emb.t()).squeeze(0).numpy()
        top_indices = np.argsort(-sims)[:top_k]
        lines = [
            f"{rank}. [{sims[idx]:.4f}] {corpus.captions[idx]}"
            for rank, idx in enumerate(top_indices, start=1)
        ]
        return "\n".join(lines)


def build_app(data_root: str | Path, max_images: int = 300, checkpoint_root=None, zero_shot=False) -> gr.Blocks:
    state = DemoState(data_root, max_images, checkpoint_root, zero_shot)
    available = state.available
    mode = "Zero-shot (COCO pre-trained)" if zero_shot else "Dataset-specific fine-tuned BLIP"

    with gr.Blocks(title="Fine-grained image-text retrieval demo (Part C)") as demo:
        gr.Markdown(
            "# Fine-grained image-text retrieval demo\n"
            f"{mode}. ITC search with optional ITM@16 re-ranking.\n"
            f"Demo gallery: first {max_images} test images per dataset, one caption per image. "
            "This subset demo does not reproduce full-test metrics."
        )
        with gr.Tab("Text to image (T2I)"):
            ds_t2i = gr.Dropdown(choices=available, value=available[0], label="Dataset")
            query_txt = gr.Textbox(
                label="English description",
                placeholder="a small bird with a bright yellow breast and black wings",
            )
            use_itm = gr.Checkbox(value=True, label="Use ITM re-ranking")
            btn_t2i = gr.Button("Search")
            gallery = gr.Gallery(label="Closest images", columns=5)
            btn_t2i.click(
                state.text_to_image,
                inputs=[ds_t2i, query_txt, use_itm],
                outputs=gallery,
            )

        with gr.Tab("Image to text (I2T)"):
            ds_i2t = gr.Dropdown(choices=available, value=available[0], label="Dataset")
            query_img = gr.Image(type="pil", label="Query image")
            btn_i2t = gr.Button("Find captions")
            out_txt = gr.Textbox(label="Closest captions", lines=8)
            btn_i2t.click(
                state.image_to_text,
                inputs=[ds_i2t, query_img],
                outputs=out_txt,
            )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="datasets")
    parser.add_argument("--max-images", type=int, default=300)
    parser.add_argument("--checkpoint-root", help="Folder containing cub200/best.pt and/or flowers102/best.pt")
    parser.add_argument("--zero-shot", action="store_true", help="Explicitly use the original COCO model")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    app = build_app(args.data_root, args.max_images, args.checkpoint_root, args.zero_shot)
    app.launch(share=args.share)


if __name__ == "__main__":
    main()
