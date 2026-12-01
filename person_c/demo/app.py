"""Interactive Gradio demo for Fine-Grained Image-Text Retrieval (Person C)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import torch
from PIL import Image

from data.base import FineGrainedEvalCorpus, load_manifest
from models.blip_retrieval import BlipITCRetriever


class DemoState:
    """Holds cached corpus embeddings for interactive queries."""

    def __init__(self, data_root: str | Path, max_images: int = 300) -> None:
        self.data_root = Path(data_root)
        self.max_images = max_images
        self.retriever = BlipITCRetriever()
        self.cache: dict[str, dict[str, Any]] = {}

    def _get_corpus(self, dataset_name: str) -> dict[str, Any]:
        if dataset_name in self.cache:
            return self.cache[dataset_name]

        manifest = self.data_root / dataset_name / "test.json"
        if not manifest.exists():
            raise FileNotFoundError(
                f"Manifest not found: {manifest}. Prepare the dataset first."
            )
        samples = load_manifest(manifest)[: self.max_images]
        corpus = FineGrainedEvalCorpus(samples, max_captions_per_image=3)
        img_emb = self.retriever.encode_images(corpus.image_paths, batch_size=32)
        txt_emb = self.retriever.encode_texts(corpus.captions, batch_size=64)
        self.cache[dataset_name] = {
            "corpus": corpus,
            "img_emb": img_emb,
            "txt_emb": txt_emb,
        }
        return self.cache[dataset_name]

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

        cand_k = min(max(top_k * 4, 20), len(corpus.image_paths))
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

    def image_to_text(
        self, dataset_name: str, query_image: Image.Image | None, top_k: int = 5
    ) -> str:
        if query_image is None:
            return "Lütfen bir görsel yükleyin."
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


def build_app(data_root: str | Path, max_images: int = 300) -> gr.Blocks:
    state = DemoState(data_root=data_root, max_images=max_images)
    available = [
        d.name for d in Path(data_root).iterdir() if d.is_dir() and (d / "test.json").exists()
    ]
    if not available:
        available = ["cub200", "flowers102"]

    with gr.Blocks(title="İnce Taneli Görsel-Metin Erişim Demosu (Kişi C)") as demo:
        gr.Markdown(
            "# İnce Taneli Görsel-Metin Erişimi Demosu\n"
            "CUB-200-2011 ve Oxford-102 Flowers üzerinde BLIP (ITC + ITM) arama arayüzü."
        )
        with gr.Tab("Metinden Görsel Arama (T2I)"):
            ds_t2i = gr.Dropdown(choices=available, value=available[0], label="Veri Seti")
            query_txt = gr.Textbox(
                label="İngilizce Açıklama",
                placeholder="a small bird with a bright yellow breast and black wings",
            )
            use_itm = gr.Checkbox(value=True, label="ITM Yeniden Sıralama Kullan")
            btn_t2i = gr.Button("Ara")
            gallery = gr.Gallery(label="En Yakın Görseller", columns=5)
            btn_t2i.click(
                state.text_to_image,
                inputs=[ds_t2i, query_txt, use_itm],
                outputs=gallery,
            )

        with gr.Tab("Görselden Metin Arama (I2T)"):
            ds_i2t = gr.Dropdown(choices=available, value=available[0], label="Veri Seti")
            query_img = gr.Image(type="pil", label="Sorgu Görseli")
            btn_i2t = gr.Button("Altyazıları Bul")
            out_txt = gr.Textbox(label="En Yakın Altyazılar", lines=8)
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
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    app = build_app(args.data_root, max_images=args.max_images)
    app.launch(share=args.share)


if __name__ == "__main__":
    main()
