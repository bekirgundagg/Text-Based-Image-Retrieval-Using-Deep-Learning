"""BLIP (ITC retrieval + ITM reranking) for fine-grained image-text retrieval."""

from __future__ import annotations

from typing import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import BlipForImageTextRetrieval, BlipProcessor


class BlipITCRetriever:
    """Two-stage BLIP retriever: fast ITC cosine search + cross-modal ITM reranking."""

    def __init__(
        self,
        model_name: str = "Salesforce/blip-itm-base-coco",
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = self.device == "cuda"
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForImageTextRetrieval.from_pretrained(model_name).to(self.device)

    def load_checkpoint(self, checkpoint: str | Path) -> None:
        """Load a complete trained BLIP state; incompatible weights are errors."""
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Trained checkpoint not found: {checkpoint}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    def _preprocess_images(
        self, image_paths: Sequence[str], batch_size: int = 32
    ) -> torch.Tensor:
        """Preprocess all images once into a CPU fp16 pixel_values tensor (N_img, 3, H, W)."""
        # REVIEWED_SINGLE_CACHE: no duplicate whole-gallery allocation.
        cache = None
        for start in tqdm(range(0, len(image_paths), batch_size), desc="BLIP preprocess images"):
            images = []
            for p in image_paths[start:start + batch_size]:
                with Image.open(p) as im:
                    images.append(im.convert("RGB"))
            batch = self.processor(images=images, return_tensors="pt")["pixel_values"].half()
            if cache is None:
                cache = torch.empty((len(image_paths), *batch.shape[1:]), dtype=torch.float16)
            cache[start:start + len(images)].copy_(batch)
        if cache is None:
            raise ValueError("Empty image gallery")
        return cache

    @torch.no_grad()
    def encode_images(
        self,
        image_paths: Sequence[str],
        batch_size: int = 32,
        pixel_values_cache: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute normalized ITC image embeddings (N_img, D)."""
        self.model.eval()
        if pixel_values_cache is None:
            pixel_values_cache = self._preprocess_images(image_paths, batch_size=batch_size)
        embeds: list[torch.Tensor] = []
        for start in tqdm(range(0, len(pixel_values_cache), batch_size), desc="BLIP ITC images"):
            pv = pixel_values_cache[start : start + batch_size].to(self.device).float()
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                vision_out = self.model.vision_model(pixel_values=pv)
                img_feat = self.model.vision_proj(vision_out.last_hidden_state[:, 0, :])
            embeds.append(F.normalize(img_feat.float(), dim=-1).cpu())
        return torch.cat(embeds, dim=0)

    @torch.no_grad()
    def encode_texts(
        self, captions: Sequence[str], batch_size: int = 64
    ) -> torch.Tensor:
        """Compute normalized ITC text embeddings (N_cap, D)."""
        self.model.eval()
        embeds: list[torch.Tensor] = []
        for start in tqdm(range(0, len(captions), batch_size), desc="BLIP ITC texts"):
            batch_caps = list(captions[start : start + batch_size])
            inputs = self.processor(
                text=batch_caps,
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt",
            ).to(self.device)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                text_out = self.model.text_encoder(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    return_dict=True,
                )
                txt_feat = self.model.text_proj(text_out.last_hidden_state[:, 0, :])
            embeds.append(F.normalize(txt_feat.float(), dim=-1).cpu())
        return torch.cat(embeds, dim=0)

    @torch.no_grad()
    def compute_itc_similarity(
        self,
        image_paths: Sequence[str],
        captions: Sequence[str],
        img_batch_size: int = 32,
        txt_batch_size: int = 64,
        pixel_values_cache: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Compute full (N_img, N_cap) ITC cosine similarity matrix."""
        img_emb = self.encode_images(
            image_paths, batch_size=img_batch_size, pixel_values_cache=pixel_values_cache
        )
        txt_emb = self.encode_texts(captions, batch_size=txt_batch_size)
        return (img_emb @ txt_emb.t()).numpy()

    @torch.no_grad()
    def rerank_with_itm(
        self,
        image_paths: Sequence[str],
        captions: Sequence[str],
        itc_sim: np.ndarray,
        top_k: int = 16,
        batch_size: int = 32,
        pixel_values_cache: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rerank top-K ITC candidates for both I2T and T2I using BLIP's ITM head."""
        self.model.eval()
        if pixel_values_cache is None:
            pixel_values_cache = self._preprocess_images(image_paths, batch_size=32)

        n_img, n_cap = itc_sim.shape
        k_i2t = min(top_k, n_cap)
        k_t2i = min(top_k, n_img)

        base = (itc_sim - itc_sim.max()) - 1.0
        i2t_scores = base.copy()
        t2i_scores = base.copy()

        # Pre-tokenize all captions once on CPU
        tok_all = self.processor(
            text=list(captions),
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        all_input_ids = tok_all["input_ids"]
        all_attn_mask = tok_all["attention_mask"]

        # Image-to-Text reranking
        for img_idx in tqdm(range(n_img), desc="BLIP ITM I2T rerank"):
            top_caps = np.argsort(-itc_sim[img_idx])[:k_i2t]
            pv_single = pixel_values_cache[img_idx : img_idx + 1]
            for start in range(0, len(top_caps), batch_size):
                chunk = top_caps[start : start + batch_size]
                pv = pv_single.repeat(len(chunk), 1, 1, 1).to(self.device).float()
                ids = all_input_ids[chunk].to(self.device)
                mask = all_attn_mask[chunk].to(self.device)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    outputs = self.model(
                        pixel_values=pv,
                        input_ids=ids,
                        attention_mask=mask,
                        use_itm_head=True,
                    )
                probs = F.softmax(outputs.itm_score.float(), dim=-1)[:, 1].cpu().numpy()
                i2t_scores[img_idx, chunk] = probs

        # Text-to-Image reranking
        for cap_idx in tqdm(range(n_cap), desc="BLIP ITM T2I rerank"):
            top_imgs = np.argsort(-itc_sim[:, cap_idx])[:k_t2i]
            ids_single = all_input_ids[cap_idx : cap_idx + 1]
            mask_single = all_attn_mask[cap_idx : cap_idx + 1]
            for start in range(0, len(top_imgs), batch_size):
                chunk = top_imgs[start : start + batch_size]
                pv = pixel_values_cache[chunk].to(self.device).float()
                ids = ids_single.repeat(len(chunk), 1).to(self.device)
                mask = mask_single.repeat(len(chunk), 1).to(self.device)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    outputs = self.model(
                        pixel_values=pv,
                        input_ids=ids,
                        attention_mask=mask,
                        use_itm_head=True,
                    )
                probs = F.softmax(outputs.itm_score.float(), dim=-1)[:, 1].cpu().numpy()
                t2i_scores[chunk, cap_idx] = probs

        return i2t_scores, t2i_scores
