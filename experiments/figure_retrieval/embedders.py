"""
embedders.py  -  the retrieval METHODS being compared.

Every method has the same two jobs, so the experiment can treat them alike:
    embed_figures(figures)    -> array (num_figures, dim)   one vector per figure
    embed_queries(questions)  -> array (num_questions, dim) one vector per question

All vectors are L2-normalized, so similarity = dot product = cosine similarity.

Two families:
    TEXT methods  (caption_bge, vlm_bge, vlm_caption_bge)
        figure -> some TEXT about it -> BGE text embedding
        The image pixels are never seen by the embedder.
    IMAGE methods (clip, siglip)
        figure PIXELS -> image tower; question -> text tower of the same model.
        Both towers were trained together so matching image/text land close.
"""

import numpy as np
import torch
from PIL import Image

import settings

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _as_tensor(output) -> torch.Tensor:
    """get_*_features returns a tensor in older transformers, an output object in newer ones."""
    if isinstance(output, torch.Tensor):
        return output
    for name in ("image_embeds", "text_embeds", "pooler_output"):
        value = getattr(output, name, None)
        if value is not None:
            return value
    raise TypeError(f"Unexpected model output: {type(output)}")


# ---------------------------------------------------------------------------
# Text methods (BGE)
# ---------------------------------------------------------------------------
class TextMethod:
    """Embed a TEXT version of each figure with BGE."""

    def __init__(self, name: str, figure_text_fn):
        from sentence_transformers import SentenceTransformer
        self.name = name
        self.figure_text_fn = figure_text_fn  # figure record -> the text we embed for it
        self.model = SentenceTransformer(settings.TEXT_MODEL, device=DEVICE)

    def embed_figures(self, figures: list[dict]) -> np.ndarray:
        texts = [self.figure_text_fn(f) for f in figures]
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32)

    def embed_queries(self, questions: list[str]) -> np.ndarray:
        texts = [settings.BGE_QUERY_PREFIX + q for q in questions]
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32)


# ---------------------------------------------------------------------------
# Image methods (CLIP, SigLIP)
# ---------------------------------------------------------------------------
class ImageMethod:
    """Embed figure PIXELS and question TEXT with a joint image-text model."""

    def __init__(self, name: str, model_name: str):
        from transformers import AutoModel, AutoProcessor
        self.name = name
        self.model = AutoModel.from_pretrained(model_name).to(DEVICE).eval()
        self.processor = AutoProcessor.from_pretrained(model_name)
        # SigLIP was trained with text padded to a fixed length; CLIP pads to the batch.
        self.text_padding = "max_length" if "siglip" in model_name.lower() else True

    @torch.no_grad()
    def embed_figures(self, figures: list[dict], batch_size: int = 16) -> np.ndarray:
        vectors = []
        for i in range(0, len(figures), batch_size):
            images = [Image.open(settings.EXPERIMENT_DIR / f["image"]).convert("RGB")
                      for f in figures[i : i + batch_size]]
            inputs = self.processor(images=images, return_tensors="pt").to(DEVICE)
            vectors.append(_as_tensor(self.model.get_image_features(**inputs)).float().cpu().numpy())
        return _normalize(np.concatenate(vectors))

    @torch.no_grad()
    def embed_queries(self, questions: list[str]) -> np.ndarray:
        # truncation=True: CLIP's text tower reads at most 77 tokens (SigLIP: 64).
        inputs = self.processor(text=questions, padding=self.text_padding,
                                truncation=True, return_tensors="pt").to(DEVICE)
        return _normalize(_as_tensor(self.model.get_text_features(**inputs)).float().cpu().numpy())


# ---------------------------------------------------------------------------
# Registry: method name -> how to build it
# ---------------------------------------------------------------------------
def build_method(name: str, descriptions: dict):
    if name == "caption_bge":
        return TextMethod(name, lambda f: f["caption"])
    if name == "vlm_bge":
        return TextMethod(name, lambda f: descriptions[f["id"]])
    if name == "vlm_caption_bge":
        return TextMethod(name, lambda f: f["caption"] + "\n" + descriptions[f["id"]])
    if name == "clip":
        return ImageMethod(name, settings.CLIP_MODEL)
    if name == "siglip":
        return ImageMethod(name, settings.SIGLIP_MODEL)
    raise ValueError(f"unknown method {name!r}")
