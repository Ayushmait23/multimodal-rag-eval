"""Multi-modal embedder supporting ColPali, OpenCLIP, and FastEmbed BM25 sparse vectors."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import torch
from PIL import Image
from pydantic import BaseModel

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)


class SparseEmbedding(BaseModel):
    """Sparse lexical vector representation compatible with Qdrant."""

    indices: list[int]
    values: list[float]


def resolve_device(device_setting: Literal["auto", "cuda", "mps", "cpu"]) -> str:
    """Resolve 'auto' to the best available torch accelerator."""
    if device_setting != "auto":
        return device_setting
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class MultiModalEmbedder:
    """Unified visual (ColPali or OpenCLIP) and sparse BM25 (FastEmbed) embedder."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.vision_backend: Literal["colpali", "openclip"] = self.settings.vision.vision_backend
        self.device = resolve_device(self.settings.vision.device)

        self._vision_model = None
        self._vision_processor = None
        self._clip_preprocess = None
        self._clip_tokenizer = None
        self._sparse_model = None
        self._embedding_dim: int | None = None

        self._load_vision_backend()
        self._load_sparse_backend()

    @property
    def is_multivector(self) -> bool:
        """True when using ColPali late-interaction multi-vector embeddings."""
        return self.vision_backend == "colpali"

    @property
    def embedding_dim(self) -> int:
        """Dimensionality of each visual vector (patch dim for ColPali, dense dim for OpenCLIP)."""
        if self._embedding_dim is None:
            raise RuntimeError("Vision model has not been initialized.")
        return self._embedding_dim

    def _load_vision_backend(self) -> None:
        if self.vision_backend == "colpali":
            from colpali_engine.models import ColPali, ColPaliProcessor

            model_name = self.settings.vision.colpali_model
            dtype = torch.bfloat16 if self.device in {"cuda", "mps"} else torch.float32
            logger.info("Loading ColPali model '%s' on %s (%s)", model_name, self.device, dtype)

            self._vision_model = ColPali.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map=self.device,
            ).eval()
            self._vision_processor = ColPaliProcessor.from_pretrained(model_name)
            self._embedding_dim = int(getattr(self._vision_model, "dim", 128))
            return

        if self.vision_backend == "openclip":
            import open_clip

            model_name = self.settings.vision.openclip_model
            pretrained = self.settings.vision.openclip_pretrained
            logger.info(
                "Loading OpenCLIP model '%s' (%s) on %s",
                model_name,
                pretrained,
                self.device,
            )
            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
                device=self.device,
            )
            self._vision_model = model.eval()
            self._clip_preprocess = preprocess
            self._clip_tokenizer = open_clip.get_tokenizer(model_name)

            with torch.inference_mode():
                probe_tokens = self._clip_tokenizer(["probe"]).to(self.device)
                probe_features = self._vision_model.encode_text(probe_tokens)
                self._embedding_dim = int(probe_features.shape[-1])
            return

        raise ValueError(f"Unsupported vision_backend: {self.vision_backend}")

    def _load_sparse_backend(self) -> None:
        from fastembed import SparseTextEmbedding

        sparse_model_name = self.settings.retrieval.sparse_model
        logger.info("Loading FastEmbed sparse model '%s'", sparse_model_name)
        self._sparse_model = SparseTextEmbedding(model_name=sparse_model_name)

    @torch.inference_mode()
    def embed_images(
        self, images: list[Image.Image]
    ) -> list[list[float]] | list[list[list[float]]]:
        """Embed a batch of PIL page images into visual vectors."""
        if not images:
            return []

        if self.vision_backend == "colpali":
            batch = self._vision_processor.process_images(images).to(self.device)
            embeddings = self._vision_model(**batch)
            return [emb.float().cpu().tolist() for emb in embeddings]

        tensors = torch.stack([self._clip_preprocess(img) for img in images]).to(self.device)
        features = self._vision_model.encode_image(tensors)
        features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return features.float().cpu().tolist()

    def embed_image_paths(
        self, image_paths: list[Path]
    ) -> list[list[float]] | list[list[list[float]]]:
        """Load page images from disk as RGB and embed them."""
        loaded: list[Image.Image] = []
        try:
            for path in image_paths:
                with Image.open(path) as img:
                    loaded.append(img.convert("RGB"))
            return self.embed_images(loaded)
        finally:
            for img in loaded:
                img.close()

    @torch.inference_mode()
    def embed_queries(
        self, queries: list[str]
    ) -> list[list[float]] | list[list[list[float]]]:
        """Embed text queries into the shared visual-language space."""
        if not queries:
            return []

        if self.vision_backend == "colpali":
            batch = self._vision_processor.process_queries(queries).to(self.device)
            embeddings = self._vision_model(**batch)
            return [emb.float().cpu().tolist() for emb in embeddings]

        tokens = self._clip_tokenizer(queries).to(self.device)
        features = self._vision_model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return features.float().cpu().tolist()

    def embed_sparse_texts(self, texts: list[str]) -> list[SparseEmbedding]:
        """Generate BM25 sparse lexical vectors for document page texts."""
        if not texts:
            return []
        sanitized = [text if text.strip() else " " for text in texts]
        raw_vectors = list(self._sparse_model.embed(sanitized))
        return [
            SparseEmbedding(
                indices=vec.indices.tolist(),
                values=vec.values.tolist(),
            )
            for vec in raw_vectors
        ]

    def embed_sparse_queries(self, queries: list[str]) -> list[SparseEmbedding]:
        """Generate BM25 sparse lexical vectors for search query strings."""
        if not queries:
            return []
        sanitized = [q if q.strip() else " " for q in queries]
        if hasattr(self._sparse_model, "query_embed"):
            raw_vectors = list(self._sparse_model.query_embed(sanitized))
        else:
            raw_vectors = list(self._sparse_model.embed(sanitized))
        return [
            SparseEmbedding(
                indices=vec.indices.tolist(),
                values=vec.values.tolist(),
            )
            for vec in raw_vectors
        ]
