"""Hybrid visual + BM25 retrieval using Qdrant Prefetch and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models

from src.config import Settings, create_qdrant_client, get_settings
from src.ingestion.indexer import BM25_VECTOR_NAME, VISUAL_VECTOR_NAME
from src.ingestion.vision_embedder import MultiModalEmbedder, SparseEmbedding

logger = logging.getLogger(__name__)


class QueryEmbedderProtocol(Protocol):
    """Minimal embedder protocol required by HybridRetriever (enables test doubles)."""

    def embed_queries(
        self, queries: list[str]
    ) -> list[list[float]] | list[list[list[float]]]: ...

    def embed_sparse_queries(self, queries: list[str]) -> list[SparseEmbedding]: ...


class RetrievedPage(BaseModel):
    """Structured multimodal page returned by Qdrant RRF hybrid retrieval."""

    page_id: str = Field(..., description="Qdrant point ID (deterministic UUID5).")
    score: float = Field(..., description="Reciprocal Rank Fusion (RRF) score.")
    doc_name: str = Field(..., description="Source PDF filename.")
    page_number: int = Field(..., ge=1, description="1-indexed page number.")
    image_path: Path = Field(..., description="Path to rendered page PNG image.")
    extracted_text: str = Field(default="", description="Extracted raw text and Markdown tables.")


class HybridRetriever:
    """Executes Qdrant Prefetch ('visual' + 'bm25') fused via Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: QdrantClient | None = None,
        embedder: QueryEmbedderProtocol | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.collection_name = self.settings.retrieval.collection_name
        self.default_top_k = self.settings.retrieval.top_k
        self.client = client or create_qdrant_client(self.settings)
        self.embedder = embedder or MultiModalEmbedder(settings=self.settings)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        prefetch_multiplier: int = 3,
    ) -> list[RetrievedPage]:
        """Retrieve top-K pages combining visual similarity and BM25 lexical match via RRF."""
        if not query or not query.strip():
            return []

        k = top_k if top_k is not None else self.default_top_k
        prefetch_limit = max(k * prefetch_multiplier, k)

        visual_query = self.embedder.embed_queries([query])[0]
        sparse_emb = self.embedder.embed_sparse_queries([query])[0]
        sparse_query = models.SparseVector(
            indices=sparse_emb.indices,
            values=sparse_emb.values,
        )

        logger.info(
            "Running Qdrant hybrid RRF query on '%s' (top_k=%d, prefetch=%d)",
            self.collection_name,
            k,
            prefetch_limit,
        )

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=visual_query,
                    using=VISUAL_VECTOR_NAME,
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=sparse_query,
                    using=BM25_VECTOR_NAME,
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k,
            with_payload=True,
        )

        results: list[RetrievedPage] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                RetrievedPage(
                    page_id=str(point.id),
                    score=float(point.score or 0.0),
                    doc_name=str(payload.get("doc_name", "unknown.pdf")),
                    page_number=int(payload.get("page_number", 1)),
                    image_path=Path(str(payload.get("image_path", ""))),
                    extracted_text=str(payload.get("extracted_text", "")),
                )
            )

        return results
