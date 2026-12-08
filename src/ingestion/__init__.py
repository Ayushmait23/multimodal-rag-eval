"""Phase 2: Multi-Modal PDF Ingestion & Hybrid Vector Indexing."""

from src.ingestion.indexer import (
    BM25_VECTOR_NAME,
    VISUAL_VECTOR_NAME,
    IndexingSummary,
    QdrantHybridIndexer,
)
from src.ingestion.pdf_renderer import PageDocument, PDFProcessor, make_page_id
from src.ingestion.vision_embedder import MultiModalEmbedder, SparseEmbedding

__all__ = [
    "BM25_VECTOR_NAME",
    "IndexingSummary",
    "MultiModalEmbedder",
    "PDFProcessor",
    "PageDocument",
    "QdrantHybridIndexer",
    "SparseEmbedding",
    "VISUAL_VECTOR_NAME",
    "make_page_id",
]
