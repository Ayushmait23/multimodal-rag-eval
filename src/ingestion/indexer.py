"""Qdrant hybrid (visual + BM25) collection setup, batch upserting, and CLI entrypoint."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    MultiVectorComparator,
    MultiVectorConfig,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from src.config import Settings, create_qdrant_client, get_settings
from src.ingestion.pdf_renderer import PageDocument, PDFProcessor
from src.ingestion.vision_embedder import MultiModalEmbedder, SparseEmbedding

logger = logging.getLogger(__name__)

VISUAL_VECTOR_NAME = "visual"
BM25_VECTOR_NAME = "bm25"


class EmbedderProtocol(Protocol):
    """Protocol implemented by MultiModalEmbedder and lightweight unit-test doubles."""

    vision_backend: str

    @property
    def is_multivector(self) -> bool: ...

    @property
    def embedding_dim(self) -> int: ...

    def embed_image_paths(
        self, image_paths: list[Path]
    ) -> list[list[float]] | list[list[list[float]]]: ...

    def embed_sparse_texts(self, texts: list[str]) -> list[SparseEmbedding]: ...


class IndexingSummary(BaseModel):
    """Metrics returned after a hybrid ingestion run."""

    collection_name: str
    vision_backend: str
    documents_processed: int
    pages_indexed: int


class QdrantHybridIndexer:
    """Manages Qdrant hybrid collections ('visual' + 'bm25') and batch page upserts."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: QdrantClient | None = None,
        embedder: EmbedderProtocol | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.collection_name = self.settings.retrieval.collection_name
        self.client = client or create_qdrant_client(self.settings)
        self.embedder = embedder or MultiModalEmbedder(settings=self.settings)

    def ensure_collection(self) -> bool:
        """Create the Qdrant collection with 'visual' and 'bm25' vector spaces if absent."""
        if self.client.collection_exists(self.collection_name):
            logger.info("Qdrant collection '%s' already exists.", self.collection_name)
            return False

        if self.embedder.is_multivector:
            visual_params = VectorParams(
                size=self.embedder.embedding_dim,
                distance=Distance.COSINE,
                multivector_config=MultiVectorConfig(
                    comparator=MultiVectorComparator.MAX_SIM
                ),
            )
        else:
            visual_params = VectorParams(
                size=self.embedder.embedding_dim,
                distance=Distance.COSINE,
            )

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={VISUAL_VECTOR_NAME: visual_params},
            sparse_vectors_config={
                BM25_VECTOR_NAME: SparseVectorParams(modifier=Modifier.IDF)
            },
        )
        logger.info(
            "Created Qdrant collection '%s' (backend=%s, dim=%d, multivector=%s).",
            self.collection_name,
            self.embedder.vision_backend,
            self.embedder.embedding_dim,
            self.embedder.is_multivector,
        )
        return True

    def upsert_pages(self, pages: list[PageDocument], batch_size: int = 8) -> int:
        """Embed and batch-upsert PageDocument records into Qdrant."""
        if not pages:
            logger.warning("No pages provided for indexing.")
            return 0

        self.ensure_collection()
        total = len(pages)
        indexed = 0

        for start in range(0, total, batch_size):
            batch = pages[start : start + batch_size]
            visual_vectors = self.embedder.embed_image_paths([p.image_path for p in batch])
            sparse_vectors = self.embedder.embed_sparse_texts([p.extracted_text for p in batch])

            points: list[PointStruct] = []
            for page, v_vec, s_vec in zip(batch, visual_vectors, sparse_vectors, strict=True):
                points.append(
                    PointStruct(
                        id=page.page_id,
                        vector={
                            VISUAL_VECTOR_NAME: v_vec,
                            BM25_VECTOR_NAME: SparseVector(
                                indices=s_vec.indices,
                                values=s_vec.values,
                            ),
                        },
                        payload={
                            "doc_name": page.doc_name,
                            "page_number": page.page_number,
                            "image_path": str(page.image_path),
                            "extracted_text": page.extracted_text,
                        },
                    )
                )

            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
            indexed += len(points)
            logger.info(
                "Indexed batch %d-%d of %d pages into '%s'.",
                start + 1,
                indexed,
                total,
                self.collection_name,
            )

        return indexed

    def index_pdf_dir(self, pdf_dir: Path, batch_size: int = 8) -> IndexingSummary:
        """Render all PDFs in pdf_dir and index them into Qdrant."""
        processor = PDFProcessor(settings=self.settings)
        pages = processor.process_directory(pdf_dir)
        indexed = self.upsert_pages(pages, batch_size=batch_size)
        unique_docs = len({p.doc_name for p in pages})
        return IndexingSummary(
            collection_name=self.collection_name,
            vision_backend=self.embedder.vision_backend,
            documents_processed=unique_docs,
            pages_indexed=indexed,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Render PDFs to page images and upsert hybrid visual + BM25 vectors into Qdrant."
        )
    )
    parser.add_argument(
        "--pdf_dir",
        type=Path,
        default=None,
        help="Directory containing input PDFs (defaults to paths.raw_pdfs_dir in config.yaml).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Number of PDF pages to embed and upsert per batch.",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = build_arg_parser().parse_args()
    settings = get_settings()
    pdf_dir = args.pdf_dir or settings.paths.raw_pdfs_dir

    indexer = QdrantHybridIndexer(settings=settings)
    summary = indexer.index_pdf_dir(pdf_dir=pdf_dir, batch_size=args.batch_size)
    logger.info("Phase 2 ingestion complete: %s", summary.model_dump_json())


if __name__ == "__main__":
    main()
