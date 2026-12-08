"""Unit tests for Phase 2 PDF rendering, multi-modal embeddings, and Qdrant hybrid indexing."""

from __future__ import annotations

from pathlib import Path

import fitz
import pytest
from PIL import Image
from qdrant_client import QdrantClient
from qdrant_client.models import MultiVectorComparator

from src.config import Settings
from src.ingestion.indexer import (
    BM25_VECTOR_NAME,
    VISUAL_VECTOR_NAME,
    QdrantHybridIndexer,
)
from src.ingestion.pdf_renderer import PDFProcessor, make_page_id
from src.ingestion.vision_embedder import SparseEmbedding


class _StubOpenCLIPEmbedder:
    """Deterministic OpenCLIP-shaped embedder double (512-dim dense + BM25 sparse)."""

    vision_backend = "openclip"

    @property
    def is_multivector(self) -> bool:
        return False

    @property
    def embedding_dim(self) -> int:
        return 512

    def embed_images(self, images: list[Image.Image]) -> list[list[float]]:
        return [[1.0 / (self.embedding_dim**0.5)] * self.embedding_dim for _ in images]

    def embed_image_paths(self, image_paths: list[Path]) -> list[list[float]]:
        loaded = [Image.open(p).convert("RGB") for p in image_paths]
        try:
            return self.embed_images(loaded)
        finally:
            for img in loaded:
                img.close()

    def embed_sparse_texts(self, texts: list[str]) -> list[SparseEmbedding]:
        return [SparseEmbedding(indices=[10, 42], values=[0.75, 0.50]) for _ in texts]


class _StubColPaliEmbedder:
    """Deterministic ColPali-shaped embedder double (multi-vector 128-dim patches + BM25 sparse)."""

    vision_backend = "colpali"
    num_patches = 16

    @property
    def is_multivector(self) -> bool:
        return True

    @property
    def embedding_dim(self) -> int:
        return 128

    def embed_images(self, images: list[Image.Image]) -> list[list[list[float]]]:
        return [
            [[0.05] * self.embedding_dim for _ in range(self.num_patches)]
            for _ in images
        ]

    def embed_image_paths(self, image_paths: list[Path]) -> list[list[list[float]]]:
        loaded = [Image.open(p).convert("RGB") for p in image_paths]
        try:
            return self.embed_images(loaded)
        finally:
            for img in loaded:
                img.close()

    def embed_sparse_texts(self, texts: list[str]) -> list[SparseEmbedding]:
        return [SparseEmbedding(indices=[3, 19], values=[0.90, 0.35]) for _ in texts]


def _build_dummy_two_page_pdf(pdf_path: Path) -> Path:
    """Programmatically create a 2-page PDF with text and a drawn 3x3 financial table."""
    doc = fitz.open()

    # Page 1: Title + drawn table with grid lines so page.find_tables() detects it
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((50, 50), "FY2025 10-K Summary: Consolidated Revenue Highlights", fontsize=14)

    col_x = [50, 200, 350, 500]
    row_y = [90, 120, 150, 180]
    for y in row_y:
        p1.draw_line((col_x[0], y), (col_x[-1], y))
    for x in col_x:
        p1.draw_line((x, row_y[0]), (x, row_y[-1]))

    table_cells = [
        ["Metric", "FY2024", "FY2025"],
        ["Revenue", "$38.2B", "$42.5B"],
        ["Operating Income", "$9.8B", "$12.1B"],
    ]
    for r_idx, row in enumerate(table_cells):
        for c_idx, text in enumerate(row):
            p1.insert_text((col_x[c_idx] + 8, row_y[r_idx] + 20), text, fontsize=10)

    # Page 2: Technical manual notes
    p2 = doc.new_page(width=612, height=792)
    p2.insert_text((50, 60), "Section 4.2: Thermal Operating Limits", fontsize=14)
    p2.insert_text((50, 95), "Maximum continuous junction temperature: 105 C.", fontsize=11)

    doc.save(pdf_path)
    doc.close()
    return pdf_path


def test_pdf_renderer_images_tables_and_deterministic_ids(tmp_path: Path) -> None:
    pdf_path = _build_dummy_two_page_pdf(tmp_path / "acme_10k.pdf")
    out_dir = tmp_path / "processed_images"
    settings = Settings(_env_file=None)
    processor = PDFProcessor(settings=settings, output_dir=out_dir, dpi=200)

    pages = processor.process_pdf(pdf_path)

    assert len(pages) == 2
    assert pages[0].doc_name == "acme_10k.pdf"
    assert pages[0].page_number == 1
    assert pages[0].page_id == make_page_id("acme_10k.pdf", 1)
    assert pages[0].image_path == out_dir / "acme_10k_page_1.png"
    assert pages[1].image_path == out_dir / "acme_10k_page_2.png"
    assert pages[0].image_path.exists()
    assert pages[1].image_path.exists()

    # Verify DPI rendering dimensions (612pt * 200 / 72 = 1700px)
    with Image.open(pages[0].image_path) as img:
        assert img.size == (1700, 2200)

    # Verify text and Markdown table extraction
    assert "Consolidated Revenue Highlights" in pages[0].extracted_text
    assert "$42.5B" in pages[0].extracted_text
    assert "|" in pages[0].extracted_text
    assert "Thermal Operating Limits" in pages[1].extracted_text


def test_embedding_shapes_openclip_and_colpali(tmp_path: Path) -> None:
    pdf_path = _build_dummy_two_page_pdf(tmp_path / "shape_check.pdf")
    pages = PDFProcessor(
        settings=Settings(_env_file=None),
        output_dir=tmp_path / "images",
    ).process_pdf(pdf_path)
    image_paths = [p.image_path for p in pages]
    texts = [p.extracted_text for p in pages]

    # OpenCLIP: (batch, 512)
    clip_embedder = _StubOpenCLIPEmbedder()
    clip_vecs = clip_embedder.embed_image_paths(image_paths)
    assert len(clip_vecs) == 2
    assert len(clip_vecs[0]) == 512

    # ColPali: (batch, num_patches, 128)
    colpali_embedder = _StubColPaliEmbedder()
    colpali_vecs = colpali_embedder.embed_image_paths(image_paths)
    assert len(colpali_vecs) == 2
    assert len(colpali_vecs[0]) == 16
    assert len(colpali_vecs[0][0]) == 128

    # BM25 sparse vectors
    sparse_vecs = colpali_embedder.embed_sparse_texts(texts)
    assert len(sparse_vecs) == 2
    assert len(sparse_vecs[0].indices) == len(sparse_vecs[0].values) > 0


@pytest.mark.parametrize(
    "embedder_cls,expect_multivector",
    [
        (_StubOpenCLIPEmbedder, False),
        (_StubColPaliEmbedder, True),
    ],
)
def test_qdrant_hybrid_indexer_upsert_and_schema(
    tmp_path: Path,
    embedder_cls: type,
    expect_multivector: bool,
) -> None:
    pdf_path = _build_dummy_two_page_pdf(tmp_path / "filing.pdf")
    settings = Settings(_env_file=None)
    pages = PDFProcessor(settings=settings, output_dir=tmp_path / "images").process_pdf(pdf_path)

    client = QdrantClient(":memory:")
    indexer = QdrantHybridIndexer(
        settings=settings,
        client=client,
        embedder=embedder_cls(),
    )

    first_count = indexer.upsert_pages(pages, batch_size=1)
    # Re-upsert to verify idempotency via deterministic UUID5 page_id
    second_count = indexer.upsert_pages(pages, batch_size=2)

    assert first_count == 2
    assert second_count == 2

    info = client.get_collection(settings.retrieval.collection_name)
    assert info.points_count == 2
    assert VISUAL_VECTOR_NAME in info.config.params.vectors
    assert BM25_VECTOR_NAME in info.config.params.sparse_vectors

    visual_cfg = info.config.params.vectors[VISUAL_VECTOR_NAME]
    if expect_multivector:
        assert visual_cfg.multivector_config is not None
        assert visual_cfg.multivector_config.comparator == MultiVectorComparator.MAX_SIM
    else:
        assert visual_cfg.multivector_config is None

    records = client.retrieve(
        collection_name=settings.retrieval.collection_name,
        ids=[pages[0].page_id],
        with_payload=True,
    )
    assert len(records) == 1
    payload = records[0].payload
    assert payload["doc_name"] == "filing.pdf"
    assert payload["page_number"] == 1
    assert payload["image_path"] == str(pages[0].image_path)
    assert "Consolidated Revenue Highlights" in payload["extracted_text"]
    client.close()
