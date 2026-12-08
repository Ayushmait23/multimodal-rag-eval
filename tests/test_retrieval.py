"""Unit tests for Phase 3 Hybrid RRF Retrieval and Self-Correcting LangGraph RAG."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import fitz
from PIL import Image
from qdrant_client import QdrantClient

from src.config import Settings
from src.generation.graph import build_rag_graph, run_rag_pipeline
from src.ingestion.indexer import QdrantHybridIndexer
from src.ingestion.pdf_renderer import PDFProcessor
from src.ingestion.vision_embedder import SparseEmbedding
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievedPage


class _StubHybridEmbedder:
    """Deterministic OpenCLIP + BM25 test double for Qdrant Prefetch + RRF tests."""

    vision_backend = "openclip"

    @property
    def is_multivector(self) -> bool:
        return False

    @property
    def embedding_dim(self) -> int:
        return 4

    def embed_image_paths(self, image_paths: list[Path]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for idx, path in enumerate(image_paths):
            with Image.open(path) as img:
                img.verify()
            vectors.append([1.0, 0.0, 0.0, 0.0] if idx == 0 else [0.0, 1.0, 0.0, 0.0])
        return vectors

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        return [
            [1.0, 0.0, 0.0, 0.0] if "revenue" in q.lower() else [0.0, 1.0, 0.0, 0.0]
            for q in queries
        ]

    def embed_sparse_texts(self, texts: list[str]) -> list[SparseEmbedding]:
        out: list[SparseEmbedding] = []
        for text in texts:
            if "revenue" in text.lower():
                out.append(SparseEmbedding(indices=[1, 2], values=[1.0, 0.6]))
            else:
                out.append(SparseEmbedding(indices=[3, 4], values=[1.0, 0.6]))
        return out

    def embed_sparse_queries(self, queries: list[str]) -> list[SparseEmbedding]:
        return self.embed_sparse_texts(queries)


class _MockVLMHappyPath:
    """Mocks VLM calls where page 1 passes grading and verification succeeds."""

    def grade_page(self, query: str, page: RetrievedPage) -> bool:
        return page.page_number == 1

    def rewrite_query(self, query: str) -> str:
        return f"{query} consolidated revenue 10-K"

    def generate_answer(self, query: str, pages: list[RetrievedPage]) -> str:
        p = pages[0]
        return f"FY2025 consolidated revenue reached $42.5B [{p.doc_name}, p. {p.page_number}]."

    def verify_answer(
        self, query: str, answer: str, pages: list[RetrievedPage]
    ) -> dict[str, Any]:
        return {"is_grounded": True, "unverified_claims": [], "notes": "All figures verified."}


class _MockVLMRewriteBranch:
    """Mocks VLM calls where first retrieval fails grading, triggering rewrite_query -> retrieve."""

    def __init__(self) -> None:
        self.rewrite_called = False

    def grade_page(self, query: str, page: RetrievedPage) -> bool:
        # Reject all pages until the query has been rewritten with 'revenue'
        return "revenue" in query.lower() and page.page_number == 1

    def rewrite_query(self, query: str) -> str:
        self.rewrite_called = True
        return "FY2025 consolidated revenue table"

    def generate_answer(self, query: str, pages: list[RetrievedPage]) -> str:
        p = pages[0]
        return f"Revenue was $42.5B [{p.doc_name}, p. {p.page_number}]."

    def verify_answer(
        self, query: str, answer: str, pages: list[RetrievedPage]
    ) -> dict[str, Any]:
        return {"is_grounded": True, "unverified_claims": [], "notes": "Verified after retry."}


class _MockVLMHallucinationFlag:
    """Mocks VLM verifier detecting an unverified numeric claim."""

    def grade_page(self, query: str, page: RetrievedPage) -> bool:
        return True

    def rewrite_query(self, query: str) -> str:
        return query

    def generate_answer(self, query: str, pages: list[RetrievedPage]) -> str:
        p = pages[0]
        return f"Revenue was $99.9B [{p.doc_name}, p. {p.page_number}]."

    def verify_answer(
        self, query: str, answer: str, pages: list[RetrievedPage]
    ) -> dict[str, Any]:
        return {
            "is_grounded": False,
            "unverified_claims": ["$99.9B does not match $42.5B on page 1"],
            "notes": "Numeric mismatch detected.",
        }


def _seed_in_memory_qdrant(tmp_path: Path) -> tuple[Settings, HybridRetriever]:
    pdf_path = tmp_path / "acme_10k.pdf"
    doc = fitz.open()
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((50, 50), "FY2025 Consolidated Revenue: $42.5B")
    p2 = doc.new_page(width=612, height=792)
    p2.insert_text((50, 50), "Thermal Operating Limits: 105 C max junction temp")
    doc.save(pdf_path)
    doc.close()

    settings = Settings(_env_file=None)
    pages = PDFProcessor(settings=settings, output_dir=tmp_path / "images").process_pdf(pdf_path)

    client = QdrantClient(":memory:")
    embedder = _StubHybridEmbedder()
    indexer = QdrantHybridIndexer(settings=settings, client=client, embedder=embedder)
    indexer.upsert_pages(pages)

    retriever = HybridRetriever(settings=settings, client=client, embedder=embedder)
    return settings, retriever


def test_hybrid_rrf_retrieval_ranks_matching_page_first(tmp_path: Path) -> None:
    _, retriever = _seed_in_memory_qdrant(tmp_path)

    results = retriever.retrieve("What was FY2025 consolidated revenue?", top_k=2)

    assert len(results) == 2
    assert results[0].doc_name == "acme_10k.pdf"
    assert results[0].page_number == 1
    assert results[0].score > 0.0
    assert results[0].image_path.exists()
    assert "Consolidated Revenue" in results[0].extracted_text


def test_langgraph_happy_path_and_latency_tracking(tmp_path: Path) -> None:
    settings, retriever = _seed_in_memory_qdrant(tmp_path)

    result = run_rag_pipeline(
        question="What was FY2025 revenue?",
        retriever=retriever,
        vlm_client=_MockVLMHappyPath(),
        settings=settings,
    )

    assert result["retry_count"] == 0
    assert result["is_grounded"] is True
    assert "[acme_10k.pdf, p. 1]" in result["answer"]
    assert "acme_10k.pdf, p. 1" in result["cited_pages"]
    assert len(result["graded_pages"]) == 1
    for node in ("retrieve", "grade_documents", "generate", "verify_hallucination"):
        assert node in result["latencies_ms"]
        assert result["latencies_ms"][node] >= 0.0


def test_langgraph_query_rewrite_fallback_branch(tmp_path: Path) -> None:
    settings, retriever = _seed_in_memory_qdrant(tmp_path)
    vlm = _MockVLMRewriteBranch()
    graph = build_rag_graph(retriever=retriever, vlm_client=vlm, settings=settings)

    result = graph.invoke(
        {
            "question": "How much top-line sales did Acme make?",
            "current_query": "How much top-line sales did Acme make?",
            "retry_count": 0,
            "latencies_ms": {},
        }
    )

    assert vlm.rewrite_called is True
    assert result["retry_count"] == 1
    assert result["current_query"] == "FY2025 consolidated revenue table"
    assert "rewrite_query" in result["latencies_ms"]
    assert result["is_grounded"] is True
    assert "$42.5B" in result["answer"]


def test_langgraph_flags_hallucination_claims(tmp_path: Path) -> None:
    settings, retriever = _seed_in_memory_qdrant(tmp_path)

    result = run_rag_pipeline(
        question="What was FY2025 revenue?",
        retriever=retriever,
        vlm_client=_MockVLMHallucinationFlag(),
        settings=settings,
    )

    assert result["is_grounded"] is False
    assert len(result["unverified_claims"]) == 1
    assert "Hallucination Audit Warning" in result["answer"]
