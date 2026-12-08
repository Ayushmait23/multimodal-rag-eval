"""Unit tests for Phase 5 FastAPI endpoints (/health, /ingest, /query)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import (
    app,
    get_app_settings,
    get_health_checker,
    get_ingestor,
    get_query_runner,
)
from src.config import Settings
from src.retrieval.hybrid_retriever import RetrievedPage


def test_health_endpoint_reports_qdrant_and_backend() -> None:
    app.dependency_overrides[get_app_settings] = lambda: Settings(_env_file=None)
    app.dependency_overrides[get_health_checker] = lambda: (lambda _cfg: True)
    try:
        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["qdrant_connected"] is True
        assert body["vision_backend"] == "colpali"
    finally:
        app.dependency_overrides.clear()


def test_ingest_endpoint_accepts_pdf_and_returns_page_count(tmp_path: Path) -> None:
    settings = Settings(_env_file=None)
    settings = settings.model_copy(
        update={
            "paths": settings.paths.model_copy(
                update={
                    "raw_pdfs_dir": tmp_path / "raw_pdfs",
                    "processed_images_dir": tmp_path / "processed_images",
                }
            )
        }
    )
    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_ingestor] = lambda: (lambda _path, _cfg: 3)
    try:
        client = TestClient(app)
        resp = client.post(
            "/ingest",
            files={"file": ("sample_10k.pdf", b"%PDF-1.4 fake bytes", "application/pdf")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["doc_name"] == "sample_10k.pdf"
        assert body["pages_indexed"] == 3
        assert (tmp_path / "raw_pdfs" / "sample_10k.pdf").exists()
    finally:
        app.dependency_overrides.clear()


def test_query_endpoint_returns_citations_pages_and_latencies() -> None:
    def _fake_runner(query: str, top_k: int, _cfg: Settings) -> dict:
        return {
            "answer": f"Revenue was $42.5B for '{query}' [acme_10k.pdf, p. 1].",
            "cited_pages": ["acme_10k.pdf, p. 1"],
            "retrieved_pages": [
                RetrievedPage(
                    page_id="uuid-1",
                    score=0.875,
                    doc_name="acme_10k.pdf",
                    page_number=1,
                    image_path=Path("data/processed_images/acme_10k_page_1.png"),
                    extracted_text="Revenue: $42.5B",
                )
            ],
            "latencies_ms": {"retrieve": 25.4, "generate": 410.2},
            "is_grounded": True,
            "retry_count": 0,
        }

    app.dependency_overrides[get_app_settings] = lambda: Settings(_env_file=None)
    app.dependency_overrides[get_query_runner] = lambda: _fake_runner
    try:
        client = TestClient(app)
        resp = client.post("/query", json={"query": "What was FY2025 revenue?", "top_k": 5})
        assert resp.status_code == 200
        body = resp.json()
        assert "$42.5B" in body["answer"]
        assert body["citations"] == ["acme_10k.pdf, p. 1"]
        assert len(body["retrieved_pages"]) == 1
        assert body["retrieved_pages"][0]["page_number"] == 1
        assert body["latency_ms"]["retrieve"] == 25.4
    finally:
        app.dependency_overrides.clear()
