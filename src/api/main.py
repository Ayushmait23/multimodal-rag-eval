"""FastAPI backend exposing health, PDF ingestion, and LangGraph RAG query endpoints."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.config import Settings, create_qdrant_client, get_settings
from src.generation.graph import run_rag_pipeline
from src.ingestion.indexer import QdrantHybridIndexer
from src.ingestion.pdf_renderer import PDFProcessor

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Multimodal RAG Evaluation API",
    version="0.1.0",
    description=(
        "Production API for visual + BM25 hybrid PDF ingestion and "
        "self-correcting LangGraph VLM question answering."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    qdrant_connected: bool
    qdrant_url: str
    collection_name: str
    vision_backend: str
    vlm_model: str


class IngestResponse(BaseModel):
    doc_name: str
    pages_indexed: int
    collection_name: str
    vision_backend: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, description="User question about indexed PDFs.")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of pages to retrieve.")


class RetrievedPageDTO(BaseModel):
    doc_name: str
    page_number: int
    score: float
    image_path: str
    image_filename: str
    extracted_text: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    retrieved_pages: list[RetrievedPageDTO]
    latency_ms: dict[str, float]
    is_grounded: bool
    retry_count: int


def get_app_settings() -> Settings:
    return get_settings()


def check_qdrant_health(settings: Settings) -> bool:
    client = create_qdrant_client(settings, timeout=2.0)
    try:
        client.get_collections()
        return True
    except Exception as exc:
        logger.warning("Qdrant health check failed: %s", exc)
        return False
    finally:
        client.close()


def ingest_pdf_file(pdf_path: Path, settings: Settings) -> int:
    processor = PDFProcessor(settings=settings)
    pages = processor.process_pdf(pdf_path)
    indexer = QdrantHybridIndexer(settings=settings)
    return indexer.upsert_pages(pages)


def execute_rag_query(query: str, top_k: int, settings: Settings) -> dict[str, Any]:
    updated_retrieval = settings.retrieval.model_copy(update={"top_k": top_k})
    scoped_settings = settings.model_copy(update={"retrieval": updated_retrieval})
    return dict(run_rag_pipeline(question=query, settings=scoped_settings))


def get_health_checker() -> Callable[[Settings], bool]:
    return check_qdrant_health


def get_ingestor() -> Callable[[Path, Settings], int]:
    return ingest_pdf_file


def get_query_runner() -> Callable[[str, int, Settings], dict[str, Any]]:
    return execute_rag_query


@app.get("/health", response_model=HealthResponse)
def health(
    settings: Settings = Depends(get_app_settings),
    health_checker: Callable[[Settings], bool] = Depends(get_health_checker),
) -> HealthResponse:
    connected = health_checker(settings)
    return HealthResponse(
        status="ok" if connected else "degraded",
        qdrant_connected=connected,
        qdrant_url=settings.qdrant_url,
        collection_name=settings.retrieval.collection_name,
        vision_backend=settings.vision.vision_backend,
        vlm_model=settings.generation.vlm_model,
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_app_settings),
    ingestor: Callable[[Path, Settings], int] = Depends(get_ingestor),
) -> IngestResponse:
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    raw_dir = settings.paths.raw_pdfs_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    destination = raw_dir / filename

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
    destination.write_bytes(payload)

    try:
        pages_indexed = ingestor(destination, settings)
    except Exception as exc:
        logger.exception("PDF ingestion failed for %s", filename)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    return IngestResponse(
        doc_name=filename,
        pages_indexed=pages_indexed,
        collection_name=settings.retrieval.collection_name,
        vision_backend=settings.vision.vision_backend,
    )


@app.post("/query", response_model=QueryResponse)
def query_rag(
    request: QueryRequest,
    settings: Settings = Depends(get_app_settings),
    runner: Callable[[str, int, Settings], dict[str, Any]] = Depends(get_query_runner),
) -> QueryResponse:
    try:
        result = runner(request.query, request.top_k, settings)
    except Exception as exc:
        logger.exception("RAG query execution failed")
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc

    raw_pages = result.get("retrieved_pages") or []
    pages_dto: list[RetrievedPageDTO] = []
    for p in raw_pages:
        data = p.model_dump() if hasattr(p, "model_dump") else dict(p)
        img_path = str(data.get("image_path", ""))
        pages_dto.append(
            RetrievedPageDTO(
                doc_name=str(data.get("doc_name", "unknown.pdf")),
                page_number=int(data.get("page_number", 1)),
                score=float(data.get("score", 0.0)),
                image_path=img_path,
                image_filename=Path(img_path).name if img_path else "",
                extracted_text=str(data.get("extracted_text", "")),
            )
        )

    return QueryResponse(
        answer=str(result.get("answer", "")),
        citations=list(result.get("cited_pages") or []),
        retrieved_pages=pages_dto,
        latency_ms=dict(result.get("latencies_ms") or {}),
        is_grounded=bool(result.get("is_grounded", True)),
        retry_count=int(result.get("retry_count", 0)),
    )


@app.get("/images/{filename}")
def get_processed_image(
    filename: str,
    settings: Settings = Depends(get_app_settings),
) -> FileResponse:
    safe_name = Path(filename).name
    img_path = settings.paths.processed_images_dir / safe_name
    if not img_path.exists() or not img_path.is_file():
        raise HTTPException(status_code=404, detail=f"Image not found: {safe_name}")
    return FileResponse(img_path)
