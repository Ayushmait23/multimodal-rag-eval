"""PDF-to-image rendering and text/table extraction using PyMuPDF (fitz)."""

from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path

import fitz  # PyMuPDF
from pydantic import BaseModel, Field

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

PAGE_ID_NAMESPACE = uuid.UUID("7f3c8e2a-9b41-4a7e-8c1d-5e2a9b414a7e")


class PageDocument(BaseModel):
    """Structured representation of a rendered PDF page and its extracted text/tables."""

    page_id: str = Field(..., description="Deterministic UUID5 based on filename and page number.")
    doc_name: str = Field(..., description="Original PDF filename.")
    page_number: int = Field(..., ge=1, description="1-indexed page number.")
    image_path: Path = Field(..., description="Path to the rendered page PNG image.")
    extracted_text: str = Field(
        default="",
        description="Combined raw page text and Markdown-formatted tables for BM25 indexing.",
    )


def make_page_id(doc_name: str, page_number: int) -> str:
    """Generate a deterministic UUID5 from the PDF filename and 1-indexed page number."""
    return str(uuid.uuid5(PAGE_ID_NAMESPACE, f"{doc_name}:{page_number}"))


def _sanitize_doc_id(stem: str) -> str:
    """Create a filesystem-safe document identifier from a PDF filename stem."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    return cleaned or "document"


def _table_to_markdown(table: object) -> str:
    """Convert a PyMuPDF Table object to a Markdown table string."""
    if hasattr(table, "to_markdown"):
        md = table.to_markdown()
        if isinstance(md, str) and md.strip():
            return md.strip()

    rows = table.extract() if hasattr(table, "extract") else []
    if not rows:
        return ""

    cleaned_rows = [
        [("" if cell is None else str(cell).replace("\n", " ").strip()) for cell in row]
        for row in rows
        if any(cell is not None and str(cell).strip() for cell in row)
    ]
    if not cleaned_rows:
        return ""

    header = cleaned_rows[0]
    separator = ["---"] * len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in cleaned_rows[1:]:
        padded = row + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(padded[: len(header)]) + " |")
    return "\n".join(lines)


class PDFProcessor:
    """Renders PDF pages to high-resolution PNGs and extracts paired text + Markdown tables."""

    def __init__(
        self,
        settings: Settings | None = None,
        output_dir: Path | None = None,
        dpi: int | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.dpi = dpi if dpi is not None else self.settings.ingestion.dpi
        self.output_dir = Path(output_dir or self.settings.paths.processed_images_dir)

    def _extract_page_content(self, page: fitz.Page) -> str:
        """Extract raw text and any Markdown-formatted tables detected on the page."""
        raw_text = (page.get_text("text") or "").strip()
        table_blocks: list[str] = []

        try:
            finder = page.find_tables()
            tables = getattr(finder, "tables", []) or []
            for idx, table in enumerate(tables, start=1):
                md_table = _table_to_markdown(table)
                if md_table:
                    table_blocks.append(f"### Table {idx}\n{md_table}")
        except Exception as exc:
            logger.debug("Table extraction skipped on page %d: %s", page.number + 1, exc)

        if table_blocks:
            tables_section = "\n\n".join(table_blocks)
            return f"{raw_text}\n\n{tables_section}".strip() if raw_text else tables_section
        return raw_text

    def process_pdf(self, pdf_path: Path) -> list[PageDocument]:
        """Render every page of a PDF as {doc_id}_page_{page_num}.png and return PageDocuments."""
        pdf_path = Path(pdf_path)
        if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
            raise FileNotFoundError(f"Valid PDF not found: {pdf_path}")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        doc_id = _sanitize_doc_id(pdf_path.stem)
        zoom = self.dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)

        documents: list[PageDocument] = []
        with fitz.open(pdf_path) as doc:
            logger.info(
                "Rendering '%s' (%d pages) at %d DPI into %s",
                pdf_path.name,
                len(doc),
                self.dpi,
                self.output_dir,
            )
            for page_num, page in enumerate(doc, start=1):
                pixmap = page.get_pixmap(matrix=matrix, alpha=False)
                image_path = self.output_dir / f"{doc_id}_page_{page_num}.png"
                pixmap.save(str(image_path))

                extracted_text = self._extract_page_content(page)
                documents.append(
                    PageDocument(
                        page_id=make_page_id(pdf_path.name, page_num),
                        doc_name=pdf_path.name,
                        page_number=page_num,
                        image_path=image_path,
                        extracted_text=extracted_text,
                    )
                )

        return documents

    def process_directory(self, pdf_dir: Path | None = None) -> list[PageDocument]:
        """Process all PDFs in a directory in sorted order."""
        source_dir = Path(pdf_dir or self.settings.paths.raw_pdfs_dir)
        if not source_dir.exists():
            raise FileNotFoundError(f"PDF directory not found: {source_dir}")

        pdf_files = sorted(source_dir.glob("*.pdf"))
        if not pdf_files:
            logger.warning("No PDF files found in %s", source_dir)
            return []

        all_pages: list[PageDocument] = []
        for pdf_file in pdf_files:
            all_pages.extend(self.process_pdf(pdf_file))
        return all_pages
