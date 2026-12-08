"""Generate a multi-hop visual/tabular golden QA dataset from indexed PDF page images."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import re
from pathlib import Path
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field

from src.config import Settings, create_qdrant_client, get_settings

logger = logging.getLogger(__name__)

IMAGE_FILENAME_RE = re.compile(r"^(?P<doc_stem>.+)_page_(?P<page_num>\d+)\.(png|jpg|jpeg)$", re.I)

QA_SYSTEM_PROMPT = """You are a senior financial analyst and technical systems reviewer building an
evaluation benchmark for a Multi-Modal RAG system over 10-K filings and technical manuals.

Given a single high-resolution page image, generate {questions_per_page} challenging, self-contained
question-and-answer pairs that require reading tables, charts, footnotes, or multi-hop numeric
comparisons on the page.

Rules:
- Every answer MUST be strictly grounded in visible values on the page.
- Prefer cross-row/column table lookups, YoY deltas, ratios, or chart readings.
- Never say "this image" or "the page shown"; name the company, metric, or table directly.
- Return ONLY a JSON object with schema:
  {{"qa_pairs": [{{"question": "...", "ground_truth_answer": "..."}}]}}
"""


class GoldenSample(BaseModel):
    """Single golden evaluation item for visual retrieval and RAGAS scoring."""

    question: str = Field(..., min_length=5)
    ground_truth_answer: str = Field(..., min_length=1)
    expected_doc_name: str = Field(..., min_length=1)
    expected_page_number: int = Field(..., ge=1)


class CandidatePage(BaseModel):
    """Candidate page image scored by table and numeric density."""

    doc_name: str
    page_number: int
    image_path: Path
    extracted_text: str = ""
    density_score: float = 0.0


def compute_table_numeric_density(text: str) -> float:
    """Score a page's suitability for complex tabular/chart QA using table & numeric density."""
    if not text or not text.strip():
        return 0.0

    tokens = text.split()
    total_tokens = max(len(tokens), 1)
    pipe_count = text.count("|")
    numeric_matches = re.findall(r"(?:\$|€|£)?\d+(?:[.,]\d+)?%?", text)
    currency_pct_matches = re.findall(r"(?:\$|€|£)\d+|\d+(?:\.\d+)?%", text)
    table_headers = len(re.findall(r"###\s*Table\s+\d+", text, flags=re.I))

    numeric_ratio = len(numeric_matches) / total_tokens
    return (
        (pipe_count * 0.4)
        + (len(currency_pct_matches) * 1.5)
        + (table_headers * 5.0)
        + (numeric_ratio * 20.0)
    )


def _parse_doc_and_page_from_filename(image_path: Path) -> tuple[str, int]:
    """Parse (doc_name, page_number) from '{doc_id}_page_{page_num}.png'."""
    match = IMAGE_FILENAME_RE.match(image_path.name)
    if not match:
        return f"{image_path.stem}.pdf", 1
    return f"{match.group('doc_stem')}.pdf", int(match.group("page_num"))


def _fetch_qdrant_payload_index(settings: Settings) -> dict[str, dict[str, Any]]:
    """Optionally load page payloads from Qdrant keyed by resolved image filename."""
    payload_by_name: dict[str, dict[str, Any]] = {}
    client = create_qdrant_client(settings, timeout=3.0)
    try:
        if not client.collection_exists(settings.retrieval.collection_name):
            return payload_by_name
        offset = None
        while True:
            records, offset = client.scroll(
                collection_name=settings.retrieval.collection_name,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for rec in records:
                payload = rec.payload or {}
                img_path = payload.get("image_path")
                if img_path:
                    payload_by_name[Path(str(img_path)).name] = payload
            if offset is None:
                break
    except Exception as exc:
        logger.warning(
            "Qdrant unavailable for text density lookup (%s); using image fallback.", exc
        )
    finally:
        client.close()
    return payload_by_name


def discover_and_rank_pages(
    images_dir: Path,
    settings: Settings | None = None,
) -> list[CandidatePage]:
    """Discover rendered page PNGs and rank them by table/numeric density descending."""
    cfg = settings or get_settings()
    images_dir = Path(images_dir)
    if not images_dir.exists():
        raise FileNotFoundError(f"Processed images directory not found: {images_dir}")

    image_files = sorted(
        p for p in images_dir.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not image_files:
        raise FileNotFoundError(f"No page images found under: {images_dir}")

    payload_lookup = _fetch_qdrant_payload_index(cfg)
    candidates: list[CandidatePage] = []

    for img_path in image_files:
        payload = payload_lookup.get(img_path.name, {})
        fallback_doc, fallback_page = _parse_doc_and_page_from_filename(img_path)
        doc_name = str(payload.get("doc_name") or fallback_doc)
        page_number = int(payload.get("page_number") or fallback_page)
        extracted_text = str(payload.get("extracted_text") or "")

        density = compute_table_numeric_density(extracted_text)
        # Fallback tie-breaker using file size (dense tables/charts compress larger)
        if density == 0.0:
            density = img_path.stat().st_size / 1_000_000.0

        candidates.append(
            CandidatePage(
                doc_name=doc_name,
                page_number=page_number,
                image_path=img_path,
                extracted_text=extracted_text,
                density_score=density,
            )
        )

    candidates.sort(key=lambda c: (-c.density_score, c.doc_name, c.page_number))
    return candidates


def _encode_image_base64(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")


def _generate_qa_for_page(
    client: OpenAI,
    page: CandidatePage,
    vlm_model: str,
    questions_per_page: int = 2,
) -> list[GoldenSample]:
    """Send a page image to a VLM and parse structured QA pairs."""
    b64_img = _encode_image_base64(page.image_path)
    mime = "image/jpeg" if page.image_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"

    user_content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Document: {page.doc_name} (Page {page.page_number}). "
                f"Generate {questions_per_page} challenging visual/tabular QA pairs."
            ),
        },
        {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64_img}", "detail": "high"},
        },
    ]

    response = client.chat.completions.create(
        model=vlm_model,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": QA_SYSTEM_PROMPT.format(questions_per_page=questions_per_page),
            },
            {"role": "user", "content": user_content},
        ],
    )
    raw_content = response.choices[0].message.content or "{}"
    parsed = json.loads(raw_content)
    pairs = parsed.get("qa_pairs", [])

    samples: list[GoldenSample] = []
    for item in pairs:
        q = str(item.get("question", "")).strip()
        a = str(item.get("ground_truth_answer", "")).strip()
        if q and a:
            samples.append(
                GoldenSample(
                    question=q,
                    ground_truth_answer=a,
                    expected_doc_name=page.doc_name,
                    expected_page_number=page.page_number,
                )
            )
    return samples


def generate_golden_dataset(
    images_dir: Path | None = None,
    output_path: Path = Path("data/golden_dataset.json"),
    num_samples: int = 20,
    questions_per_page: int = 2,
    settings: Settings | None = None,
    openai_client: OpenAI | None = None,
) -> list[GoldenSample]:
    """Sample high-density pages, generate VLM QA pairs, and write data/golden_dataset.json."""
    cfg = settings or get_settings()
    src_dir = Path(images_dir or cfg.paths.processed_images_dir)

    candidates = discover_and_rank_pages(src_dir, settings=cfg)
    api_key = cfg.openai_api_key.get_secret_value() if cfg.openai_api_key else None
    client = openai_client or OpenAI(api_key=api_key)

    dataset: list[GoldenSample] = []
    for page in candidates:
        if len(dataset) >= num_samples:
            break
        remaining = num_samples - len(dataset)
        ask_count = min(questions_per_page, remaining)
        logger.info(
            "Generating %d QA pair(s) for %s page %d (density=%.2f)",
            ask_count,
            page.doc_name,
            page.page_number,
            page.density_score,
        )
        page_samples = _generate_qa_for_page(
            client=client,
            page=page,
            vlm_model=cfg.generation.vlm_model,
            questions_per_page=ask_count,
        )
        dataset.extend(page_samples[:remaining])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps([s.model_dump() for s in dataset], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Saved %d golden QA samples to %s", len(dataset), output_path)
    return dataset


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate data/golden_dataset.json from processed PDF page images."
    )
    parser.add_argument(
        "--images_dir",
        type=Path,
        default=None,
        help="Directory containing rendered page images (defaults to paths.processed_images_dir).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/golden_dataset.json"),
        help="Output JSON path for the golden evaluation dataset.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=20,
        help="Target number of golden QA pairs to generate (recommended: 15-25).",
    )
    parser.add_argument(
        "--questions_per_page",
        type=int,
        default=2,
        help="Number of QA pairs to generate per sampled page.",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = build_arg_parser().parse_args()
    generate_golden_dataset(
        images_dir=args.images_dir,
        output_path=args.output,
        num_samples=args.num_samples,
        questions_per_page=args.questions_per_page,
    )


if __name__ == "__main__":
    main()
