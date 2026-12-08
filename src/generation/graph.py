"""Self-correcting Multi-Modal LangGraph RAG workflow with per-node latency tracking."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from src.config import Settings, get_settings
from src.generation.prompts import (
    GROUNDED_MULTIMODAL_ANSWERER_PROMPT,
    HALLUCINATION_VERIFIER_PROMPT,
    QUERY_REWRITER_PROMPT,
    VISUAL_RELEVANCE_GRADER_PROMPT,
)
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievedPage

logger = logging.getLogger(__name__)

CITATION_RE = re.compile(r"\[([^\[\],]+,\s*p\.\s*\d+)\]")


class RAGState(TypedDict, total=False):
    """Shared state passed across LangGraph retrieval, grading, generation, and audit nodes."""

    question: str
    current_query: str
    retry_count: int
    retrieved_pages: list[RetrievedPage]
    graded_pages: list[RetrievedPage]
    answer: str
    cited_pages: list[str]
    is_grounded: bool
    unverified_claims: list[str]
    verification_notes: str
    latencies_ms: dict[str, float]


class VLMClientProtocol(Protocol):
    """Protocol for Vision-Language Model operations (enables deterministic unit tests)."""

    def grade_page(self, query: str, page: RetrievedPage) -> bool: ...

    def rewrite_query(self, query: str) -> str: ...

    def generate_answer(self, query: str, pages: list[RetrievedPage]) -> str: ...

    def verify_answer(
        self, query: str, answer: str, pages: list[RetrievedPage]
    ) -> dict[str, Any]: ...


def _encode_page_image(image_path: Path) -> str | None:
    """Base64-encode a page PNG/JPEG if it exists on disk."""
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        return None
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def _image_content_block(page: RetrievedPage) -> dict[str, Any] | None:
    b64 = _encode_page_image(page.image_path)
    if not b64:
        return None
    mime = "image/jpeg" if page.image_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"},
    }


class OpenAIVLMClient:
    """Production VLM client backed by OpenAI chat completions (e.g., gpt-4o)."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: OpenAI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        api_key = (
            self.settings.openai_api_key.get_secret_value()
            if self.settings.openai_api_key
            else None
        )
        self.client = client or OpenAI(api_key=api_key)
        self.model = self.settings.generation.vlm_model
        self.temperature = self.settings.generation.temperature
        self.max_tokens = self.settings.generation.max_tokens

    def _call_json(
        self,
        system_prompt: str,
        user_content: str | list[dict[str, Any]],
    ) -> dict[str, Any]:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        )
        raw = response.choices[0].message.content or "{}"
        return json.loads(raw)

    def grade_page(self, query: str, page: RetrievedPage) -> bool:
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Query: {query}\n"
                    f"Source: {page.doc_name}, Page {page.page_number}\n"
                    f"Extracted Text:\n{page.extracted_text[:2500]}"
                ),
            }
        ]
        img_block = _image_content_block(page)
        if img_block:
            content.append(img_block)

        parsed = self._call_json(VISUAL_RELEVANCE_GRADER_PROMPT, content)
        return str(parsed.get("relevant", "no")).strip().lower() == "yes"

    def rewrite_query(self, query: str) -> str:
        parsed = self._call_json(QUERY_REWRITER_PROMPT, f"Original query: {query}")
        rewritten = str(parsed.get("rewritten_query", "")).strip()
        return rewritten or query

    def generate_answer(self, query: str, pages: list[RetrievedPage]) -> str:
        content: list[dict[str, Any]] = [
            {"type": "text", "text": f"Question: {query}\n\nAttached Evidence Pages:"}
        ]
        for page in pages:
            content.append(
                {
                    "type": "text",
                    "text": (
                        f"--- Source: [{page.doc_name}, p. {page.page_number}] ---\n"
                        f"{page.extracted_text[:3000]}"
                    ),
                }
            )
            img_block = _image_content_block(page)
            if img_block:
                content.append(img_block)

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": GROUNDED_MULTIMODAL_ANSWERER_PROMPT},
                {"role": "user", "content": content},
            ],
        )
        return (response.choices[0].message.content or "").strip()

    def verify_answer(
        self, query: str, answer: str, pages: list[RetrievedPage]
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": f"Question: {query}\n\nDraft Answer:\n{answer}\n\nEvidence Pages:",
            }
        ]
        for page in pages:
            content.append(
                {
                    "type": "text",
                    "text": (
                        f"--- Evidence: [{page.doc_name}, p. {page.page_number}] ---\n"
                        f"{page.extracted_text[:2500]}"
                    ),
                }
            )
            img_block = _image_content_block(page)
            if img_block:
                content.append(img_block)

        parsed = self._call_json(HALLUCINATION_VERIFIER_PROMPT, content)
        return {
            "is_grounded": bool(parsed.get("is_grounded", False)),
            "unverified_claims": list(parsed.get("unverified_claims", [])),
            "notes": str(parsed.get("notes", "")),
        }


def build_rag_graph(
    retriever: HybridRetriever | None = None,
    vlm_client: VLMClientProtocol | None = None,
    settings: Settings | None = None,
):
    """Compile the self-correcting Multi-Modal RAG StateGraph."""
    cfg = settings or get_settings()
    active_retriever = retriever or HybridRetriever(settings=cfg)
    active_vlm = vlm_client or OpenAIVLMClient(settings=cfg)

    def _record_latency(state: RAGState, node_name: str, elapsed_ms: float) -> dict[str, float]:
        updated = dict(state.get("latencies_ms") or {})
        updated[node_name] = round(updated.get(node_name, 0.0) + elapsed_ms, 2)
        return updated

    def retrieve_node(state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        query = state.get("current_query") or state["question"]
        pages = active_retriever.retrieve(query=query, top_k=cfg.retrieval.top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("retrieve: %d pages in %.1f ms", len(pages), elapsed_ms)
        return {
            "current_query": query,
            "retry_count": state.get("retry_count", 0),
            "retrieved_pages": pages,
            "latencies_ms": _record_latency(state, "retrieve", elapsed_ms),
        }

    def grade_documents_node(state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        query = state.get("current_query") or state["question"]
        retrieved = state.get("retrieved_pages") or []
        relevant_pages = [page for page in retrieved if active_vlm.grade_page(query, page)]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "grade_documents: %d/%d pages relevant in %.1f ms",
            len(relevant_pages),
            len(retrieved),
            elapsed_ms,
        )
        return {
            "graded_pages": relevant_pages,
            "latencies_ms": _record_latency(state, "grade_documents", elapsed_ms),
        }

    def route_after_grading(state: RAGState) -> Literal["rewrite_query", "generate"]:
        graded = state.get("graded_pages") or []
        retries = state.get("retry_count", 0)
        if len(graded) == 0 and retries < 1:
            logger.info(
                "No relevant pages found; routing to rewrite_query (retry %d).", retries + 1
            )
            return "rewrite_query"
        return "generate"

    def rewrite_query_node(state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        current = state.get("current_query") or state["question"]
        rewritten = active_vlm.rewrite_query(current)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("rewrite_query: '%s' -> '%s' (%.1f ms)", current, rewritten, elapsed_ms)
        return {
            "current_query": rewritten,
            "retry_count": state.get("retry_count", 0) + 1,
            "latencies_ms": _record_latency(state, "rewrite_query", elapsed_ms),
        }

    def generate_node(state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        evidence_pages = state.get("graded_pages") or []
        if not evidence_pages:
            answer = (
                "Insufficient visual or tabular evidence was found in the indexed documents "
                "to answer this question reliably."
            )
            cited: list[str] = []
        else:
            answer = active_vlm.generate_answer(state["question"], evidence_pages)
            cited = list(dict.fromkeys(CITATION_RE.findall(answer)))
            if not cited:
                cited = [f"{p.doc_name}, p. {p.page_number}" for p in evidence_pages]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("generate: produced answer (%d chars) in %.1f ms", len(answer), elapsed_ms)
        return {
            "answer": answer,
            "cited_pages": cited,
            "latencies_ms": _record_latency(state, "generate", elapsed_ms),
        }

    def verify_hallucination_node(state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        evidence_pages = state.get("graded_pages") or []
        answer = state.get("answer", "")

        if not evidence_pages:
            audit = {
                "is_grounded": True,
                "unverified_claims": [],
                "notes": "No evidence pages; model abstained.",
            }
        else:
            audit = active_vlm.verify_answer(state["question"], answer, evidence_pages)

        is_grounded = bool(audit.get("is_grounded", False))
        unverified = list(audit.get("unverified_claims", []))
        notes = str(audit.get("notes", ""))

        final_answer = answer
        if not is_grounded and unverified:
            flagged = "; ".join(unverified)
            final_answer = (
                f"{answer}\n\n[Hallucination Audit Warning - Unverified Claims]: {flagged}"
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "verify_hallucination: grounded=%s, unverified=%d (%.1f ms)",
            is_grounded,
            len(unverified),
            elapsed_ms,
        )
        return {
            "answer": final_answer,
            "is_grounded": is_grounded,
            "unverified_claims": unverified,
            "verification_notes": notes,
            "latencies_ms": _record_latency(state, "verify_hallucination", elapsed_ms),
        }

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("generate", generate_node)
    graph.add_node("verify_hallucination", verify_hallucination_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "rewrite_query": "rewrite_query",
            "generate": "generate",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", "verify_hallucination")
    graph.add_edge("verify_hallucination", END)

    return graph.compile()


def run_rag_pipeline(
    question: str,
    retriever: HybridRetriever | None = None,
    vlm_client: VLMClientProtocol | None = None,
    settings: Settings | None = None,
) -> RAGState:
    """Execute the compiled LangGraph pipeline for a single user question."""
    app = build_rag_graph(retriever=retriever, vlm_client=vlm_client, settings=settings)
    return app.invoke(
        {
            "question": question,
            "current_query": question,
            "retry_count": 0,
            "latencies_ms": {},
        }
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Query the Phase 3 Multi-Modal RAG LangGraph pipeline."
    )
    parser.add_argument("--question", type=str, required=True, help="Question to ask.")
    args = parser.parse_args()

    result = run_rag_pipeline(args.question)
    retrieved = result.get("retrieved_pages") or []
    graded = result.get("graded_pages") or []

    print("\n" + "=" * 72)
    print("ANSWER:")
    print(result.get("answer", ""))
    print("-" * 72)
    print("RETRIEVED PAGES:")
    for p in retrieved:
        print(f"  - {p.doc_name}, p. {p.page_number} (RRF score={p.score:.4f})")
    print(f"GRADED RELEVANT PAGES: {len(graded)}/{len(retrieved)}")
    print(f"GROUNDED: {result.get('is_grounded')} | RETRIES: {result.get('retry_count', 0)}")
    print(f"NODE LATENCIES (ms): {result.get('latencies_ms', {})}")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
