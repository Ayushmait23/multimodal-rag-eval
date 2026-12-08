"""3-column interactive Streamlit UI with Visual Evidence Inspector and latency traces."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("RAG_API_URL", "http://localhost:8000").rstrip("/")
CITATION_PATTERN = re.compile(r"(\[[^\[\],]+,\s*p\.\s*\d+\])")

st.set_page_config(
    page_title="Multimodal RAG Visual Inspector",
    page_icon="📊",
    layout="wide",
)


def _fetch_health() -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{API_BASE_URL}/health", timeout=3.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def _highlight_citations(answer: str) -> str:
    return CITATION_PATTERN.sub(r"**``**", answer)


def _render_sidebar() -> int:
    with st.sidebar:
        st.title("Multimodal RAG")
        st.caption("Visual + BM25 Hybrid Retrieval for 10-K Filings & Manuals")

        health = _fetch_health()
        if health and health.get("qdrant_connected"):
            st.success(
                f"API Online | Backend: `{health['vision_backend']}` | "
                f"VLM: `{health['vlm_model']}`"
            )
        elif health:
            st.warning(
                f"Qdrant Offline | Backend: `{health['vision_backend']}`"
            )
        else:
            st.error(f"FastAPI unreachable at `{API_BASE_URL}`")

        st.divider()
        st.subheader("1. Ingest PDF")
        uploaded = st.file_uploader("Upload 10-K or Technical Manual", type=["pdf"])
        if st.button("Index PDF", type="primary", disabled=uploaded is None):
            assert uploaded is not None
            with st.spinner(f"Rendering and indexing {uploaded.name}..."):
                try:
                    files = {"file": (uploaded.name, uploaded.getvalue(), "application/pdf")}
                    resp = httpx.post(f"{API_BASE_URL}/ingest", files=files, timeout=300.0)
                    resp.raise_for_status()
                    data = resp.json()
                    st.success(
                        f"Indexed {data['pages_indexed']} page(s) from "
                        f"`{data['doc_name']}` into `{data['collection_name']}`."
                    )
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")

        st.divider()
        st.subheader("2. Retrieval Settings")
        top_k = st.slider("Top-K Pages (RRF)", min_value=1, max_value=10, value=5)
        if st.button("Clear Chat History"):
            st.session_state["messages"] = []
            st.session_state["latest_evidence"] = []
            st.rerun()

    return top_k


def _render_evidence_inspector(evidence_pages: list[dict[str, Any]]) -> None:
    st.subheader("Visual Evidence Inspector")
    if not evidence_pages:
        st.info("Ask a question to inspect the retrieved high-resolution PDF pages and RRF scores.")
        return

    for idx, page in enumerate(evidence_pages, start=1):
        doc_name = page.get("doc_name", "unknown.pdf")
        page_num = page.get("page_number", "?")
        score = float(page.get("score", 0.0))
        img_path = Path(str(page.get("image_path", "")))
        img_filename = page.get("image_filename") or img_path.name

        with st.container(border=True):
            st.markdown(f"**#{idx} — {doc_name}, p. {page_num}**  \nRRF Score: `{score:.4f}`")
            if img_path.exists():
                st.image(str(img_path), use_container_width=True)
            elif img_filename:
                st.image(f"{API_BASE_URL}/images/{img_filename}", use_container_width=True)
            else:
                st.warning("Rendered page image not found on disk.")

            with st.expander("Extracted Text & Tables"):
                st.text(page.get("extracted_text", "")[:2000] or "(No text extracted)")


def main() -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "latest_evidence" not in st.session_state:
        st.session_state["latest_evidence"] = []

    top_k = _render_sidebar()

    chat_col, inspector_col = st.columns([1.35, 1.0], gap="large")

    with chat_col:
        st.subheader("Grounded Financial & Technical Q&A")

        for msg in st.session_state["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(_highlight_citations(msg["content"]))
                if msg["role"] == "assistant":
                    grounded = msg.get("is_grounded", True)
                    badge = "Verified Grounded" if grounded else "Unverified Claims Flagged"
                    st.caption(
                        f"Status: **{badge}** | Retries: `{msg.get('retry_count', 0)}` | "
                        f"Citations: `{', '.join(msg.get('citations', [])) or 'None'}`"
                    )
                    latencies = msg.get("latency_ms") or {}
                    if latencies:
                        with st.expander("Pipeline Execution Trace"):
                            total_ms = sum(latencies.values())
                            st.markdown(f"**Total Latency:** `{total_ms:.1f} ms`")
                            trace_order = [
                                "retrieve",
                                "grade_documents",
                                "rewrite_query",
                                "generate",
                                "verify_hallucination",
                            ]
                            for node in trace_order:
                                if node in latencies:
                                    st.write(f"- `{node}`: **{latencies[node]:.1f} ms**")

        prompt = st.chat_input("Ask a question about tables, charts, or metrics in your PDFs...")
        if prompt:
            st.session_state["messages"].append({"role": "user", "content": prompt})
            with st.spinner("Running Hybrid RRF Retrieval + LangGraph VLM Pipeline..."):
                try:
                    resp = httpx.post(
                        f"{API_BASE_URL}/query",
                        json={"query": prompt, "top_k": top_k},
                        timeout=120.0,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    st.session_state["messages"].append(
                        {
                            "role": "assistant",
                            "content": data["answer"],
                            "citations": data.get("citations", []),
                            "latency_ms": data.get("latency_ms", {}),
                            "is_grounded": data.get("is_grounded", True),
                            "retry_count": data.get("retry_count", 0),
                        }
                    )
                    st.session_state["latest_evidence"] = data.get("retrieved_pages", [])
                    st.rerun()
                except Exception as exc:
                    st.error(f"Query request failed: {exc}")

    with inspector_col:
        _render_evidence_inspector(st.session_state["latest_evidence"])


if __name__ == "__main__":
    main()
