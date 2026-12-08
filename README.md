# Multimodal RAG System with Automated Evaluation (`multimodal-rag-eval`)

An end-to-end, production-grade **Multi-Modal Retrieval-Augmented Generation (RAG)** system engineered for complex financial 10-K filings and technical manuals containing dense tables, multi-column layouts, footnotes, and charts—backed by a self-correcting **LangGraph** workflow, **RAGAS** + **Weights & Biases** experiment tracking, and an automated **GitHub Actions CI/CD regression gate**.

## Why Visual Page Embeddings + BM25 Beat Naive Text Chunking

Standard text-only RAG pipelines fail on 10-K filings and engineering manuals because OCR/text chunkers shred multi-row tables, sever column headers from numeric values, and drop embedded charts entirely.

`multimodal-rag-eval` solves this with a dual-representation page architecture:

1. **Visual Page Index (`"visual"`):** Renders every PDF page at 200–300 DPI and embeds it directly using **ColPali** (multi-vector late-interaction MaxSim patch embeddings on GPU) or **OpenCLIP `ViT-B-32`** (normalized dense embeddings for CPU/low-VRAM environments).
2. **Lexical Sparse Index (`"bm25"`):** Pairs each page with PyMuPDF extracted text + Markdown tables (`page.find_tables()`) indexed via **FastEmbed (`Qdrant/bm25`)** for exact ticker symbols, part numbers, and financial terms.
3. **Hybrid RRF Fusion + Self-Correcting LangGraph:** Qdrant **Prefetch + Reciprocal Rank Fusion (RRF)** retrieves top-K candidate pages, a VLM **Relevance Grader** filters noise (triggering automatic **Query Rewriting** on zero-hit passes), a **Grounded VLM Answerer** reads numbers directly from high-resolution page PNGs with inline `[DocName, p. X]` citations, and a **Hallucination Verifier** audits every numeric claim.
4. **Automated CI/CD Quality Gate:** Pull requests modifying retrieval, generation, or configs automatically run RAGAS + custom `Visual Hit@5` / `MRR@5` benchmarks logged to **Weights & Biases** and fail CI if `faithfulness < 0.85` or `context_precision < 0.80`.

## System Architecture

```mermaid
flowchart TB
    subgraph Online["Online Hybrid RAG & Self-Correcting LangGraph Loop"]
        PDF["Complex PDFs<br/>(10-K Filings & Manuals)"] --> REND["PDFProcessor (PyMuPDF)<br/>200-300 DPI PNG + Markdown Tables"]
        REND --> EMB["MultiModalEmbedder<br/>ColPali / OpenCLIP + FastEmbed BM25"]
        EMB --> QDRANT[("Qdrant Hybrid Index<br/>'visual' (MaxSim/Cosine) + 'bm25'")]

        USER["User Query<br/>(FastAPI / Streamlit UI)"] --> RET["Node 1: Retrieve<br/>Qdrant Prefetch + RRF Fusion (top-K)"]
        QDRANT --> RET
        RET --> GRADE["Node 2: Visual Relevance Grader<br/>(VLM yes/no filter)"]
        GRADE -- "0 relevant & retry < 1" --> REWRITE["Node 2b: Query Rewriter<br/>(Financial/Tech Synonyms)"]
        REWRITE --> RET
        GRADE -- "Relevant pages found" --> GEN["Node 3: Grounded VLM Answerer<br/>(Base64 PNGs + Inline Citations)"]
        GEN --> VERIFY["Node 4: Hallucination Verifier<br/>(Numeric Claim Cross-Check)"]
        VERIFY --> UI["Cited Answer + Visual Evidence Inspector"]
    end

    subgraph Offline["Offline Evaluation & GitHub Actions CI/CD Gate"]
        PAGES["data/processed_images/"] --> GENDATA["generate_testset.py<br/>(Table-Density Sampling + VLM QA)"]
        GENDATA --> GOLDEN["data/golden_dataset.json<br/>(15-25 Multi-Hop QA Pairs)"]
        GOLDEN --> EVAL["run_eval.py<br/>Visual Hit@5, MRR@5, RAGAS"]
        EVAL --> WANDB["Weights & Biases<br/>Hyperparams + Audit Table"]
        EVAL --> GATE{"CI Regression Gate<br/>Faithfulness >= 0.85<br/>Context Precision >= 0.80"}
        GATE -- "Pass" --> MERGE["PR Approved"]
        GATE -- "Fail (exit 1)" --> BLOCK["PR Blocked"]
    end
```

## Benchmark: Baseline (Text-Only) vs. Multimodal Hybrid

Populate this table directly from your Weights & Biases evaluation runs (`python -m src.evaluation.run_eval`):

| Pipeline Configuration | Faithfulness | Context Precision | Context Recall | Visual Hit@5 | MRR@5 | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Text-Only Chunking + BM25) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Multimodal Hybrid (OpenCLIP + BM25 RRF) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Multimodal Hybrid (ColPali MaxSim + BM25 RRF) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

## Quickstart

### 1. Start Infrastructure & Install Dependencies

```bash
cp .env.example .env   # Add OPENAI_API_KEY and WANDB_API_KEY
docker compose up -d
pip install -e ".[dev]"
pytest
```

### 2. Ingest PDFs into Qdrant

```bash
# Place 10-K filings or manuals in data/raw_pdfs/
python -m src.ingestion.indexer --pdf_dir data/raw_pdfs --batch_size 8

# CPU / low-VRAM fallback:
VISION__VISION_BACKEND=openclip python -m src.ingestion.indexer --pdf_dir data/raw_pdfs
```

### 3. Generate Golden Testset & Run W&B Evaluation Baseline

```bash
python -m src.evaluation.generate_testset --images_dir data/processed_images --output data/golden_dataset.json --num_samples 20
python -m src.evaluation.run_eval --dataset data/golden_dataset.json --mode full
```

### 4. Launch FastAPI Backend & Streamlit Visual Inspector

```bash
# Terminal 1: FastAPI backend (http://localhost:8000/docs)
uvicorn src.api.main:app --reload --port 8000

# Terminal 2: Streamlit 3-column Visual Inspector (http://localhost:8501)
streamlit run app/streamlit_app.py
```

## Repository Structure

```text
multimodal-rag-eval/
├── .github/workflows/eval_pipeline.yml   # PR-triggered RAGAS + Qdrant CI gate
├── app/streamlit_app.py                  # 3-column UI + Visual Evidence Inspector
├── configs/config.yaml                   # Vision backend, DPI, top_k, CI thresholds
├── data/
│   ├── raw_pdfs/                         # Input 10-K filings & technical manuals
│   └── processed_images/                 # Rendered high-DPI PNG page artifacts
├── src/
│   ├── api/main.py                       # FastAPI (/health, /ingest, /query, /images)
│   ├── config.py                         # Pydantic-settings YAML + .env loader
│   ├── ingestion/                        # PyMuPDF renderer, ColPali/OpenCLIP, Qdrant indexer
│   ├── retrieval/hybrid_retriever.py     # Qdrant Prefetch + RRF fusion retriever
│   ├── generation/                       # Strict VLM prompts + self-correcting LangGraph
│   └── evaluation/                       # Golden testset generator + RAGAS/W&B runner
├── tests/                                # Offline unit tests (config, ingestion, RAG, eval, API)
├── docker-compose.yml                    # Persistent Qdrant service (6333 / 6334)
└── pyproject.toml                        # Python 3.11+ dependencies & ruff/pytest config
```
