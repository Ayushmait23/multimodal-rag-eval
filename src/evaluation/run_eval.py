"""Automated RAG evaluation harness with Visual Hit Rate@5, MRR@5, RAGAS, W&B, and CI gate."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.evaluation.generate_testset import GoldenSample

logger = logging.getLogger(__name__)


class RetrievedPageRef(BaseModel):
    """Normalized representation of a retrieved PDF page from the RAG pipeline."""

    doc_name: str
    page_number: int
    extracted_text: str = ""
    score: float | None = None


class PipelineOutput(BaseModel):
    """Normalized output returned by the Phase 3 LangGraph RAG pipeline."""

    answer: str
    retrieved_pages: list[RetrievedPageRef] = Field(default_factory=list)
    cited_pages: list[str] = Field(default_factory=list)


class EvalRowResult(BaseModel):
    """Per-question evaluation record logged to stdout and W&B Table."""

    question: str
    ground_truth_answer: str
    generated_answer: str
    expected_source: str
    retrieved_sources: list[str]
    cited_pages: list[str]
    hit_at_5: float
    rr_at_5: float
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float


class EvalSummary(BaseModel):
    """Aggregate evaluation metrics and CI regression gate decision."""

    num_samples: int
    visual_hit_rate_at_5: float
    mrr_at_5: float
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    gate_passed: bool
    failed_checks: list[str] = Field(default_factory=list)


PipelineFn = Callable[[str], PipelineOutput]


def compute_visual_retrieval_metrics(
    expected_doc_name: str,
    expected_page_number: int,
    retrieved_pages: list[RetrievedPageRef],
    k: int = 5,
) -> tuple[float, float]:
    """Compute (hit@k, reciprocal_rank@k) for (expected_doc_name, expected_page_number)."""
    expected_doc = expected_doc_name.strip().lower()
    for rank, page in enumerate(retrieved_pages[:k], start=1):
        if (
            page.doc_name.strip().lower() == expected_doc
            and page.page_number == expected_page_number
        ):
            return 1.0, 1.0 / rank
    return 0.0, 0.0


def _normalize_pipeline_result(raw: Any) -> PipelineOutput:
    """Adapt common LangGraph dict or Pydantic outputs into a canonical PipelineOutput."""
    if isinstance(raw, PipelineOutput):
        return raw

    data = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
    answer = str(data.get("answer") or data.get("final_answer") or data.get("response") or "")

    raw_pages = (
        data.get("retrieved_pages")
        or data.get("retrieved_docs")
        or data.get("documents")
        or data.get("contexts")
        or []
    )
    pages: list[RetrievedPageRef] = []
    for item in raw_pages:
        if isinstance(item, RetrievedPageRef):
            pages.append(item)
            continue
        item_dict = item.model_dump() if hasattr(item, "model_dump") else (
            item if isinstance(item, dict) else {"extracted_text": str(item)}
        )
        payload = item_dict.get("payload", item_dict)
        pages.append(
            RetrievedPageRef(
                doc_name=str(payload.get("doc_name") or payload.get("source_file") or "unknown"),
                page_number=int(payload.get("page_number") or 0),
                extracted_text=str(
                    payload.get("extracted_text")
                    or payload.get("text")
                    or payload.get("content")
                    or ""
                ),
                score=item_dict.get("score"),
            )
        )

    raw_citations = data.get("cited_pages") or data.get("citations") or []
    cited_pages = [
        c if isinstance(c, str) else f"{c.get('doc_name', 'unknown')}:p{c.get('page_number', '?')}"
        for c in raw_citations
    ]
    if not cited_pages and pages:
        cited_pages = [f"{p.doc_name}:p{p.page_number}" for p in pages[:3]]

    return PipelineOutput(answer=answer, retrieved_pages=pages, cited_pages=cited_pages)


def load_langgraph_pipeline(pipeline_spec: str | None = None) -> PipelineFn:
    """Load the Phase 3 LangGraph pipeline runner from an explicit spec or standard locations."""
    candidates: list[tuple[str, str]] = []
    if pipeline_spec:
        mod_name, attr_name = pipeline_spec.split(":", maxsplit=1)
        candidates.append((mod_name, attr_name))
    else:
        candidates.extend(
            [
                ("src.generation.graph", "run_rag_pipeline"),
                ("src.generation.graph", "run_query"),
                ("src.generation.graph", "build_rag_graph"),
                ("src.generation.rag_graph", "run_rag_pipeline"),
                ("src.generation.rag_graph", "build_rag_graph"),
                ("src.generation.workflow", "run_rag_pipeline"),
            ]
        )

    for mod_name, attr_name in candidates:
        try:
            module = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        obj = getattr(module, attr_name, None)
        if obj is None:
            continue

        # Handle compiled LangGraph apps directly or factory functions returning a compiled graph
        if hasattr(obj, "invoke"):
            return lambda q, g=obj: _normalize_pipeline_result(
                g.invoke({"question": q, "query": q})
            )

        if callable(obj):
            if attr_name.startswith("build_") or attr_name.startswith("create_"):
                compiled = obj()
                return lambda q, g=compiled: _normalize_pipeline_result(
                    g.invoke({"question": q, "query": q})
                )
            return lambda q, fn=obj: _normalize_pipeline_result(fn(q))

    raise ImportError(
        "Could not locate Phase 3 LangGraph pipeline. Pass --pipeline module.path:callable "
        "(e.g. --pipeline src.generation.graph:run_rag_pipeline)."
    )


def _run_ragas_scoring(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str],
) -> list[dict[str, float]]:
    """Compute per-row RAGAS scores for faithfulness, relevancy, precision, and recall."""
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    eval_dataset = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )

    result = evaluate(
        dataset=eval_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    df = result.to_pandas()

    def _safe_float(val: Any) -> float:
        try:
            f = float(val)
            return 0.0 if f != f else f  # Convert NaN -> 0.0
        except (TypeError, ValueError):
            return 0.0

    rows: list[dict[str, float]] = []
    for _, row in df.iterrows():
        rows.append(
            {
                "faithfulness": _safe_float(row.get("faithfulness", 0.0)),
                "answer_relevancy": _safe_float(row.get("answer_relevancy", 0.0)),
                "context_precision": _safe_float(row.get("context_precision", 0.0)),
                "context_recall": _safe_float(row.get("context_recall", 0.0)),
            }
        )
    return rows


def check_ci_regression_gate(
    faithfulness_score: float,
    context_precision_score: float,
    settings: Settings,
) -> tuple[bool, list[str]]:
    """Compare aggregate faithfulness & context_precision against config.yaml CI thresholds."""
    thresholds = settings.evaluation.ci_thresholds
    failures: list[str] = []
    if faithfulness_score < thresholds.min_faithfulness:
        failures.append(
            f"faithfulness {faithfulness_score:.4f} < "
            f"min_faithfulness {thresholds.min_faithfulness:.2f}"
        )
    if context_precision_score < thresholds.min_context_precision:
        failures.append(
            f"context_precision {context_precision_score:.4f} < "
            f"min_context_precision {thresholds.min_context_precision:.2f}"
        )
    return len(failures) == 0, failures


def _format_summary_table(summary: EvalSummary, settings: Settings) -> str:
    t = settings.evaluation.ci_thresholds
    f_status = "PASS" if summary.faithfulness >= t.min_faithfulness else "FAIL"
    cp_status = "PASS" if summary.context_precision >= t.min_context_precision else "FAIL"
    overall = "PASS" if summary.gate_passed else "FAIL"

    lines = [
        "",
        "=" * 72,
        "  MULTIMODAL RAG EVALUATION SUMMARY",
        "=" * 72,
        f"  {'Metric':<28} {'Score':>10} {'Threshold':>12} {'Status':>12}",
        "-" * 72,
        f"  {'visual_hit_rate@5':<28} {summary.visual_hit_rate_at_5:>10.4f} {'-':>12} {'INFO':>12}",
        f"  {'mrr@5':<28} {summary.mrr_at_5:>10.4f} {'-':>12} {'INFO':>12}",
        f"  {'faithfulness':<28} {summary.faithfulness:>10.4f} "
        f"{t.min_faithfulness:>12.2f} {f_status:>12}",
        f"  {'answer_relevancy':<28} {summary.answer_relevancy:>10.4f} {'-':>12} {'INFO':>12}",
        f"  {'context_precision':<28} {summary.context_precision:>10.4f} "
        f"{t.min_context_precision:>12.2f} {cp_status:>12}",
        f"  {'context_recall':<28} {summary.context_recall:>10.4f} {'-':>12} {'INFO':>12}",
        "-" * 72,
        f"  Samples Evaluated: {summary.num_samples} | CI Regression Gate: {overall}",
        "=" * 72,
        "",
    ]
    return "\n".join(lines)


def _log_to_wandb(
    settings: Settings,
    summary: EvalSummary,
    rows: list[EvalRowResult],
    mode: str,
) -> None:
    """Log hyperparameters, aggregate metrics, and per-row audit table to Weights & Biases."""
    import wandb

    wandb_mode = os.getenv("WANDB_MODE")
    if not wandb_mode and not settings.wandb_api_key and not os.getenv("WANDB_API_KEY"):
        wandb_mode = "offline"

    hyperparams = {
        "mode": mode,
        "project": settings.project.model_dump(mode="json"),
        "ingestion": settings.ingestion.model_dump(mode="json"),
        "vision": settings.vision.model_dump(mode="json"),
        "retrieval": settings.retrieval.model_dump(mode="json"),
        "generation": settings.generation.model_dump(mode="json"),
        "evaluation": settings.evaluation.model_dump(mode="json"),
    }

    run = wandb.init(
        project=settings.evaluation.wandb_project,
        job_type=f"eval-{mode}",
        config=hyperparams,
        mode=wandb_mode,
    )
    try:
        table = wandb.Table(
            columns=[
                "question",
                "ground_truth_answer",
                "generated_answer",
                "expected_source",
                "retrieved_sources",
                "cited_pages",
                "hit_at_5",
                "rr_at_5",
                "faithfulness",
                "answer_relevancy",
                "context_precision",
                "context_recall",
            ]
        )
        for r in rows:
            table.add_data(
                r.question,
                r.ground_truth_answer,
                r.generated_answer,
                r.expected_source,
                ", ".join(r.retrieved_sources),
                ", ".join(r.cited_pages),
                r.hit_at_5,
                r.rr_at_5,
                r.faithfulness,
                r.answer_relevancy,
                r.context_precision,
                r.context_recall,
            )

        wandb.log(
            {
                "visual_hit_rate@5": summary.visual_hit_rate_at_5,
                "mrr@5": summary.mrr_at_5,
                "faithfulness": summary.faithfulness,
                "answer_relevancy": summary.answer_relevancy,
                "context_precision": summary.context_precision,
                "context_recall": summary.context_recall,
                "gate_passed": int(summary.gate_passed),
                "evaluation_results": table,
            }
        )
    finally:
        if run is not None:
            wandb.finish()


def run_evaluation(
    dataset_path: Path = Path("data/golden_dataset.json"),
    mode: Literal["full", "ci"] = "full",
    settings: Settings | None = None,
    pipeline_fn: PipelineFn | None = None,
    ragas_scorer: Callable[
        [list[str], list[str], list[list[str]], list[str]], list[dict[str, float]]
    ]
    | None = None,
    log_wandb: bool = True,
) -> tuple[EvalSummary, list[EvalRowResult]]:
    """Run the full evaluation harness over data/golden_dataset.json."""
    cfg = settings or get_settings()
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {dataset_path}")

    raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
    samples = [GoldenSample.model_validate(item) for item in raw_items]
    if not samples:
        raise ValueError(f"Golden dataset at {dataset_path} is empty.")

    runner = pipeline_fn or load_langgraph_pipeline()
    scorer = ragas_scorer or _run_ragas_scoring

    questions: list[str] = []
    answers: list[str] = []
    contexts: list[list[str]] = []
    ground_truths: list[str] = []
    pipeline_outputs: list[PipelineOutput] = []
    visual_scores: list[tuple[float, float]] = []

    for idx, sample in enumerate(samples, start=1):
        logger.info("Evaluating [%d/%d]: %s", idx, len(samples), sample.question[:80])
        out = runner(sample.question)
        pipeline_outputs.append(out)

        hit, rr = compute_visual_retrieval_metrics(
            expected_doc_name=sample.expected_doc_name,
            expected_page_number=sample.expected_page_number,
            retrieved_pages=out.retrieved_pages,
            k=cfg.retrieval.top_k,
        )
        visual_scores.append((hit, rr))

        questions.append(sample.question)
        answers.append(out.answer)
        page_texts = [p.extracted_text for p in out.retrieved_pages if p.extracted_text.strip()]
        contexts.append(page_texts or ["[Visual page image without OCR text]"])
        ground_truths.append(sample.ground_truth_answer)

    ragas_rows = scorer(questions, answers, contexts, ground_truths)

    rows: list[EvalRowResult] = []
    for sample, out, (hit, rr), ragas_row in zip(
        samples, pipeline_outputs, visual_scores, ragas_rows, strict=True
    ):
        rows.append(
            EvalRowResult(
                question=sample.question,
                ground_truth_answer=sample.ground_truth_answer,
                generated_answer=out.answer,
                expected_source=f"{sample.expected_doc_name}:p{sample.expected_page_number}",
                retrieved_sources=[f"{p.doc_name}:p{p.page_number}" for p in out.retrieved_pages],
                cited_pages=out.cited_pages,
                hit_at_5=hit,
                rr_at_5=rr,
                faithfulness=ragas_row["faithfulness"],
                answer_relevancy=ragas_row["answer_relevancy"],
                context_precision=ragas_row["context_precision"],
                context_recall=ragas_row["context_recall"],
            )
        )

    n = len(rows)
    avg_hit = sum(r.hit_at_5 for r in rows) / n
    avg_mrr = sum(r.rr_at_5 for r in rows) / n
    avg_faith = sum(r.faithfulness for r in rows) / n
    avg_rel = sum(r.answer_relevancy for r in rows) / n
    avg_cp = sum(r.context_precision for r in rows) / n
    avg_cr = sum(r.context_recall for r in rows) / n

    gate_passed, failed_checks = check_ci_regression_gate(
        faithfulness_score=avg_faith,
        context_precision_score=avg_cp,
        settings=cfg,
    )

    summary = EvalSummary(
        num_samples=n,
        visual_hit_rate_at_5=avg_hit,
        mrr_at_5=avg_mrr,
        faithfulness=avg_faith,
        answer_relevancy=avg_rel,
        context_precision=avg_cp,
        context_recall=avg_cr,
        gate_passed=gate_passed,
        failed_checks=failed_checks,
    )

    if log_wandb:
        _log_to_wandb(settings=cfg, summary=summary, rows=rows, mode=mode)

    print(_format_summary_table(summary, cfg))
    if not summary.gate_passed:
        logger.error("CI Regression Gate FAILED: %s", "; ".join(summary.failed_checks))

    return summary, rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run automated Multi-Modal RAG evaluation with W&B logging and CI gate."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/golden_dataset.json"),
        help="Path to golden QA dataset JSON.",
    )
    parser.add_argument(
        "--mode",
        choices=["full", "ci"],
        default="full",
        help="Execution mode ('full' for local/baseline runs, 'ci' for PR regression gate).",
    )
    parser.add_argument(
        "--pipeline",
        type=str,
        default=None,
        help="Optional dotted pipeline entrypoint 'module.path:callable' for Phase 3 LangGraph.",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable Weights & Biases logging.",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = build_arg_parser().parse_args()
    pipeline_fn = load_langgraph_pipeline(args.pipeline)
    summary, _ = run_evaluation(
        dataset_path=args.dataset,
        mode=args.mode,
        pipeline_fn=pipeline_fn,
        log_wandb=not args.no_wandb,
    )
    if not summary.gate_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
