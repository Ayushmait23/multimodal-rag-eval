"""Unit tests for Phase 4 evaluation harness, metrics, golden dataset, and CI gate."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.config import Settings
from src.evaluation.generate_testset import (
    GoldenSample,
    compute_table_numeric_density,
)
from src.evaluation.run_eval import (
    PipelineOutput,
    RetrievedPageRef,
    check_ci_regression_gate,
    compute_visual_retrieval_metrics,
    run_evaluation,
)


def test_table_numeric_density_prioritizes_financial_tables() -> None:
    prose = "This section provides general corporate governance commentary without figures."
    table_text = (
        "### Table 1\n"
        "| Metric | FY2024 | FY2025 | YoY |\n"
        "| --- | --- | --- | --- |\n"
        "| Revenue | $38.2B | $42.5B | +11.3% |\n"
        "| Margin | 25.6% | 28.4% | +2.8% |"
    )
    assert compute_table_numeric_density(table_text) > compute_table_numeric_density(prose) * 5


def test_visual_hit_rate_and_mrr_at_5() -> None:
    retrieved = [
        RetrievedPageRef(doc_name="other.pdf", page_number=1),
        RetrievedPageRef(doc_name="acme_10k.pdf", page_number=4),
        RetrievedPageRef(doc_name="acme_10k.pdf", page_number=7),
    ]

    hit, rr = compute_visual_retrieval_metrics("acme_10k.pdf", 4, retrieved, k=5)
    assert hit == 1.0
    assert rr == pytest.approx(0.5)

    miss_hit, miss_rr = compute_visual_retrieval_metrics("acme_10k.pdf", 99, retrieved, k=5)
    assert miss_hit == 0.0
    assert miss_rr == 0.0


def test_ci_regression_gate_passes_and_fails() -> None:
    settings = Settings(_env_file=None)

    passed, failures = check_ci_regression_gate(0.90, 0.85, settings)
    assert passed is True
    assert failures == []

    failed, fail_reasons = check_ci_regression_gate(0.72, 0.78, settings)
    assert failed is False
    assert len(fail_reasons) == 2


def test_run_evaluation_logs_wandb_and_enforces_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "golden_dataset.json"
    samples = [
        GoldenSample(
            question="What was FY2025 revenue?",
            ground_truth_answer="$42.5B",
            expected_doc_name="acme_10k.pdf",
            expected_page_number=1,
        ).model_dump(),
        GoldenSample(
            question="What is the maximum junction temperature?",
            ground_truth_answer="105 C",
            expected_doc_name="manual.pdf",
            expected_page_number=2,
        ).model_dump(),
    ]
    dataset_path.write_text(json.dumps(samples), encoding="utf-8")

    def _fake_pipeline(question: str) -> PipelineOutput:
        if "revenue" in question.lower():
            return PipelineOutput(
                answer="FY2025 revenue was $42.5B.",
                retrieved_pages=[
                    RetrievedPageRef(
                        doc_name="acme_10k.pdf",
                        page_number=1,
                        extracted_text="Revenue: $42.5B",
                    )
                ],
                cited_pages=["acme_10k.pdf:p1"],
            )
        return PipelineOutput(
            answer="Maximum junction temperature is 105 C.",
            retrieved_pages=[
                RetrievedPageRef(doc_name="manual.pdf", page_number=1, extracted_text="Intro"),
                RetrievedPageRef(
                    doc_name="manual.pdf",
                    page_number=2,
                    extracted_text="Max junction temp: 105 C",
                ),
            ],
            cited_pages=["manual.pdf:p2"],
        )

    def _fake_ragas(
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
        ground_truths: list[str],
    ) -> list[dict[str, float]]:
        return [
            {
                "faithfulness": 0.92,
                "answer_relevancy": 0.89,
                "context_precision": 0.86,
                "context_recall": 0.90,
            }
            for _ in questions
        ]

    mock_wandb = MagicMock()
    mock_wandb.init.return_value = MagicMock()
    monkeypatch.setitem(__import__("sys").modules, "wandb", mock_wandb)

    summary, rows = run_evaluation(
        dataset_path=dataset_path,
        mode="ci",
        settings=Settings(_env_file=None),
        pipeline_fn=_fake_pipeline,
        ragas_scorer=_fake_ragas,
        log_wandb=True,
    )

    assert len(rows) == 2
    assert summary.visual_hit_rate_at_5 == pytest.approx(1.0)
    assert summary.mrr_at_5 == pytest.approx(0.75)  # (1.0 + 0.5) / 2
    assert summary.gate_passed is True
    mock_wandb.init.assert_called_once()
    mock_wandb.log.assert_called_once()
    mock_wandb.finish.assert_called_once()
