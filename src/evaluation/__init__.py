"""Phase 4: Automated Evaluation Harness, Golden Testset Generation, and W&B Logging."""

from src.evaluation.generate_testset import (
    GoldenSample,
    compute_table_numeric_density,
    generate_golden_dataset,
)
from src.evaluation.run_eval import (
    EvalRowResult,
    EvalSummary,
    check_ci_regression_gate,
    compute_visual_retrieval_metrics,
    run_evaluation,
)

__all__ = [
    "EvalRowResult",
    "EvalSummary",
    "GoldenSample",
    "check_ci_regression_gate",
    "compute_table_numeric_density",
    "compute_visual_retrieval_metrics",
    "generate_golden_dataset",
    "run_evaluation",
]
