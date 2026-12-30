"""Evaluation: Accuracy@k, Wilson CIs, McNemar, bootstrap, and latency."""

from src.eval.metrics import (
    bootstrap_ci,
    evaluate_dense_model,
    mcnemar_test,
    wilson_ci,
)

__all__ = [
    "bootstrap_ci",
    "evaluate_dense_model",
    "mcnemar_test",
    "wilson_ci",
]
