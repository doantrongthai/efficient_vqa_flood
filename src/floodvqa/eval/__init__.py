"""Comprehensive evaluation metrics, statistical tests, and edge efficiency profiling."""

from floodvqa.eval.metrics import (
    compute_all_metrics,
    compute_calibration_metrics,
    compute_classification_metrics,
    compute_consistency_metrics,
    compute_counting_metrics,
)
from floodvqa.eval.profiler import profile_model_efficiency
from floodvqa.eval.stats import (
    aggregate_seed_summaries,
    bootstrap_ci,
    mcnemar_test,
    paired_bootstrap_test,
)

__all__ = [
    "aggregate_seed_summaries",
    "bootstrap_ci",
    "compute_all_metrics",
    "compute_calibration_metrics",
    "compute_classification_metrics",
    "compute_consistency_metrics",
    "compute_counting_metrics",
    "mcnemar_test",
    "paired_bootstrap_test",
    "profile_model_efficiency",
]
