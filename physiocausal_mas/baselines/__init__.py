"""Matched-budget baseline registry (12 baselines across 5 families; Main Table III)."""

from physiocausal_mas.baselines.registry import (
    BASELINE_SPECS,
    BaselineAdapter,
    BaselineSpec,
    build_baseline,
    compute_explanation_ready_latency,
)

__all__ = [
    "BASELINE_SPECS",
    "BaselineAdapter",
    "BaselineSpec",
    "build_baseline",
    "compute_explanation_ready_latency",
]
