"""Evaluation Metrics, Patient-Clustered Bootstrap (B=2000), Holm-Bonferroni, Shift & Faithfulness.

Implements Sec. V statistical safeguards and Exp-1..Exp-8 metrics:
- Macro-AUPRC, Macro-F1, Expected Calibration Error (ECE)
- Patient-clustered paired bootstrap (B = 2,000 resamples) with Holm-Bonferroni multiplicity control
- Cross-cohort RBF MMD^2 and 1-Wasserstein MAP shift (Exp-1)
- Worst-Group Coverage Gap and Equalized AUPRC Gap across 5 clinical fairness strata (Exp-5)
- Joint-intervention AOPC Sufficiency & Comprehensiveness + Premise-Flip consistency (Exp-6)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

try:
    from scipy.stats import wasserstein_distance as _sp_w1
except ImportError:
    def _sp_w1(u: np.ndarray, v: np.ndarray) -> float:
        a = np.sort(np.asarray(u, dtype=np.float64))
        b = np.sort(np.asarray(v, dtype=np.float64))
        all_vals = np.concatenate([a, b])
        all_vals.sort()
        deltas = np.diff(all_vals)
        if deltas.size == 0:
            return 0.0
        cdf_a = np.searchsorted(a, all_vals[:-1], side="right") / max(a.size, 1)
        cdf_b = np.searchsorted(b, all_vals[:-1], side="right") / max(b.size, 1)
        return float(np.sum(np.abs(cdf_a - cdf_b) * deltas))


@dataclass(frozen=True)
class BootstrapResult:
    point_diff: float
    ci_low: float
    ci_high: float
    p_value_two_sided: float


def average_precision_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact step-wise average precision (AUPRC) without external dependencies."""
    y = (np.asarray(y_true) >= 0.5).astype(np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, y_sorted.size + 1)
    return float(np.sum(prec * y_sorted) / n_pos)


def compute_macro_auprc(y_true_2d: np.ndarray, y_score_2d: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute Macro-AUPRC and per-endotype AUPRC across C = 9 endotypes."""
    y = np.asarray(y_true_2d)
    s = np.asarray(y_score_2d, dtype=np.float64)
    per_class = np.array([average_precision_binary(y[:, j], s[:, j]) for j in range(y.shape[1])])
    return float(np.mean(per_class)), per_class


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) over equal-width probability bins."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / p.size) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def patient_clustered_paired_bootstrap(
    patient_ids: Sequence[str],
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    y_true: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 2000,
    seed: int = 42,
) -> BootstrapResult:
    """Patient-clustered paired bootstrap (B = 2,000) comparing Method A vs Method B."""
    rng = np.random.default_rng(seed)
    pids = np.asarray(patient_ids)
    unique_p = np.unique(pids)
    idx_by_p = [np.where(pids == p)[0] for p in unique_p]

    point_diff = float(metric_fn(y_true, scores_a) - metric_fn(y_true, scores_b))
    diffs = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, len(unique_p), size=len(unique_p))
        idx = np.concatenate([idx_by_p[i] for i in chosen])
        diffs[b] = metric_fn(y_true[idx], scores_a[idx]) - metric_fn(y_true[idx], scores_b[idx])

    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    # Two-sided bootstrap p-value
    p_val = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return BootstrapResult(point_diff=point_diff, ci_low=ci_lo, ci_high=ci_hi, p_value_two_sided=min(1.0, p_val))


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni adjusted p-values for co-primary inferential contrasts."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(p_values[idx])
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return [float(x) for x in adj]


def compute_mmd2_rbf(x: np.ndarray, y: np.ndarray, sigma: float = 1.0) -> float:
    """Unbiased RBF-kernel Maximum Mean Discrepancy MMD^2 (Exp-1 cross-cohort shift)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xx = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    yy = np.sum((y[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    xy = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    k_xx = np.exp(-xx / (2.0 * sigma ** 2))
    k_yy = np.exp(-yy / (2.0 * sigma ** 2))
    k_xy = np.exp(-xy / (2.0 * sigma ** 2))
    np.fill_diagonal(k_xx, 0.0)
    np.fill_diagonal(k_yy, 0.0)
    nx, ny = len(x), len(y)
    return float(
        np.sum(k_xx) / max(nx * (nx - 1), 1)
        + np.sum(k_yy) / max(ny * (ny - 1), 1)
        - 2.0 * np.mean(k_xy)
    )


def compute_map_wasserstein(map_source: np.ndarray, map_target: np.ndarray) -> float:
    """1-Wasserstein distance W_1 (mmHg) between source and target MAP distributions."""
    return float(_sp_w1(map_source, map_target))


def compute_fairness_gaps(
    group_coverages: Dict[str, float],
    group_auprcs_by_axis: Dict[str, Dict[str, float]],
    nominal_coverage: float = 0.90,
) -> Dict[str, float]:
    """Compute Worst-Group Coverage Gap (pp) and macro Equalized AUPRC Gap (pp) (Exp-5)."""
    wg_cov_gap = max(0.0, max(nominal_coverage - cov for cov in group_coverages.values())) * 100.0
    axis_gaps = [
        (max(vals.values()) - min(vals.values())) * 100.0
        for vals in group_auprcs_by_axis.values()
        if vals
    ]
    eq_auprc_gap = float(np.mean(axis_gaps)) if axis_gaps else 0.0
    return {
        "worst_group_coverage_gap_pp": float(wg_cov_gap),
        "equalized_auprc_gap_pp": eq_auprc_gap,
    }


def compute_aopc_faithfulness(
    p_full: np.ndarray,
    p_kept_only_subgraph: np.ndarray,
    p_removed_subgraph: np.ndarray,
) -> Dict[str, float]:
    """Compute AOPC Sufficiency (lower drop -> higher 1 - drop) and Comprehensiveness (Exp-6)."""
    pf = np.asarray(p_full, dtype=np.float64)
    pk = np.asarray(p_kept_only_subgraph, dtype=np.float64)
    pr = np.asarray(p_removed_subgraph, dtype=np.float64)
    sufficiency = float(1.0 - np.mean(np.abs(pf - pk)))
    comprehensiveness = float(np.mean(np.maximum(0.0, pf - pr)))
    return {"sufficiency": sufficiency, "comprehensiveness": comprehensiveness}
