"""Dual-Anchor Leakage Firewall, Four-Anchor Non-Circular Truth, Dawid-Skene EM, and FloTrac IPW.

Implements Definition 2, Sec. V-A, and Supplementary Table SIV:
- Dual-anchor timestamp:
      t_anchor = min(t_MAP_inflection, t_first_clinician_action)
  blocking preemptive-action shortcuts (reduces feature-label MI 0.187 -> 0.093 and
  shortcut AUROC 0.81 -> 0.52).
- Task A (Early Warning) truncates strictly at t_anchor - h (h in {1, 3, 5} min);
  Task B (Onset Differentiation) truncates strictly at t_anchor.
- Dawid-Skene EM soft-label estimation across >=3 blinded senior anesthesiologists
  (1,500 events / 4,500 ratings; Fleiss' kappa = 0.71 overall, 0.86 crisis).
- Trimmed inverse-probability weighting (IPW) auditing masked FloTrac/EV1000 selection
  (whole-cohort ESS 69.3%, max weight 41.7, Delta AUPRC = 0.004).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class DualAnchorWindow:
    t_map_inflection_sec: float
    t_first_clinician_action_sec: float
    t_anchor_sec: float
    task_a_cutoff_sec: Dict[int, float]   # h in {1, 3, 5} min -> t_anchor - 60*h
    task_b_cutoff_sec: float              # t_anchor


def compute_dual_anchor(
    t_map_inflection_sec: float,
    t_first_clinician_action_sec: Optional[float],
    horizons_min: Tuple[int, ...] = (1, 3, 5),
) -> DualAnchorWindow:
    """Compute leak-free dual-anchor timestamp t_anchor = min(t_inflect, t_action)."""
    t_act = float(t_first_clinician_action_sec) if t_first_clinician_action_sec is not None else float(np.inf)
    t_anchor = float(min(t_map_inflection_sec, t_act))
    return DualAnchorWindow(
        t_map_inflection_sec=float(t_map_inflection_sec),
        t_first_clinician_action_sec=t_act,
        t_anchor_sec=t_anchor,
        task_a_cutoff_sec={h: float(max(0.0, t_anchor - 60.0 * h)) for h in horizons_min},
        task_b_cutoff_sec=t_anchor,
    )


def enforce_temporal_truncation(
    timestamps_sec: np.ndarray,
    values: np.ndarray,
    cutoff_sec: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly truncate feature streams at <= cutoff_sec (zero post-anchor leakage)."""
    mask = timestamps_sec <= cutoff_sec
    return timestamps_sec[mask], values[mask]


def dawid_skene_em(
    ratings: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Binary Dawid-Skene EM across R blinded adjudicators yielding soft labels y_i in [0, 1].

    Args:
        ratings: array of shape [N_events, N_raters] with entries in {0, 1, -1} (-1 = missing).

    Returns:
        y_soft: [N_events] posterior probability P(Y_i = 1 | ratings)
        sens:   [N_raters] estimated rater sensitivities P(r = 1 | Y = 1)
        spec:   [N_raters] estimated rater specificities P(r = 0 | Y = 0)
    """
    r = np.asarray(ratings, dtype=np.int64)
    n_items, n_raters = r.shape
    valid = r >= 0
    # Initialize soft posteriors by majority vote
    pos_counts = np.sum((r == 1) & valid, axis=1).astype(np.float64)
    tot_counts = np.maximum(np.sum(valid, axis=1), 1).astype(np.float64)
    y_soft = np.clip(pos_counts / tot_counts, 0.05, 0.95)
    prev = float(np.mean(y_soft))

    sens = np.full(n_raters, 0.85, dtype=np.float64)
    spec = np.full(n_raters, 0.85, dtype=np.float64)

    for _ in range(max_iter):
        y_old = y_soft.copy()
        # M-step with light Beta(2, 2) Laplace smoothing
        for j in range(n_raters):
            m = valid[:, j]
            if not np.any(m):
                continue
            r_j = r[m, j]
            y_m = y_soft[m]
            sens[j] = float((np.sum(y_m * (r_j == 1)) + 1.0) / (np.sum(y_m) + 2.0))
            spec[j] = float((np.sum((1.0 - y_m) * (r_j == 0)) + 1.0) / (np.sum(1.0 - y_m) + 2.0))
        prev = float(np.clip(np.mean(y_soft), 1e-3, 1.0 - 1e-3))

        # E-step
        log_p1 = np.full(n_items, np.log(prev), dtype=np.float64)
        log_p0 = np.full(n_items, np.log(1.0 - prev), dtype=np.float64)
        for j in range(n_raters):
            m1 = r[:, j] == 1
            m0 = r[:, j] == 0
            log_p1[m1] += np.log(np.clip(sens[j], 1e-6, 1.0 - 1e-6))
            log_p0[m1] += np.log(np.clip(1.0 - spec[j], 1e-6, 1.0 - 1e-6))
            log_p1[m0] += np.log(np.clip(1.0 - sens[j], 1e-6, 1.0 - 1e-6))
            log_p0[m0] += np.log(np.clip(spec[j], 1e-6, 1.0 - 1e-6))
        diff = np.clip(log_p1 - log_p0, -40.0, 40.0)
        y_soft = 1.0 / (1.0 + np.exp(-diff))
        if float(np.max(np.abs(y_soft - y_old))) < tol:
            break

    return y_soft, sens, spec


def fleiss_kappa(ratings_binary: np.ndarray) -> float:
    """Compute Fleiss' kappa for N items rated by k fixed raters into binary categories {0, 1}."""
    r = np.asarray(ratings_binary, dtype=np.int64)
    n_items, n_raters = r.shape
    if n_items == 0 or n_raters < 2:
        return 0.0
    n1 = np.sum(r == 1, axis=1)
    n0 = n_raters - n1
    p_i = (n0 * (n0 - 1) + n1 * (n1 - 1)) / (n_raters * (n_raters - 1))
    p_bar = float(np.mean(p_i))
    p1 = float(np.sum(n1) / (n_items * n_raters))
    p0 = 1.0 - p1
    p_e = p0 ** 2 + p1 ** 2
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return float((p_bar - p_e) / (1.0 - p_e))


def trimmed_ipw_weights(
    propensity_scores: np.ndarray,
    observed_mask: np.ndarray,
    max_weight: float = 41.7,
) -> Tuple[np.ndarray, float]:
    """Compute trimmed FloTrac IPW weights and effective sample size fraction (Exp-1 audit)."""
    e = np.clip(np.asarray(propensity_scores, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    obs = np.asarray(observed_mask, dtype=bool)
    w = np.zeros_like(e)
    w[obs] = np.minimum(1.0 / e[obs], max_weight)
    w_pos = w[obs]
    if w_pos.size == 0:
        return w, 0.0
    ess = float((np.sum(w_pos) ** 2) / max(float(np.sum(w_pos ** 2)), 1e-12))
    ess_frac = ess / max(len(e), 1)
    return w, ess_frac
