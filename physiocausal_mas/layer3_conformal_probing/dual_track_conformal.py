"""Layer 3: Dual-Track Label-Free Conformal Gating & Theorem 2 Guarantees.

Implements Main Text Sec. IV-D Eqs. (15)-(17), Theorem 2, and Supplementary Appendix A:
- Track A (Observable MAP Delayed-Feedback ACI):
    Executes at 60 s epochs m = t/60 (delay tau = h in {1, 3, 5} min) independently of System-1
    whenever G_art(t) < theta_art (holds alpha_m across arterial artifacts while remaining active
    during G_line alerts):
        alpha_{m+1} = alpha_m                                            (m <= tau)
        alpha_{m+1} = alpha_m + gamma_ACI * (alpha_target - err_{m-tau}) (m > tau)
    with gamma_ACI = 0.01, alpha_target = 0.10, boundary convention alpha_m <= 0 -> R,
    alpha_m >= 1 -> empty set, obeying Theorem 2 Part (1) O(tau / M) bound.
- Track B (Latent Etiology Label-Free Weighted Soft-Label CP):
    Locally normalized nonconformity score (Eqs. 15-16):
        s_c(x, y)       = [(1 - p_c(x)) * y + p_c(x) * (1 - y)] / sigma_{diff,c}(x)
        sigma_{diff,c}  = (1 + eta_traj * |MAP_t - MAP_hat_{t|t-30s}|) * (1 + lambda_u * u^end_c(x))
    with eta_traj = 0.04 mmHg^-1, lambda_u = 1.0.
    Out-of-sample logistic density-ratio estimator r_hat_g(u) in [0.1, 10] normalized to
    E_{P_cal,g}[r_hat_g] = 1 on 6-dim u_t = (MAP, HR, EtCO2, NEE, q_bar, Phase)^T fitted strictly
    on unlabeled target covariates (200 unlabeled site cases, zero target labels).
    Hierarchical stratum fallback: Phase x SQI -> Phase -> Global whenever calibration ESS_g < 50
    (strictly independent of test covariate u_t).
    Soft-label weighted (1 - alpha)-quantile with conservative +inf test point mass (Eq. 17)
    and empty-set safeguard ({} -> {0, 1}), obeying Theorem 2 Part (2).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Set, Tuple

import numpy as np

try:
    from scipy.optimize import minimize as _sp_minimize
    _HAS_SCIPY = True
except ImportError:
    _sp_minimize = None
    _HAS_SCIPY = False

from physiocausal_mas.ontology import ENDOTYPES


@dataclass
class TrackABand:
    alpha_m: float
    lower_mmhg: float
    upper_mmhg: float
    held_for_artifact: bool


class TrackADelayedACI:
    """Observable MAP delayed-feedback Adaptive Conformal Inference (Theorem 2 Part 1)."""

    def __init__(
        self,
        alpha_target: float = 0.10,
        alpha_init: float = 0.10,
        gamma_aci: float = 0.01,
        delay_epochs: int = 3,
        cal_abs_residuals: Optional[np.ndarray] = None,
    ) -> None:
        self.alpha_target = float(alpha_target)
        self.alpha_init = float(alpha_init)
        self.alpha_m = float(alpha_init)
        self.gamma_aci = float(gamma_aci)
        self.tau = int(delay_epochs)
        self.cal_abs_residuals = (
            np.sort(np.asarray(cal_abs_residuals, dtype=np.float64))
            if cal_abs_residuals is not None and len(cal_abs_residuals) > 0
            else np.linspace(1.0, 12.0, 100)
        )
        self.epoch_count: int = 0
        self._pending_bands: Deque[Tuple[float, float]] = deque()
        self.error_history: List[float] = []

    def step_epoch(
        self,
        map_forecast_mmhg: float,
        realized_map_mmhg: Optional[float] = None,
        g_art_suppressed: bool = False,
    ) -> TrackABand:
        """Advance one 60 s valid epoch m and update alpha_{m+1} once delay tau elapses."""
        if g_art_suppressed:
            # Hold alpha_m frozen across arterial-line artifact segments (Sec. IV-D)
            radius = self._radius_for_alpha(self.alpha_m)
            return TrackABand(
                alpha_m=self.alpha_m,
                lower_mmhg=map_forecast_mmhg - radius,
                upper_mmhg=map_forecast_mmhg + radius,
                held_for_artifact=True,
            )

        self.epoch_count += 1
        if self.alpha_m <= 0.0:
            lo, hi = -np.inf, np.inf
        elif self.alpha_m >= 1.0:
            lo, hi = np.nan, np.nan  # Empty set convention
        else:
            radius = self._radius_for_alpha(self.alpha_m)
            lo, hi = map_forecast_mmhg - radius, map_forecast_mmhg + radius

        self._pending_bands.append((lo, hi))

        # Delayed feedback arrives when m > tau
        if self.epoch_count > self.tau and realized_map_mmhg is not None:
            old_lo, old_hi = self._pending_bands.popleft()
            if np.isnan(old_lo):
                err = 1.0
            else:
                err = 0.0 if (old_lo <= realized_map_mmhg <= old_hi) else 1.0
            self.error_history.append(err)
            self.alpha_m = float(self.alpha_m + self.gamma_aci * (self.alpha_target - err))

        return TrackABand(
            alpha_m=self.alpha_m,
            lower_mmhg=float(lo),
            upper_mmhg=float(hi),
            held_for_artifact=False,
        )

    def _radius_for_alpha(self, alpha: float) -> float:
        q = float(np.clip(1.0 - alpha, 0.0, 1.0))
        return float(np.quantile(self.cal_abs_residuals, q))

    def theorem2_part1_bound(self) -> float:
        """Theoretical finite-horizon miscoverage deviation bound from Theorem 2 Part (1)."""
        m = max(1, len(self.error_history))
        num = max(self.alpha_init, 1.0 - self.alpha_init) + self.gamma_aci * (2 * self.tau + 1)
        return float(num / (self.gamma_aci * m))


@dataclass
class CalibrationRecord:
    u_cov: np.ndarray            # 6-dim covariate: (MAP, HR, EtCO2, NEE, q_bar, Phase)
    p_end: Dict[str, float]      # Marginal posteriors p_c(x_i)
    u_end: Dict[str, float]      # Vacuities u^end_c(x_i)
    y_soft: Dict[str, float]     # Dawid-Skene soft labels y_{i,c} in [0, 1]
    map_drift_30s: float         # |MAP_t - MAP_hat_{t|t-30s}|
    phase: str                   # e.g., "induction" | "maintenance" | "emergence"
    sqi_bin: str                 # "high" | "low"


@dataclass
class TrackBResult:
    sets_by_endotype: Dict[str, Set[int]]   # Tri-state: {0}, {1}, or {0, 1}
    quantiles: Dict[str, float]
    active_stratum: str
    ess_g: float
    unresolved_set: List[str]               # U_t = {c : S^(B)_{alpha,c} == {0, 1}}


class LogisticDensityRatioEstimator:
    """Out-of-sample covariate shift density-ratio model r_hat_g(u) in [0.1, 10] with E_cal[r]=1."""

    def __init__(self, r_min: float = 0.1, r_max: float = 10.0, l2_reg: float = 1.0) -> None:
        self.r_min = r_min
        self.r_max = r_max
        self.l2_reg = l2_reg
        self.w: Optional[np.ndarray] = None
        self.b: float = 0.0
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.norm_factor_: float = 1.0

    def fit(self, u_cal: np.ndarray, u_unlabeled_target: np.ndarray) -> "LogisticDensityRatioEstimator":
        """Fit binary domain classifier (cal=0 vs unlabeled target=1) strictly without target labels."""
        x_cal = np.asarray(u_cal, dtype=np.float64)
        x_tgt = np.asarray(u_unlabeled_target, dtype=np.float64)
        x_all = np.vstack([x_cal, x_tgt])
        y_all = np.concatenate([np.zeros(len(x_cal)), np.ones(len(x_tgt))])

        self.mean_ = np.mean(x_all, axis=0)
        self.std_ = np.std(x_all, axis=0) + 1e-6
        xs = (x_all - self.mean_) / self.std_
        d = xs.shape[1]

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w, b = params[:d], params[d]
            z = np.clip(xs @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            loss = float(np.mean(np.log1p(np.exp(z)) - y_all * z) + 0.5 * self.l2_reg * np.sum(w ** 2) / len(xs))
            diff = (p - y_all) / len(xs)
            gw = xs.T @ diff + (self.l2_reg / len(xs)) * w
            gb = float(np.sum(diff))
            return loss, np.append(gw, gb)

        if _HAS_SCIPY:
            res = _sp_minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="BFGS")
            self.w = res.x[:d]
            self.b = float(res.x[d])
        else:
            # Exact damped Newton-Raphson (IRLS) for convex L2-regularized logistic regression
            x_aug = np.hstack([xs, np.ones((len(xs), 1), dtype=np.float64)])
            params = np.zeros(d + 1, dtype=np.float64)
            reg_mat = np.diag([self.l2_reg] * d + [1e-6])
            for _ in range(25):
                z = np.clip(x_aug @ params, -30.0, 30.0)
                p = 1.0 / (1.0 + np.exp(-z))
                w_diag = np.maximum(p * (1.0 - p), 1e-6)
                grad = x_aug.T @ (p - y_all) + reg_mat @ params
                hess = (x_aug.T * w_diag) @ x_aug + reg_mat
                step = np.linalg.solve(hess, grad)
                params -= step
                if float(np.linalg.norm(step)) < 1e-8:
                    break
            self.w = params[:d]
            self.b = float(params[d])

        # Enforce exact E_{P_cal}[r_hat(u)] = 1 normalization on calibration split
        prior_odds = len(x_cal) / max(len(x_tgt), 1)
        raw_cal = self._raw_ratio(x_cal, prior_odds)
        self.norm_factor_ = float(np.mean(raw_cal)) if np.mean(raw_cal) > 1e-9 else 1.0
        self._prior_odds = prior_odds
        return self

    def _raw_ratio(self, u: np.ndarray, prior_odds: float) -> np.ndarray:
        if self.w is None or self.mean_ is None or self.std_ is None:
            return np.ones(len(u), dtype=np.float64)
        xs = (np.asarray(u, dtype=np.float64) - self.mean_) / self.std_
        log_odds = np.clip(xs @ self.w + self.b, -10.0, 10.0)
        r = prior_odds * np.exp(log_odds)
        return np.clip(r, self.r_min, self.r_max)

    def predict(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        if self.w is None:
            return np.ones(len(arr), dtype=np.float64)
        r = self._raw_ratio(arr, self._prior_odds) / self.norm_factor_
        return np.clip(r, self.r_min, self.r_max)


class TrackBLabelFreeWeightedCP:
    """Label-free weighted soft-label conformal predictor with ESS_g >= 50 fallback (Theorem 2 Part 2)."""

    def __init__(
        self,
        alpha: float = 0.10,
        eta_traj: float = 0.04,
        lambda_u: float = 1.0,
        ess_min: float = 50.0,
        use_density_ratio: bool = True,
    ) -> None:
        self.alpha = float(alpha)
        self.eta_traj = float(eta_traj)
        self.lambda_u = float(lambda_u)
        self.ess_min = float(ess_min)
        self.use_density_ratio = use_density_ratio
        self.cal_records: List[CalibrationRecord] = []
        self.ratio_estimators: Dict[str, LogisticDensityRatioEstimator] = {}

    def sigma_diff(self, map_drift_30s: float, u_end_c: float) -> float:
        """Exact local difficulty denominator Eq. (16)."""
        return float((1.0 + self.eta_traj * abs(map_drift_30s)) * (1.0 + self.lambda_u * u_end_c))

    def nonconformity_score(
        self,
        p_c: float,
        y: int,
        map_drift_30s: float,
        u_end_c: float,
    ) -> float:
        """Exact locally normalized nonconformity score Eq. (15)."""
        num = (1.0 - p_c) * y + p_c * (1 - y)
        return float(num / max(self.sigma_diff(map_drift_30s, u_end_c), 1e-9))

    def fit_calibration(
        self,
        cal_records: List[CalibrationRecord],
        unlabeled_target_u: Optional[np.ndarray] = None,
    ) -> None:
        """Store VitalDB calibration bank and fit out-of-sample r_hat_g on unlabeled target u_t."""
        self.cal_records = list(cal_records)
        self.ratio_estimators.clear()
        if not self.use_density_ratio or unlabeled_target_u is None or len(unlabeled_target_u) < 10:
            return
        u_cal_all = np.array([r.u_cov for r in self.cal_records], dtype=np.float64)
        self.ratio_estimators["global"] = LogisticDensityRatioEstimator().fit(u_cal_all, unlabeled_target_u)
        # Fit stratum-specific ratio models when sufficient calibration rows exist
        for phase in set(r.phase for r in self.cal_records):
            u_ph = np.array([r.u_cov for r in self.cal_records if r.phase == phase], dtype=np.float64)
            if len(u_ph) >= 30:
                self.ratio_estimators[f"phase:{phase}"] = LogisticDensityRatioEstimator().fit(u_ph, unlabeled_target_u)

    def _select_stratum(self, phase: str, sqi_bin: str) -> Tuple[str, List[CalibrationRecord], np.ndarray, float]:
        """Select finest stratum whose calibration-only ESS_g >= 50 (Phase x SQI -> Phase -> Global)."""
        candidates = [
            (f"phase_x_sqi:{phase}:{sqi_bin}", [r for r in self.cal_records if r.phase == phase and r.sqi_bin == sqi_bin]),
            (f"phase:{phase}", [r for r in self.cal_records if r.phase == phase]),
            ("global", list(self.cal_records)),
        ]
        for name, subset in candidates:
            if not subset:
                continue
            u_sub = np.array([r.u_cov for r in subset], dtype=np.float64)
            est = self.ratio_estimators.get(name) or self.ratio_estimators.get(f"phase:{phase}") or self.ratio_estimators.get("global")
            r_vals = est.predict(u_sub) if (est is not None and self.use_density_ratio) else np.ones(len(subset))
            # Calibration-only ESS_g independent of test point u_t (Sec. IV-D & Appendix A)
            ess = float((np.sum(r_vals) ** 2) / max(float(np.sum(r_vals ** 2)), 1e-12))
            if ess >= self.ess_min or name == "global":
                return name, subset, r_vals, ess
        return "global", list(self.cal_records), np.ones(len(self.cal_records)), float(len(self.cal_records))

    @staticmethod
    def _weighted_soft_quantile(
        scores_and_weights: List[Tuple[float, float]],
        level: float,
    ) -> float:
        """Compute exact weighted empirical quantile of Eq. (17) including p^w_{n+1} * delta_{+inf}."""
        ordered = sorted(scores_and_weights, key=lambda pair: pair[0])
        cum_w = 0.0
        for score, weight in ordered:
            cum_w += weight
            if cum_w >= level - 1e-12:
                return float(score)
        return float(np.inf)

    def predict_sets(
        self,
        u_test: np.ndarray,
        p_end_test: Dict[str, float],
        u_end_test: Dict[str, float],
        map_drift_30s: float,
        phase: str = "maintenance",
        sqi_bin: str = "high",
    ) -> TrackBResult:
        """Compute Eq. (17) soft-label weighted conformal tri-state sets for all 9 endotypes."""
        if not self.cal_records:
            return TrackBResult(
                sets_by_endotype={c: {0, 1} for c in ENDOTYPES},
                quantiles={c: float(np.inf) for c in ENDOTYPES},
                active_stratum="empty_cal",
                ess_g=0.0,
                unresolved_set=list(ENDOTYPES),
            )

        stratum_name, subset, r_cal, ess_g = self._select_stratum(phase, sqi_bin)
        est = (
            self.ratio_estimators.get(stratum_name)
            or self.ratio_estimators.get(f"phase:{phase}")
            or self.ratio_estimators.get("global")
        )
        r_test = float(est.predict(u_test)[0]) if (est is not None and self.use_density_ratio) else 1.0
        denom = float(np.sum(r_cal) + r_test)
        p_w_cal = r_cal / max(denom, 1e-12)
        p_w_test = r_test / max(denom, 1e-12)

        sets_out: Dict[str, Set[int]] = {}
        quantiles_out: Dict[str, float] = {}
        unresolved: List[str] = []

        for c in ENDOTYPES:
            atoms: List[Tuple[float, float]] = [(float(np.inf), p_w_test)]
            for idx, rec in enumerate(subset):
                pw = float(p_w_cal[idx])
                yc = float(np.clip(rec.y_soft.get(c, 0.0), 0.0, 1.0))
                s1 = self.nonconformity_score(rec.p_end[c], 1, rec.map_drift_30s, rec.u_end[c])
                s0 = self.nonconformity_score(rec.p_end[c], 0, rec.map_drift_30s, rec.u_end[c])
                if yc > 0.0:
                    atoms.append((s1, pw * yc))
                if (1.0 - yc) > 0.0:
                    atoms.append((s0, pw * (1.0 - yc)))

            q_hat = self._weighted_soft_quantile(atoms, 1.0 - self.alpha)
            quantiles_out[c] = q_hat

            s_test_0 = self.nonconformity_score(p_end_test[c], 0, map_drift_30s, u_end_test[c])
            s_test_1 = self.nonconformity_score(p_end_test[c], 1, map_drift_30s, u_end_test[c])
            c_set: Set[int] = set()
            if s_test_0 <= q_hat + 1e-12:
                c_set.add(0)
            if s_test_1 <= q_hat + 1e-12:
                c_set.add(1)
            # Empty-set safety fallback: {} -> {0, 1}
            if not c_set:
                c_set = {0, 1}
            sets_out[c] = c_set
            if c_set == {0, 1}:
                unresolved.append(c)

        return TrackBResult(
            sets_by_endotype=sets_out,
            quantiles=quantiles_out,
            active_stratum=stratum_name,
            ess_g=ess_g,
            unresolved_set=unresolved,
        )
