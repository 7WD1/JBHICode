"""Layer 2: Singularity-Free Dimensionless Four-State UKF-ODE & Back-Pressure Conservation.

Implements Main Text Sec. IV-C3 Eq. (12) and Supplementary Appendix B Eqs. (S14)-(S20):
- Dimensionless normalized physiological state around quiet post-induction baseline (V0, R0, E_es0)
  and P_ref = 10 mmHg:
      theta_tilde_t = (V_tilde, R_tilde, E_tilde, P_it_tilde)^T
- Continuous-time ODE (Eqs. S15-S18) integrated via RK4 (dt = 0.2 s) with positivity floors
  V_tilde >= 0.20, R_tilde >= 0.25, E_tilde >= 0.25, P_it_tilde >= 0:
      dV/dt    = -(V - 1)/tau_V + u_fluid - u_bleed - gamma_ven * u_anes
      dR/dt    = -(R - 1)/tau_R + s_vaso * g_abg * u_NEE - gamma_vas * u_anes
      dE/dt    = -(E - 1)/tau_E + u_ino - gamma_dep * u_anes
      dP_it/dt = -(P_it - P_it0)/tau_P + gamma_v * dP_plat + gamma_in * dP_insuff
- Baseline-normalized sign-locked Frank-Starling-afterload coupling (Eq. S19):
      SV(t) / SV_0 = K_0 * [E^{s_ino} * max(V - c_P * P_it, 0.15)] / [E^{s_ino} + c_a * R^{s_after}]
  with K_0 = (1 + c_a) / max(1 - c_P * P_it0, 0.15), guaranteeing SV(0)/SV_0 === 1 and
  MAP_hat(0) === MAP_0 for every (s_ino, s_after) in {+1, -1}^2.
  Under HOCM/SAM (s_ino = -1, s_after = -1), elevated contractility paradoxically lowers SV
  while raising afterload restores SV.
- Right-atrial back-pressure P_ra(t) = CVP(t) if measured else
      max(4.0, 6.0 + 0.35*PEEP + 0.15*(P_plat - PEEP) + 0.20*P_insuff)
- 9-sigma-point Unscented Kalman Filter (alpha = 1e-3, beta = 2, kappa = 0) with locked
  Q^UKF = diag(2, 4, 2, 1) * 1e-3, R^UKF = diag(0.04, 0.05, 0.06, 0.03).
- 30 s log-differential conservation residual eps_res(t) (Eq. 12) contracting stop_gradient
  log-MAP Jacobian g_{theta,t} against endotype state directions.
- 180 s Pearl do(.) counterfactual rollouts with 90% prediction bands; switches to qualitative
  counterfactuals when tr(Sigma^UKF) > theta_id = 0.35.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class UKFControls:
    u_fluid: float = 0.0
    u_bleed: float = 0.0
    u_nee: float = 0.0
    u_ino: float = 0.0
    u_anes: float = 0.0
    delta_p_plat: float = 0.0
    delta_p_insuff: float = 0.0


@dataclass
class UKFState:
    theta: np.ndarray          # [V_tilde, R_tilde, E_tilde, P_it_tilde]
    cov: np.ndarray            # 4x4 Sigma^UKF
    map_pred_mmhg: float
    sv_ratio: float
    p_ra_mmhg: float
    identifiable: bool         # True iff tr(Sigma^UKF) <= theta_id = 0.35


@dataclass
class CounterfactualRollout:
    action_name: str
    times_sec: np.ndarray
    map_mean_mmhg: np.ndarray
    map_lower_90: np.ndarray
    map_upper_90: np.ndarray
    delta_map_180s: float
    qualitative_only: bool
    qualitative_direction: str   # "increase" | "decrease" | "neutral"


# Locked 30 s unit state directions Delta theta_c and HR shifts for Eq. (12)
ENDOTYPE_STATE_DIRECTIONS: Dict[str, Tuple[np.ndarray, float]] = {
    "C1a": (np.array([-0.15, -0.75, -0.20, 0.00]), -0.05),
    "C1b": (np.array([-0.10, -0.85,  0.00, 0.00]), +0.05),
    "C2":  (np.array([-0.85, +0.20,  0.00, 0.00]), +0.12),
    "C3a": (np.array([+0.05, +0.10, -0.85, 0.00]), +0.04),
    "C3b": (np.array([-0.30, -0.45, +0.35, 0.00]), +0.08),
    "C4a": (np.array([-0.25, +0.10,  0.00, +0.80]), +0.05),
    "C4b": (np.array([+0.15, +0.15, -0.25, +0.65]), +0.10),
    "C5a": (np.array([ 0.00,  0.00,  0.00,  0.00]), -0.35),
    "C5b": (np.array([-0.15,  0.00,  0.00,  0.00]), +0.35),
}


class FourStateUKFODE:
    """Dimensionless four-state cardiovascular-intrathoracic UKF-ODE solver (<20 ms)."""

    # Locked constants from Supplementary Table SI
    TAU_V = 180.0
    TAU_R = 45.0
    TAU_E = 60.0
    TAU_P = 20.0
    C_P = 0.22
    C_A = 0.45
    GAMMA_VEN = 0.18
    GAMMA_VAS = 0.35
    GAMMA_DEP = 0.22
    GAMMA_V = 0.04
    GAMMA_IN = 0.05
    P_REF = 10.0

    FLOORS = np.array([0.20, 0.25, 0.25, 0.00], dtype=np.float64)
    Q_UKF = np.diag([2.0e-3, 4.0e-3, 2.0e-3, 1.0e-3])
    R_UKF = np.diag([0.04, 0.05, 0.06, 0.03])

    def __init__(
        self,
        map_0: float = 82.0,
        hr_0: float = 72.0,
        p_it_0: float = 0.5,
        p_ra_0: float = 7.0,
        dt_sec: float = 0.2,
        theta_id: float = 0.35,
        epsilon_p: float = 5.0,
        use_backpressure_pra: bool = True,
    ) -> None:
        self.map_0 = float(map_0)
        self.hr_0 = float(hr_0)
        self.p_it_0 = float(p_it_0)
        self.p_ra_0 = float(p_ra_0)
        self.dt_sec = float(dt_sec)
        self.theta_id = float(theta_id)
        self.epsilon_p = float(epsilon_p)
        self.use_backpressure_pra = use_backpressure_pra

        # Exact baseline normalization constant K_0 (Appendix B Eq. S19)
        self.k_0 = (1.0 + self.C_A) / max(1.0 - self.C_P * self.p_it_0, 0.15)

        # 9-sigma-point UKF weights (n=4, alpha=1e-3, beta=2, kappa=0)
        self.n = 4
        alpha, beta, kappa = 1e-3, 2.0, 0.0
        lam = (alpha ** 2) * (self.n + kappa) - self.n
        self._scale = float(np.sqrt(self.n + lam))
        self.wm = np.full(2 * self.n + 1, 0.5 / (self.n + lam), dtype=np.float64)
        self.wc = np.full(2 * self.n + 1, 0.5 / (self.n + lam), dtype=np.float64)
        self.wm[0] = lam / (self.n + lam)
        self.wc[0] = lam / (self.n + lam) + (1.0 - alpha ** 2 + beta)

        self.theta = np.array([1.0, 1.0, 1.0, self.p_it_0], dtype=np.float64)
        self.cov = np.diag([0.02, 0.02, 0.02, 0.01])

    @staticmethod
    def estimate_p_ra(
        cvp_mmhg: Optional[float] = None,
        peep_cmh2o: float = 5.0,
        p_plat_cmh2o: float = 16.0,
        p_insuff_mmhg: float = 0.0,
        use_backpressure: bool = True,
    ) -> float:
        """Measured CVP or respiratory/insufflation back-pressure estimate P_ra(t) (Appendix B)."""
        if not use_backpressure:
            return 0.0
        if cvp_mmhg is not None:
            return float(cvp_mmhg)
        est = 6.0 + 0.35 * peep_cmh2o + 0.15 * max(0.0, p_plat_cmh2o - peep_cmh2o) + 0.20 * p_insuff_mmhg
        return float(max(4.0, est))

    def _clamp(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(x, self.FLOORS)

    def _rhs(
        self,
        theta: np.ndarray,
        ctrl: UKFControls,
        s_vaso: int = +1,
        g_abg: float = 1.0,
    ) -> np.ndarray:
        v, r, e, p_it = theta
        dv = -(v - 1.0) / self.TAU_V + ctrl.u_fluid - ctrl.u_bleed - self.GAMMA_VEN * ctrl.u_anes
        dr = -(r - 1.0) / self.TAU_R + s_vaso * g_abg * ctrl.u_nee - self.GAMMA_VAS * ctrl.u_anes
        de = -(e - 1.0) / self.TAU_E + ctrl.u_ino - self.GAMMA_DEP * ctrl.u_anes
        dp = -(p_it - self.p_it_0) / self.TAU_P + self.GAMMA_V * ctrl.delta_p_plat + self.GAMMA_IN * ctrl.delta_p_insuff
        return np.array([dv, dr, de, dp], dtype=np.float64)

    def rk4_step(
        self,
        theta: np.ndarray,
        ctrl: UKFControls,
        s_vaso: int = +1,
        g_abg: float = 1.0,
        dt: Optional[float] = None,
    ) -> np.ndarray:
        """Single singularity-free RK4 substep (dt = 0.2 s) with positivity clamps."""
        h = self.dt_sec if dt is None else float(dt)
        k1 = self._rhs(theta, ctrl, s_vaso, g_abg)
        k2 = self._rhs(self._clamp(theta + 0.5 * h * k1), ctrl, s_vaso, g_abg)
        k3 = self._rhs(self._clamp(theta + 0.5 * h * k2), ctrl, s_vaso, g_abg)
        k4 = self._rhs(self._clamp(theta + h * k3), ctrl, s_vaso, g_abg)
        return self._clamp(theta + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))

    def stroke_volume_ratio(
        self,
        theta: np.ndarray,
        s_ino: int = +1,
        s_after: int = +1,
    ) -> float:
        """Exact baseline-normalized Frank-Starling-afterload coupling Eq. (S19)."""
        v, r, e, p_it = self._clamp(theta)
        e_pow = e if s_ino == +1 else (1.0 / e)
        r_pow = r if s_after == +1 else (1.0 / r)
        num = e_pow * max(v - self.C_P * p_it, 0.15)
        den = e_pow + self.C_A * r_pow
        return float(self.k_0 * num / den)

    def predict_map(
        self,
        theta: np.ndarray,
        hr_bpm: float,
        p_ra_mmhg: float,
        s_ino: int = +1,
        s_after: int = +1,
    ) -> float:
        """Predict MAP(t) = P_ra(t) + (MAP_0 - P_ra0) * (HR/HR_0) * (SV/SV_0) * R_tilde."""
        sv_r = self.stroke_volume_ratio(theta, s_ino=s_ino, s_after=s_after)
        r_tilde = float(max(theta[1], self.FLOORS[1]))
        grad_0 = max(self.map_0 - (self.p_ra_0 if self.use_backpressure_pra else 0.0), self.epsilon_p)
        p_ra = p_ra_mmhg if self.use_backpressure_pra else 0.0
        return float(p_ra + grad_0 * (hr_bpm / max(self.hr_0, 1.0)) * sv_r * r_tilde)

    def _measurement_model(self, theta: np.ndarray) -> np.ndarray:
        """Four orthogonal anchors: [(-dPPV/EtCO2 ~ V), (tau_WK ~ R), (dP/dt_max ~ E), (P_plat/PEEP ~ P_it)]."""
        return self._clamp(theta).copy()

    def _sigma_points(self, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
        cov_sym = 0.5 * (cov + cov.T) + 1e-8 * np.eye(self.n)
        chol = np.linalg.cholesky(cov_sym)
        pts = np.zeros((2 * self.n + 1, self.n), dtype=np.float64)
        pts[0] = self._clamp(mean)
        for i in range(self.n):
            offset = self._scale * chol[:, i]
            pts[i + 1] = self._clamp(mean + offset)
            pts[self.n + i + 1] = self._clamp(mean - offset)
        return pts

    def ukf_update(
        self,
        z_obs: np.ndarray,
        ctrl: UKFControls,
        hr_bpm: float,
        p_ra_mmhg: float,
        s_ino: int = +1,
        s_after: int = +1,
        s_vaso: int = +1,
        g_abg: float = 1.0,
        duration_sec: float = 1.0,
    ) -> UKFState:
        """Advance 9-sigma-point UKF over duration_sec (in 0.2 s RK4 substeps) and assimilate z_obs."""
        n_sub = max(1, int(round(duration_sec / self.dt_sec)))
        sigmas = self._sigma_points(self.theta, self.cov)
        propagated = np.zeros_like(sigmas)
        for i in range(sigmas.shape[0]):
            x = sigmas[i].copy()
            for _ in range(n_sub):
                x = self.rk4_step(x, ctrl, s_vaso=s_vaso, g_abg=g_abg)
            propagated[i] = x

        x_pred = self._clamp(np.sum(self.wm[:, None] * propagated, axis=0))
        dx = propagated - x_pred[None, :]
        p_pred = self.Q_UKF.copy()
        for i in range(propagated.shape[0]):
            p_pred += self.wc[i] * np.outer(dx[i], dx[i])

        # Measurement update
        z_sigmas = np.array([self._measurement_model(p) for p in propagated])
        z_pred = np.sum(self.wm[:, None] * z_sigmas, axis=0)
        dz = z_sigmas - z_pred[None, :]
        s_cov = self.R_UKF.copy()
        cross_cov = np.zeros((self.n, self.n), dtype=np.float64)
        for i in range(propagated.shape[0]):
            s_cov += self.wc[i] * np.outer(dz[i], dz[i])
            cross_cov += self.wc[i] * np.outer(dx[i], dz[i])

        kalman_gain = cross_cov @ np.linalg.inv(s_cov)
        self.theta = self._clamp(x_pred + kalman_gain @ (np.asarray(z_obs, dtype=np.float64) - z_pred))
        self.cov = p_pred - kalman_gain @ s_cov @ kalman_gain.T
        self.cov = 0.5 * (self.cov + self.cov.T) + 1e-8 * np.eye(self.n)

        map_pred = self.predict_map(self.theta, hr_bpm, p_ra_mmhg, s_ino=s_ino, s_after=s_after)
        sv_r = self.stroke_volume_ratio(self.theta, s_ino=s_ino, s_after=s_after)
        return UKFState(
            theta=self.theta.copy(),
            cov=self.cov.copy(),
            map_pred_mmhg=map_pred,
            sv_ratio=sv_r,
            p_ra_mmhg=p_ra_mmhg,
            identifiable=(float(np.trace(self.cov)) <= self.theta_id),
        )

    def log_map_jacobian(
        self,
        theta: np.ndarray,
        hr_bpm: float,
        p_ra_mmhg: float,
        s_ino: int = +1,
        s_after: int = +1,
        eps: float = 1e-4,
    ) -> np.ndarray:
        """Compute stop_gradient Jacobian g_{theta,t} = grad_theta ln(max(MAP - P_ra, eps_P)) in R^4."""
        grad = np.zeros(self.n, dtype=np.float64)
        p_ra_eff = p_ra_mmhg if self.use_backpressure_pra else 0.0
        for i in range(self.n):
            tp = theta.copy()
            tm = theta.copy()
            tp[i] += eps
            tm[i] = max(self.FLOORS[i], tm[i] - eps)
            mp = max(self.predict_map(tp, hr_bpm, p_ra_mmhg, s_ino, s_after) - p_ra_eff, self.epsilon_p)
            mm = max(self.predict_map(tm, hr_bpm, p_ra_mmhg, s_ino, s_after) - p_ra_eff, self.epsilon_p)
            grad[i] = (np.log(mp) - np.log(mm)) / max(tp[i] - tm[i], 1e-8)
        return grad

    def conservation_residual(
        self,
        map_now: float,
        map_prev_30s: float,
        p_ra_now: float,
        p_ra_prev_30s: float,
        p_endotypes: Dict[str, float],
        hr_bpm: float,
        s_ino: int = +1,
        s_after: int = +1,
    ) -> float:
        """Exact implementation of 30 s back-pressure conservation residual eps_res(t) Eq. (12)."""
        p_ra_cur = p_ra_now if self.use_backpressure_pra else 0.0
        p_ra_old = p_ra_prev_30s if self.use_backpressure_pra else 0.0
        delta_ln_grad = np.log(max(map_now - p_ra_cur, self.epsilon_p)) - np.log(
            max(map_prev_30s - p_ra_old, self.epsilon_p)
        )
        g_theta = self.log_map_jacobian(self.theta, hr_bpm, p_ra_now, s_ino=s_ino, s_after=s_after)
        expected_shift = 0.0
        for c, pc in p_endotypes.items():
            d_theta_c, d_ln_hr_c = ENDOTYPE_STATE_DIRECTIONS[c]
            zeta_c = float(np.dot(g_theta, d_theta_c) + d_ln_hr_c)
            expected_shift += pc * zeta_c
        return float(delta_ln_grad - expected_shift)

    def counterfactual_rollout(
        self,
        action_name: str,
        ctrl: UKFControls,
        hr_bpm: float,
        p_ra_mmhg: float,
        s_ino: int = +1,
        s_after: int = +1,
        s_vaso: int = +1,
        g_abg: float = 1.0,
        horizon_sec: float = 180.0,
        sample_every_sec: float = 10.0,
    ) -> CounterfactualRollout:
        """Run 180 s S_{i,t}-locked Pearl do(.) rollout propagating 9 sigma points for 90% bands."""
        qualitative_only = float(np.trace(self.cov)) > self.theta_id
        sigmas = self._sigma_points(self.theta, self.cov)
        n_steps = int(round(horizon_sec / self.dt_sec))
        rec_stride = max(1, int(round(sample_every_sec / self.dt_sec)))

        times = [0.0]
        cur = sigmas.copy()

        def sigma_map_stats(s_pts: np.ndarray) -> Tuple[float, float, float]:
            maps = np.array(
                [self.predict_map(p, hr_bpm, p_ra_mmhg, s_ino=s_ino, s_after=s_after) for p in s_pts]
            )
            mean_m = float(np.sum(self.wm * maps))
            var_m = float(max(0.0, np.sum(self.wc * ((maps - mean_m) ** 2))))
            half_90 = 1.64485 * np.sqrt(var_m)
            return mean_m, mean_m - half_90, mean_m + half_90

        m0, lo0, hi0 = sigma_map_stats(cur)
        means, lowers, uppers = [m0], [lo0], [hi0]

        for step in range(1, n_steps + 1):
            for i in range(cur.shape[0]):
                cur[i] = self.rk4_step(cur[i], ctrl, s_vaso=s_vaso, g_abg=g_abg)
            if step % rec_stride == 0 or step == n_steps:
                times.append(step * self.dt_sec)
                mm, lo, hi = sigma_map_stats(cur)
                means.append(mm)
                lowers.append(lo)
                uppers.append(hi)

        delta_180 = means[-1] - means[0]
        direction = "increase" if delta_180 > 2.0 else ("decrease" if delta_180 < -2.0 else "neutral")
        return CounterfactualRollout(
            action_name=action_name,
            times_sec=np.array(times),
            map_mean_mmhg=np.array(means),
            map_lower_90=np.array(lowers),
            map_upper_90=np.array(uppers),
            delta_map_180s=float(delta_180),
            qualitative_only=qualitative_only,
            qualitative_direction=direction,
        )
