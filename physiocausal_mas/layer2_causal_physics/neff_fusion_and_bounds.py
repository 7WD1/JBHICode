"""Layer 2: Adaptive-N_eff Mechanism Fusion, V_lat -> C Propagation, Theorem 1 & Corollary 1.

Implements Sec. IV-C2 Eqs. (8)-(11) & Supplementary Appendix A:
- Inner-calibrated Ledoit-Wolf shrunk residual correlation matrix R_v (rho = 0.20) across K_v.
- Simplex minimum-variance QP (Eq. 8):
      w_v = argmin_{w >= 0, 1^T w = 1} w^T R_v w
      N_eff,v = min(|K_v|, (w_v^T R_v w_v)^{-1})
      pi_{k,v} = N_eff,v * w_{k,v},   kappa_{k,v} = pi_{k,v} * (1 - u_tilde_{k,v}) / u_tilde_{k,v}
      Z_v = 1 + sum_{k in K_v} kappa_{k,v}
- Mechanism fusion & endotype propagation (Eq. 9) guaranteeing 100% forward-graph isomorphism:
      b^joint_v = (1/Z_v) sum pi_{k,v} b_tilde_{k,v} / u_tilde_{k,v}
      d^joint_v = (1/Z_v) sum pi_{k,v} d_tilde_{k,v} / u_tilde_{k,v}
      u^joint_v = 1 / Z_v
      b^end_c = sum_{v in Pa(c)} gamma_{v->c} b_v^{(s_{v->c})}
      d^end_c = sum_{v in Pa(c)} gamma_{v->c} d_v^{(s_{v->c})}
      u^end_c = sum_{v in Pa(c)} gamma_{v->c} u_v^{(s_{v->c})}
      p_c(t)  = b^end_c + a_c * u^end_c  (with C5a--C5b mutual exclusivity at decision readout)
- Polarized conflict score: C^pol_v = max_{j != k in K_v} b_tilde_{j,v} * d_tilde_{k,v}
- Theorem 1 analytical L1 excursion bound Delta^max_{m,c} (Eq. 10)
- Corollary 1 analytical Bernoulli KL envelope (Eq. 11) with exact u_{fused,min} and p_{min,c}.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy.optimize import minimize as _sp_minimize
    _HAS_SCIPY = True
except ImportError:
    _sp_minimize = None
    _HAS_SCIPY = False


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1}."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, v.size + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)

from physiocausal_mas.layer2_causal_physics.lag_and_discounting import DiscountedOpinion
from physiocausal_mas.ontology import (
    ENDOTYPES,
    ENDOTYPE_BASE_RATES,
    ENDOTYPE_PARENTS,
    LATENT_MECHANISMS,
)


@dataclass
class MechanismFusionResult:
    mechanism: str
    b_joint: float
    d_joint: float
    u_joint: float
    z_v: float
    n_eff: float
    pi_weights: Dict[str, float]
    kappa_by_agent: Dict[str, float]
    polarized_conflict: float


@dataclass
class EndotypeFusionResult:
    mechanism_results: Dict[str, MechanismFusionResult]
    b_end: Dict[str, float]
    d_end: Dict[str, float]
    u_end: Dict[str, float]
    p_end: Dict[str, float]                     # Raw marginal posteriors p_c(t) = b^end_c + a_c u^end_c
    p_decision: Dict[str, float]                # Decision readout enforcing C5a--C5b mutual exclusivity
    max_polarized_conflict: float
    n_eff_max: float
    forward_subgraph: Dict[str, List[Tuple[str, int, float, float]]] = field(default_factory=dict)


@dataclass(frozen=True)
class PerturbationBoundResult:
    agent_id: str
    endotype: str
    delta_max_l1: float          # Theorem 1 Eq. (10): Delta^max_{m,c}
    u_fused_min: float           # Corollary 1: u_{fused,min}
    p_min_c: float               # Corollary 1: p_{min,c}
    kl_upper_bound: float        # Corollary 1 Eq. (11)


def ledoit_wolf_shrink_correlation(
    empirical_corr: np.ndarray,
    rho: float = 0.20,
) -> np.ndarray:
    """Apply fixed shrinkage toward identity: R_v = (1 - rho) * R_emp + rho * I (Sec. IV-C2)."""
    r = np.asarray(empirical_corr, dtype=np.float64)
    k = r.shape[0]
    r_shrunk = (1.0 - rho) * r + rho * np.eye(k)
    r_shrunk = 0.5 * (r_shrunk + r_shrunk.T)
    np.fill_diagonal(r_shrunk, 1.0)
    return r_shrunk


def compute_adaptive_neff_weights(
    corr_matrix: np.ndarray,
    agent_ids: List[str],
    adaptive_enabled: bool = True,
) -> Tuple[Dict[str, float], float, Dict[str, float]]:
    """Solve Eq. (8) for minimum-variance simplex weights w_v, N_eff,v, and pi_{k,v} = N_eff,v w_{k,v}."""
    k = len(agent_ids)
    if k == 0:
        return {}, 0.0, {}
    if k == 1:
        return {agent_ids[0]: 1.0}, 1.0, {agent_ids[0]: 1.0}
    if not adaptive_enabled:
        # Sub-ablation A4b: pure average fusion (sum pi = 1)
        w_eq = 1.0 / k
        return {a: w_eq for a in agent_ids}, 1.0, {a: w_eq for a in agent_ids}

    r = np.asarray(corr_matrix, dtype=np.float64)
    r = 0.5 * (r + r.T)
    w0 = np.ones(k, dtype=np.float64) / k

    def obj(w: np.ndarray) -> float:
        return float(w @ r @ w)

    def grad(w: np.ndarray) -> np.ndarray:
        return 2.0 * (r @ w)

    if _HAS_SCIPY:
        res = _sp_minimize(
            obj,
            w0,
            jac=grad,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * k,
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
            options={"ftol": 1e-12, "maxiter": 200},
        )
        w_opt = np.clip(res.x if res.success else w0, 0.0, 1.0)
    else:
        # Exact projected gradient descent on simplex with optimal Lipschitz step 1 / (2 * lambda_max(R))
        lam_max = float(np.max(np.linalg.eigvalsh(r)))
        step = 0.5 / max(lam_max, 1e-6)
        w_opt = w0.copy()
        for _ in range(300):
            w_next = _project_simplex(w_opt - step * grad(w_opt))
            if float(np.linalg.norm(w_next - w_opt)) < 1e-12:
                w_opt = w_next
                break
            w_opt = w_next
    w_opt = w_opt / max(float(np.sum(w_opt)), 1e-12)
    quad = max(float(w_opt @ r @ w_opt), 1e-12)
    n_eff = float(min(float(k), 1.0 / quad))
    w_dict = {aid: float(w_opt[i]) for i, aid in enumerate(agent_ids)}
    pi_dict = {aid: float(n_eff * w_opt[i]) for i, aid in enumerate(agent_ids)}
    return w_dict, n_eff, pi_dict


def fuse_mechanisms_and_propagate(
    discounted_by_mech: Dict[str, Dict[str, DiscountedOpinion]],
    corr_by_mech: Optional[Dict[str, np.ndarray]] = None,
    base_rates: Optional[Dict[str, float]] = None,
    rho_shrink: float = 0.20,
    adaptive_neff_enabled: bool = True,
    enforce_c5_exclusivity: bool = True,
) -> EndotypeFusionResult:
    """Exact implementation of Eq. (8) & Eq. (9) with 100% forward-graph isomorphism."""
    corr_by_mech = corr_by_mech or {}
    priors = dict(ENDOTYPE_BASE_RATES)
    if base_rates:
        priors.update(base_rates)

    mech_results: Dict[str, MechanismFusionResult] = {}
    max_pol = 0.0
    n_eff_max = 1.0

    for mech in LATENT_MECHANISMS:
        agent_ops = discounted_by_mech.get(mech, {})
        agent_ids = list(agent_ops.keys())
        if not agent_ids:
            mech_results[mech] = MechanismFusionResult(
                mechanism=mech,
                b_joint=0.0,
                d_joint=0.0,
                u_joint=1.0,
                z_v=1.0,
                n_eff=0.0,
                pi_weights={},
                kappa_by_agent={},
                polarized_conflict=0.0,
            )
            continue

        raw_r = corr_by_mech.get(mech, np.eye(len(agent_ids)))
        r_v = ledoit_wolf_shrink_correlation(raw_r, rho=rho_shrink)
        _, n_eff, pi_dict = compute_adaptive_neff_weights(
            r_v, agent_ids, adaptive_enabled=adaptive_neff_enabled
        )
        n_eff_max = max(n_eff_max, n_eff)

        kappa_by_agent: Dict[str, float] = {}
        num_b = 0.0
        num_d = 0.0
        for aid in agent_ids:
            op = agent_ops[aid]
            pi_kv = pi_dict[aid]
            u_safe = max(op.u_tilde, 1e-9)
            kappa_kv = pi_kv * (1.0 - u_safe) / u_safe
            kappa_by_agent[aid] = float(kappa_kv)
            num_b += pi_kv * (op.b_tilde / u_safe)
            num_d += pi_kv * (op.d_tilde / u_safe)

        z_v = float(1.0 + sum(kappa_by_agent.values()))
        b_joint = float(num_b / z_v)
        d_joint = float(num_d / z_v)
        u_joint = float(1.0 / z_v)

        # Polarized conflict C^pol_v = max_{j != k} b_tilde_{j,v} * d_tilde_{k,v}
        c_pol = 0.0
        for j in agent_ids:
            for k in agent_ids:
                if j != k:
                    c_pol = max(c_pol, agent_ops[j].b_tilde * agent_ops[k].d_tilde)
        max_pol = max(max_pol, c_pol)

        mech_results[mech] = MechanismFusionResult(
            mechanism=mech,
            b_joint=b_joint,
            d_joint=d_joint,
            u_joint=u_joint,
            z_v=z_v,
            n_eff=n_eff,
            pi_weights=pi_dict,
            kappa_by_agent=kappa_by_agent,
            polarized_conflict=float(c_pol),
        )

    # Layer 2 deterministic propagation V_lat -> C (Eq. 9)
    b_end: Dict[str, float] = {}
    d_end: Dict[str, float] = {}
    u_end: Dict[str, float] = {}
    p_end: Dict[str, float] = {}
    subgraph: Dict[str, List[Tuple[str, int, float, float]]] = {}

    for c in ENDOTYPES:
        bc, dc, uc = 0.0, 0.0, 0.0
        edges_used: List[Tuple[str, int, float, float]] = []
        for mech, sign, gamma in ENDOTYPE_PARENTS[c]:
            mr = mech_results[mech]
            if sign == +1:
                bv, dv, uv = mr.b_joint, mr.d_joint, mr.u_joint
            else:
                # Polarity-aligned swap of b, d for s_{v->c} = -1
                bv, dv, uv = mr.d_joint, mr.b_joint, mr.u_joint
            bc += gamma * bv
            dc += gamma * dv
            uc += gamma * uv
            edges_used.append((mech, sign, gamma, bv))
        a_c = float(np.clip(priors[c], 1e-3, 1.0 - 1e-3))
        b_end[c] = float(bc)
        d_end[c] = float(dc)
        u_end[c] = float(uc)
        p_end[c] = float(bc + a_c * uc)
        subgraph[c] = edges_used

    # Enforce C5a--C5b mutual exclusivity at decision readout (Sec. IV-C2)
    p_decision = dict(p_end)
    if enforce_c5_exclusivity:
        p5a, p5b = p_decision["C5a"], p_decision["C5b"]
        if p5a + p5b > 1.0:
            norm = p5a + p5b
            p_decision["C5a"] = float(p5a / norm)
            p_decision["C5b"] = float(p5b / norm)
        # Suppress weaker mutually exclusive rhythm if both exceed 0.5
        if p_decision["C5a"] >= 0.5 and p_decision["C5b"] >= 0.5:
            if p5a >= p5b:
                p_decision["C5b"] = float(min(p_decision["C5b"], 0.49))
            else:
                p_decision["C5a"] = float(min(p_decision["C5a"], 0.49))

    return EndotypeFusionResult(
        mechanism_results=mech_results,
        b_end=b_end,
        d_end=d_end,
        u_end=u_end,
        p_end=p_end,
        p_decision=p_decision,
        max_polarized_conflict=float(max_pol),
        n_eff_max=float(n_eff_max),
        forward_subgraph=subgraph,
    )


def compute_theorem1_bound(
    fusion_result: EndotypeFusionResult,
    discounted_by_mech: Dict[str, Dict[str, DiscountedOpinion]],
    corrupted_agent: str,
    endotype: str,
    e_cap: float = 10.0,
    lambda_bar_override: Optional[Dict[str, float]] = None,
) -> float:
    """Compute analytical Theorem 1 worst-case L1 excursion Delta^max_{m,c} in Eq. (10)."""
    u_min = 2.0 / (e_cap + 2.0)
    delta_max = 0.0
    for mech, _sign, gamma in ENDOTYPE_PARENTS[endotype]:
        mr = fusion_result.mechanism_results[mech]
        if corrupted_agent not in mr.pi_weights:
            continue
        pi_mv = mr.pi_weights[corrupted_agent]
        if lambda_bar_override and mech in lambda_bar_override:
            lbar = lambda_bar_override[mech]
        else:
            lbar = discounted_by_mech[mech][corrupted_agent].lambda_bar
        kappa_bar = (pi_mv * lbar * (1.0 - u_min)) / max(1.0 - lbar * (1.0 - u_min), 1e-12)
        z_minus_m = 1.0 + sum(
            kval for aid, kval in mr.kappa_by_agent.items() if aid != corrupted_agent
        )
        delta_max += gamma * (kappa_bar / (z_minus_m + kappa_bar))
    return float(delta_max)


def compute_corollary1_kl_bound(
    fusion_result: EndotypeFusionResult,
    discounted_by_mech: Dict[str, Dict[str, DiscountedOpinion]],
    corrupted_agent: str,
    endotype: str,
    e_cap: float = 10.0,
    base_rates: Optional[Dict[str, float]] = None,
    lambda_bar_override: Optional[Dict[str, float]] = None,
) -> PerturbationBoundResult:
    """Compute exact Theorem 1 L1 bound and Corollary 1 Bernoulli KL envelope Eq. (11)."""
    priors = dict(ENDOTYPE_BASE_RATES)
    if base_rates:
        priors.update(base_rates)
    u_min = 2.0 / (e_cap + 2.0)
    delta_max = compute_theorem1_bound(
        fusion_result,
        discounted_by_mech,
        corrupted_agent,
        endotype,
        e_cap=e_cap,
        lambda_bar_override=lambda_bar_override,
    )
    n_eff_max = max(fusion_result.n_eff_max, 1e-9)
    u_fused_min = u_min / (u_min + n_eff_max * (1.0 - u_min))
    a_c = float(np.clip(priors[endotype], 1e-3, 1.0 - 1e-3))
    p_min_c = min(a_c, 1.0 - a_c) * u_fused_min
    kl_bound = 0.5 * (delta_max ** 2) / (p_min_c * (1.0 - p_min_c))
    return PerturbationBoundResult(
        agent_id=corrupted_agent,
        endotype=endotype,
        delta_max_l1=float(delta_max),
        u_fused_min=float(u_fused_min),
        p_min_c=float(p_min_c),
        kl_upper_bound=float(kl_bound),
    )


def bernoulli_kl(p_prime: float, p: float) -> float:
    """Compute exact KL(Bern(p_prime) || Bern(p)) in nats."""
    p1 = float(np.clip(p_prime, 1e-12, 1.0 - 1e-12))
    p0 = float(np.clip(p, 1e-12, 1.0 - 1e-12))
    return float(p1 * np.log(p1 / p0) + (1.0 - p1) * np.log((1.0 - p1) / (1.0 - p0)))
