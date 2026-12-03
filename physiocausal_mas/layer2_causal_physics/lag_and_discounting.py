"""Layer 2: Dual-Branch Lag Gate (phi_lag), Soft PPV Gate (psi_PPV), and Smooth Asymmetric Discounting.

Implements Sec. IV-C1 Eqs. (3)-(7):
- Dual-branch lag gate phi_lag resolving two intraoperative temporal traps:
    * Branch (i) — Hypoperfusion low-BIS inversion (Case 1a):
      When MAP < 55 mmHg (or >25% drop) or EtCO2 falls >10 s before BIS drops / BSR rises
      under non-increasing logged anesthesia (Delta c_e <= 0 and Delta EtAA <= 0, disabled
      when drug feeds are [MODALITY_ABSENT]),
          phi_hypoperf_BIS = sigma((tau_onset(BIS_down) - tau_onset(MAP_down or EtCO2_down) - 10) / tau_0)
      with tau_0 = 5 s sets phi_lag(AnesDepth_up) = 1 - phi_hypoperf_BIS -> 0, blocking false C1a.
    * Branch (ii) — Sustained deep anesthesia preservation (Case 1b):
      Sustained MAC > 1.1 or BIS < 40 for >= 3 min without lead-lag inversion or hemorrhagic
      residual retains phi_lag = 1. Ketamine, N2O, or EMG > 45 dB masks BIS evidence.
- Soft PPV validity gate psi_PPV(t) (Eq. 3):
      psi_PPV(t) = I_sinus * I_MV * sigma((V_T - 6.5)/0.5) * sigma((C_dyn - 30)/5)
                   * sigma((HR/RR - 3.6)/0.4) * (1 - 0.6 I_pneumo) * (1 - 0.8 I_RV) * (1 - I_open_chest)
- Decoupled symmetric validity & smooth asymmetric polarity discounting (Eqs. 4-7):
      lambda^valid_{k,v} = max(lambda_min, (sum psi(rho) / (|Pi_{k,v}| + eps_0)) * g(q_t, k))
      g(q_t, k)          = exp(-lambda_q * sum_{m in M_k} nu_{k,m} * (1 - q^(m)_t)_+^2) * (1 - G_art(t))
      lambda^+_{k,v}     = sum psi(rho) phi_lag(rho) sigma(z_rho) / (sum psi(rho) + eps_0)
      lambda^-_{k,v}     = sum psi(rho) [1 - phi_lag(rho) sigma(z_rho - delta_null)] / (sum psi(rho) + eps_0)
  with lambda_min = 0.05, lambda_q = 2.0, delta_null = 2.0, eps_0 = 1e-6, preserving negative-exclusion
  disbelief d_{k,v} and guaranteeing u_tilde_{k,v} >= 1 - lambda_bar_{k,v} (1 - u_min) >= u_min.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from physiocausal_mas.layer1_context_agents.multi_lora_heads import OpinionTuple
from physiocausal_mas.ontology import AGENT_CHANNEL_WEIGHTS


def sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0))))


@dataclass(frozen=True)
class PathEvidence:
    """One active observation-to-mechanism causal path rho in Pi(k -> v)."""

    path_id: str
    signed_z: float             # z_rho = s_{i,t}(rho) * Delta obs_rho / sigma_rho
    psi: float = 1.0            # psi(rho): psi_PPV on PPV paths, else 1.0
    phi_lag: float = 1.0        # phi_lag(rho): lag gate on BIS->AnesDepth paths, else 1.0


@dataclass(frozen=True)
class DiscountedOpinion:
    b_tilde: float
    d_tilde: float
    u_tilde: float
    lambda_valid: float
    lambda_pos: float
    lambda_neg: float
    lambda_bar: float


def compute_dual_branch_lag_gate(
    map_mmhg: float,
    map_rel_drop: float,
    t_onset_perf_drop_sec: Optional[float],
    t_onset_bis_drop_sec: Optional[float],
    delta_ce_anes: Optional[float],
    delta_etaa: Optional[float],
    sustained_deep_sec: float = 0.0,
    mac: float = 0.8,
    bis: float = 48.0,
    hemorrhagic_residual: bool = False,
    ketamine_or_n2o_active: bool = False,
    emg_db: float = 30.0,
    tau_0_sec: float = 5.0,
    mode: str = "dual_branch",
) -> float:
    """Compute phi_lag(AnesDepth_up) in [0, 1] supporting full and ablation modes (A6/A6a/A6b)."""
    if mode == "unprotected":
        return 1.0
    if mode == "static_dag":
        return 0.5

    # BIS confounders: ketamine, N2O, or EMG > 45 dB mask BIS->AnesDepth evidence
    if ketamine_or_n2o_active or emg_db > 45.0:
        return 0.0

    # Branch (ii): sustained deep anesthesia (MAC > 1.1 or BIS < 40 for >= 3 min)
    has_lead_lag_inversion = (
        t_onset_perf_drop_sec is not None
        and t_onset_bis_drop_sec is not None
        and (t_onset_bis_drop_sec - t_onset_perf_drop_sec) > 10.0
    )
    if (
        mode == "dual_branch"
        and (mac > 1.1 or bis < 40.0)
        and sustained_deep_sec >= 180.0
        and not has_lead_lag_inversion
        and not hemorrhagic_residual
    ):
        return 1.0

    # Branch (i): hypoperfusion-induced low-BIS inversion
    drug_feeds_present = (delta_ce_anes is not None) and (delta_etaa is not None)
    non_increasing_anes = drug_feeds_present and (delta_ce_anes <= 0.0) and (delta_etaa <= 0.0)
    hypoperf_trigger = (map_mmhg < 55.0) or (map_rel_drop <= -0.25) or (t_onset_perf_drop_sec is not None)

    if (
        hypoperf_trigger
        and non_increasing_anes
        and t_onset_perf_drop_sec is not None
        and t_onset_bis_drop_sec is not None
    ):
        lag_sec = t_onset_bis_drop_sec - t_onset_perf_drop_sec
        phi_hypoperf_bis = sigmoid((lag_sec - 10.0) / tau_0_sec)
        return float(1.0 - phi_hypoperf_bis)

    return 1.0


def compute_soft_ppv_gate(
    is_sinus_rhythm: bool,
    is_mechanical_vent: bool,
    vt_ml_per_kg_pbw: float,
    c_dyn: float,
    hr_rr_ratio: float,
    is_pneumoperitoneum: bool = False,
    is_chronic_rv_dysfunction: bool = False,
    is_open_chest: bool = False,
    eta_pneumo: float = 0.6,
    eta_rv: float = 0.8,
) -> float:
    """Exact implementation of Soft PPV Gate psi_PPV(t) in Eq. (3)."""
    if (not is_sinus_rhythm) or (not is_mechanical_vent) or is_open_chest:
        return 0.0
    val = (
        sigmoid((vt_ml_per_kg_pbw - 6.5) / 0.5)
        * sigmoid((c_dyn - 30.0) / 5.0)
        * sigmoid((hr_rr_ratio - 3.6) / 0.4)
        * (1.0 - (eta_pneumo if is_pneumoperitoneum else 0.0))
        * (1.0 - (eta_rv if is_chronic_rv_dysfunction else 0.0))
    )
    return float(np.clip(val, 0.0, 1.0))


def compute_channel_quality_factor(
    sqi_dict: Dict[str, float],
    agent_id: str,
    g_art: float,
    lambda_q: float = 2.0,
) -> float:
    """Exact implementation of g(q_t, k) in Eq. (5)."""
    weights = AGENT_CHANNEL_WEIGHTS[agent_id]
    penalty = 0.0
    for mod, nu_km in weights.items():
        q_m = float(np.clip(sqi_dict.get(mod, 1.0), 0.0, 1.0))
        penalty += nu_km * (max(0.0, 1.0 - q_m) ** 2)
    return float(np.exp(-lambda_q * penalty) * max(0.0, 1.0 - float(np.clip(g_art, 0.0, 1.0))))


def asymmetric_discount_opinion(
    opinion: OpinionTuple,
    paths: List[PathEvidence],
    sqi_dict: Dict[str, float],
    agent_id: str,
    g_art: float = 0.0,
    lambda_min: float = 0.05,
    lambda_q: float = 2.0,
    delta_null: float = 2.0,
    epsilon_0: float = 1e-6,
    asymmetric_enabled: bool = True,
) -> DiscountedOpinion:
    """Exact implementation of Eqs. (4)-(7) with guaranteed u_tilde >= u_min."""
    g_val = compute_channel_quality_factor(sqi_dict, agent_id, g_art, lambda_q=lambda_q)
    if not paths:
        lambda_valid = max(lambda_min, g_val)
        lambda_pos = 1.0
        lambda_neg = 1.0
    else:
        sum_psi = sum(p.psi for p in paths)
        lambda_valid = max(lambda_min, (sum_psi / (len(paths) + epsilon_0)) * g_val)
        lambda_pos = sum(p.psi * p.phi_lag * sigmoid(p.signed_z) for p in paths) / (sum_psi + epsilon_0)
        if asymmetric_enabled:
            lambda_neg = sum(
                p.psi * (1.0 - p.phi_lag * sigmoid(p.signed_z - delta_null))
                for p in paths
            ) / (sum_psi + epsilon_0)
        else:
            # Ablation A4 / A4a: symmetric discounting loses negative-exclusion preservation
            lambda_neg = lambda_pos

    lambda_valid = float(np.clip(lambda_valid, lambda_min, 1.0))
    lambda_pos = float(np.clip(lambda_pos, 0.0, 1.0))
    lambda_neg = float(np.clip(lambda_neg, 0.0, 1.0))
    lambda_bar = lambda_valid * max(lambda_pos, lambda_neg)

    b_tilde = lambda_valid * lambda_pos * opinion.b
    d_tilde = lambda_valid * lambda_neg * opinion.d
    u_tilde = float(1.0 - b_tilde - d_tilde)

    return DiscountedOpinion(
        b_tilde=float(b_tilde),
        d_tilde=float(d_tilde),
        u_tilde=u_tilde,
        lambda_valid=lambda_valid,
        lambda_pos=lambda_pos,
        lambda_neg=lambda_neg,
        lambda_bar=float(lambda_bar),
    )
