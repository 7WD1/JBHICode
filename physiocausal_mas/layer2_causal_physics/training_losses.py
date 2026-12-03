"""Offline Stage-1 Soft-Label Evidential Loss (Eqs. 13-14) and Stage-2 GRPO Reward for Agent A4.

Implements Sec. IV-C3:
- Stage-1 Evidential Deep Learning loss over Dawid-Skene soft labels y_c in [0, 1]:
      alpha^end_c = 2 * b^end_c / u^end_c + 2 * a_c
      beta^end_c  = 2 * d^end_c / u^end_c + 2 * (1 - a_c)
      S^end_c     = alpha^end_c + beta^end_c
      L_EDL,c     = y_c * [Psi(S^end_c) - Psi(alpha^end_c)]
                    + (1 - y_c) * [Psi(S^end_c) - Psi(beta^end_c)]
      L_stage1    = sum_c w^imb_c * L_EDL,c
                    + beta_cons * eps_res(t)^2
                    + beta_cal  * L_Brier
                    + beta_KL   * sum_c (1 - H_2(y_c)) * KL(Beta(alpha_tilde_c, beta_tilde_c) || Beta_0)
  with locked weights (beta_KL, beta_cons, beta_cal) = (0.5, 0.3, 0.2),
  focal imbalance weighting w^imb_c = (y_c w^+_c + (1 - y_c)) * |y_c - p_c|^{gamma_foc}
  (gamma_foc = 2.0, w^+_c <= 20), and base-2 entropy H_2(y_c).
- Stage-2 GRPO composite alignment reward for Agent A4 compile-time rewriter:
      verifier V=1 + DAG/negation scope + premise-flip faithfulness + token-budget compliance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np

try:
    from scipy.special import betaln, digamma
except ImportError:
    def _digamma_scalar(x: float) -> float:
        # Exact recurrence + asymptotic Bernoulli expansion (error < 1e-12 for x > 0)
        res = 0.0
        while x < 8.0:
            res -= 1.0 / x
            x += 1.0
        inv = 1.0 / x
        inv2 = inv * inv
        return res + math.log(x) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))

    def digamma(arr: np.ndarray) -> np.ndarray:
        v = np.asarray(arr, dtype=np.float64)
        return np.vectorize(_digamma_scalar, otypes=[np.float64])(v)

    def betaln(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        va = np.asarray(a, dtype=np.float64)
        vb = np.asarray(b, dtype=np.float64)
        return np.vectorize(lambda x, y: math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y), otypes=[np.float64])(va, vb)

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


def beta_kl_numpy(alpha1: np.ndarray, beta1: np.ndarray, alpha0: np.ndarray, beta0: np.ndarray) -> np.ndarray:
    """Exact KL(Beta(alpha1, beta1) || Beta(alpha0, beta0)) in nats."""
    term1 = betaln(alpha0, beta0) - betaln(alpha1, beta1)
    term2 = (alpha1 - alpha0) * digamma(alpha1) + (beta1 - beta0) * digamma(beta1)
    term3 = (alpha0 - alpha1 + beta0 - beta1) * digamma(alpha1 + beta1)
    return np.maximum(0.0, term1 + term2 + term3)


def binary_entropy_base2(y: np.ndarray) -> np.ndarray:
    yc = np.clip(y, 1e-7, 1.0 - 1e-7)
    return -(yc * np.log2(yc) + (1.0 - yc) * np.log2(1.0 - yc))


def stage1_evidential_loss_numpy(
    b_end: np.ndarray,
    d_end: np.ndarray,
    u_end: np.ndarray,
    y_soft: np.ndarray,
    base_rates: np.ndarray,
    eps_res: np.ndarray,
    pos_weights: np.ndarray,
    beta_kl: float = 0.5,
    beta_cons: float = 0.3,
    beta_cal: float = 0.2,
    gamma_foc: float = 2.0,
) -> Dict[str, float]:
    """Exact NumPy evaluation of Stage-1 evidential loss Eqs. (13)-(14)."""
    u_safe = np.clip(u_end, 1e-6, 1.0)
    a_c = np.clip(base_rates, 1e-3, 1.0 - 1e-3)
    p_c = b_end + a_c * u_safe

    alpha_end = 2.0 * b_end / u_safe + 2.0 * a_c
    beta_end = 2.0 * d_end / u_safe + 2.0 * (1.0 - a_c)
    s_end = alpha_end + beta_end

    # Eq. (13): soft-label evidential digamma risk
    l_edl = y_soft * (digamma(s_end) - digamma(alpha_end)) + (1.0 - y_soft) * (
        digamma(s_end) - digamma(beta_end)
    )

    w_pos = np.clip(pos_weights, 1.0, 20.0)
    w_imb = (y_soft * w_pos + (1.0 - y_soft)) * (np.abs(y_soft - p_c) ** gamma_foc)
    loss_edl = float(np.mean(np.sum(w_imb * l_edl, axis=-1)))

    # Conservation penalty and Brier calibration
    loss_cons = float(np.mean(eps_res ** 2))
    loss_brier = float(np.mean((p_c - y_soft) ** 2))

    # Entropy-gated KL regularization toward prior Beta_0 = Beta(2 a_c, 2(1 - a_c))
    alpha0 = 2.0 * a_c
    beta0 = 2.0 * (1.0 - a_c)
    alpha_tilde = (1.0 - y_soft) * alpha_end + alpha0 * y_soft
    beta_tilde = y_soft * beta_end + beta0 * (1.0 - y_soft)
    h2 = binary_entropy_base2(y_soft)
    kl_vals = beta_kl_numpy(alpha_tilde, beta_tilde, alpha0, beta0)
    loss_kl = float(np.mean(np.sum((1.0 - h2) * kl_vals, axis=-1)))

    total = loss_edl + beta_cons * loss_cons + beta_cal * loss_brier + beta_kl * loss_kl
    return {
        "total": float(total),
        "l_edl": loss_edl,
        "l_cons": loss_cons,
        "l_brier": loss_brier,
        "l_kl": loss_kl,
    }


@dataclass(frozen=True)
class GRPORewardBreakdown:
    verifier_v1: float
    dag_and_scope: float
    premise_flip: float
    token_budget: float
    total_reward: float


def compute_stage2_grpo_reward(
    verifier_passed: bool,
    dag_acyclic_and_scope_clean: bool,
    premise_flip_consistent: bool,
    token_count: int,
    max_tokens: int = 64,
    w_ver: float = 1.0,
    w_dag: float = 1.0,
    w_flip: float = 0.75,
    w_tok: float = 0.25,
) -> GRPORewardBreakdown:
    """Stage-2 GRPO reward aligning Agent A4 context compiler (Sec. IV-C3)."""
    r_ver = 1.0 if verifier_passed else -1.0
    r_dag = 1.0 if dag_acyclic_and_scope_clean else -1.0
    r_flip = 1.0 if premise_flip_consistent else 0.0
    r_tok = 1.0 if token_count <= max_tokens else max(-1.0, 1.0 - (token_count - max_tokens) / max_tokens)
    total = w_ver * r_ver + w_dag * r_dag + w_flip * r_flip + w_tok * r_tok
    return GRPORewardBreakdown(r_ver, r_dag, r_flip, r_tok, float(total))


if _HAS_TORCH:

    class Stage1EvidentialLossTorch(nn.Module):
        """Differentiable PyTorch implementation of Eqs. (13)-(14) for Stage-1 Multi-LoRA training."""

        def __init__(
            self,
            base_rates: torch.Tensor,
            pos_weights: torch.Tensor,
            beta_kl: float = 0.5,
            beta_cons: float = 0.3,
            beta_cal: float = 0.2,
            gamma_foc: float = 2.0,
        ) -> None:
            super().__init__()
            self.register_buffer("base_rates", torch.clamp(base_rates.float(), 1e-3, 1.0 - 1e-3))
            self.register_buffer("pos_weights", torch.clamp(pos_weights.float(), 1.0, 20.0))
            self.beta_kl = beta_kl
            self.beta_cons = beta_cons
            self.beta_cal = beta_cal
            self.gamma_foc = gamma_foc

        def forward(
            self,
            b_end: torch.Tensor,
            d_end: torch.Tensor,
            u_end: torch.Tensor,
            y_soft: torch.Tensor,
            eps_res: torch.Tensor,
        ) -> Dict[str, torch.Tensor]:
            u_safe = torch.clamp(u_end, min=1e-6, max=1.0)
            a_c = self.base_rates.unsqueeze(0)
            p_c = b_end + a_c * u_safe

            alpha_end = 2.0 * b_end / u_safe + 2.0 * a_c
            beta_end = 2.0 * d_end / u_safe + 2.0 * (1.0 - a_c)
            s_end = alpha_end + beta_end

            l_edl = y_soft * (torch.digamma(s_end) - torch.digamma(alpha_end)) + (
                1.0 - y_soft
            ) * (torch.digamma(s_end) - torch.digamma(beta_end))

            w_imb = (y_soft * self.pos_weights.unsqueeze(0) + (1.0 - y_soft)) * (
                torch.abs(y_soft - p_c).detach() ** self.gamma_foc
            )
            loss_edl = (w_imb * l_edl).sum(dim=-1).mean()
            loss_cons = (eps_res ** 2).mean()
            loss_brier = ((p_c - y_soft) ** 2).mean()

            alpha0 = 2.0 * a_c
            beta0 = 2.0 * (1.0 - a_c)
            alpha_tilde = (1.0 - y_soft) * alpha_end + alpha0 * y_soft
            beta_tilde = y_soft * beta_end + beta0 * (1.0 - y_soft)

            lgamma_kl = (
                torch.lgamma(alpha_tilde + beta_tilde)
                - torch.lgamma(alpha_tilde)
                - torch.lgamma(beta_tilde)
                - torch.lgamma(alpha0 + beta0)
                + torch.lgamma(alpha0)
                + torch.lgamma(beta0)
                + (alpha_tilde - alpha0) * (torch.digamma(alpha_tilde) - torch.digamma(alpha_tilde + beta_tilde))
                + (beta_tilde - beta0) * (torch.digamma(beta_tilde) - torch.digamma(alpha_tilde + beta_tilde))
            )
            yc = torch.clamp(y_soft, 1e-7, 1.0 - 1e-7)
            h2 = -(yc * torch.log2(yc) + (1.0 - yc) * torch.log2(1.0 - yc))
            loss_kl = ((1.0 - h2) * torch.clamp(lgamma_kl, min=0.0)).sum(dim=-1).mean()

            total = (
                loss_edl
                + self.beta_cons * loss_cons
                + self.beta_cal * loss_brier
                + self.beta_kl * loss_kl
            )
            return {
                "total": total,
                "l_edl": loss_edl,
                "l_cons": loss_cons,
                "l_brier": loss_brier,
                "l_kl": loss_kl,
            }
