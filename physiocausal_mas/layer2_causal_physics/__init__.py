"""Layer 2: Dual-branch lag gating, asymmetric discounting, Adaptive-N_eff fusion, UKF-ODE & EDL losses."""

from physiocausal_mas.layer2_causal_physics.lag_and_discounting import (
    DiscountedOpinion,
    asymmetric_discount_opinion,
    compute_dual_branch_lag_gate,
    compute_soft_ppv_gate,
)
from physiocausal_mas.layer2_causal_physics.neff_fusion_and_bounds import (
    EndotypeFusionResult,
    MechanismFusionResult,
    PerturbationBoundResult,
    compute_adaptive_neff_weights,
    compute_corollary1_kl_bound,
    compute_theorem1_bound,
    fuse_mechanisms_and_propagate,
)
from physiocausal_mas.layer2_causal_physics.ukf_ode import (
    CounterfactualRollout,
    FourStateUKFODE,
    UKFState,
)

__all__ = [
    "DiscountedOpinion",
    "asymmetric_discount_opinion",
    "compute_dual_branch_lag_gate",
    "compute_soft_ppv_gate",
    "EndotypeFusionResult",
    "MechanismFusionResult",
    "PerturbationBoundResult",
    "compute_adaptive_neff_weights",
    "compute_corollary1_kl_bound",
    "compute_theorem1_bound",
    "fuse_mechanisms_and_propagate",
    "CounterfactualRollout",
    "FourStateUKFODE",
    "UKFState",
]
