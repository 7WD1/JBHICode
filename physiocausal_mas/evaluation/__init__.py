"""Statistical metrics, shift/fairness audits, Exp-9 clinical trap replay, and Exp-10 MRMC ANOVA/GLMM."""

from physiocausal_mas.evaluation.clinical_traps import (
    ClinicalTrapSpec,
    build_five_clinical_traps,
    run_red_team_guardrail_audit,
)
from physiocausal_mas.evaluation.metrics import (
    BootstrapResult,
    compute_aopc_faithfulness,
    compute_ece,
    compute_fairness_gaps,
    compute_macro_auprc,
    compute_mmd2_rbf,
    holm_bonferroni_adjust,
    patient_clustered_paired_bootstrap,
)
from physiocausal_mas.evaluation.mrmc_analysis import (
    MRMCTrialReport,
    RelianceBreakdown,
    analyze_mrmc_crossover,
    compute_three_dim_reliance,
)

__all__ = [
    "ClinicalTrapSpec",
    "build_five_clinical_traps",
    "run_red_team_guardrail_audit",
    "BootstrapResult",
    "compute_aopc_faithfulness",
    "compute_ece",
    "compute_fairness_gaps",
    "compute_macro_auprc",
    "compute_mmd2_rbf",
    "holm_bonferroni_adjust",
    "patient_clustered_paired_bootstrap",
    "MRMCTrialReport",
    "RelianceBreakdown",
    "analyze_mrmc_crossover",
    "compute_three_dim_reliance",
]
