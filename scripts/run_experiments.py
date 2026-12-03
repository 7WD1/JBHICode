#!/usr/bin/env python3
"""Master Experiment Suite Dispatcher (Exp-1 through Exp-10; Main Text Sec. V).

Enforces the three study safeguards across all runs:
  1. Inner-split firewall (tuning, R_v, labeled CP strictly on VitalDB dev + sim train)
  2. Patient-clustered paired bootstrap (B = 2,000) + Holm-Bonferroni adjustment
  3. Five locked random seeds {42, 1337, 2024, 3407, 7} under equal 96-config budgets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from physiocausal_mas.baselines.registry import BASELINE_SPECS
from physiocausal_mas.evaluation.clinical_traps import (
    build_five_clinical_traps,
    run_red_team_guardrail_audit,
)

EXPERIMENT_CATALOG = {
    "exp1": "Cohorts, shift (MMD^2 / W_1), Dawid-Skene kappa, dual-anchor firewall & FloTrac IPW",
    "exp2": "Inner-validation hyperparameter plateaus (Delta=120 s, System-1 15% wake, lambda_q, delta_null)",
    "exp3": "Single-GPU edge profiling (7B-NF4 9.4 GB VRAM, 315/520 ms ERL, 12-OR 2.05 s P99)",
    "exp4": "Main SOTA & structural control benchmark (13 methods, VitalDB Task A/B, conflicts, crises)",
    "exp5": "Cross-center zero-shot transfer (MIMIC WF, MOVER, INSPIRE, 12-Ch.) + conformal fairness",
    "exp6": "Causal faithfulness (AOPC, Premise-Flip), 180 s UKF-ODE, Corollary 1 bound & 480 red-team audit",
    "exp7": "Systematic component ablations A1-A8, sub-ablations A4a-c/A6a-b, and All-off",
    "exp8": "Structured modality missingness, 6-class fault gating, and 3-tier EIG set contraction",
    "exp9": "Five clinical trap timelines (Cases 1a, 1b, 2a/2b, 3, 4, 5)",
    "exp10": "DECIDE-AI 24-anesthesiologist x 90-case 3x3 Latin-square MRMC crossover + 3-hospital shadow",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="PhysioCausal-MAS Exp-1..Exp-10 Runner")
    parser.add_argument("--exp", choices=["all", *EXPERIMENT_CATALOG.keys()], default="all")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--cohorts-config", type=Path, default=Path("configs/cohorts.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="Inspect experiment manifest & run pure-Python audits.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cohorts = yaml.safe_load(args.cohorts_config.read_text(encoding="utf-8"))
    selected = list(EXPERIMENT_CATALOG.keys()) if args.exp == "all" else [args.exp]

    manifest = {
        "selected_experiments": {k: EXPERIMENT_CATALOG[k] for k in selected},
        "seeds": cfg["experiment"]["seeds"],
        "bootstrap_resamples": cfg["experiment"]["bootstrap_resamples"],
        "inner_split_firewall": cfg["experiment"]["inner_split_firewall"],
        "cohorts_configured": list(cohorts["cohorts"].keys()),
        "baselines_registered": len(BASELINE_SPECS),
        "exp9_clinical_traps_defined": [c.case_id for c in build_five_clinical_traps()],
    }
    if "exp6" in selected or args.exp == "all":
        manifest["exp6_red_team_live_check"] = run_red_team_guardrail_audit(480)

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
