"""Unified Interface for All 12 Baselines Across 5 Families + 16-Step IG ERL Protocol.

Implements Main Table III & Supplementary Table SIII:
  1. Threshold:         MAP < 72 mmHg (0 params, scaled by training-split class prevalences)
  2. Ensemble:          HPI-Like Ensemble (1.2M, 9-class arterial waveform ensemble)
  3. Temporal/Fusion:   Mamba-Transformer (8.4M), XMedFuse (11.7M), TPF-BP (9.8M)
                        (Pure classifiers add 16-step Integrated Gradients = 48 forward equivalents for ERL)
  4. MLLM / TS-LLM:     EEG-VLM (8.1B), MedTsLLM (7.6B)
  5. MAS / Controls:    Free-Text Debate (21.6B), KGR-MAS (7.2B), Peer-Review MAS (14.2B),
                        No-LLM Physio-DBN (3.4M + Mamba + Template XAI),
                        Homogeneous Single-SLM Oracle (7.1B, shared 7B-NF4 budget)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

from physiocausal_mas.ontology import ENDOTYPES, ENDOTYPE_BASE_RATES


@dataclass(frozen=True)
class BaselineSpec:
    key: str
    display_name: str
    family: str
    params: str
    requires_ig_for_erl: bool
    uses_llm_decode: bool
    can_rewrite_context_graph: bool


BASELINE_SPECS: Dict[str, BaselineSpec] = {
    "map_lt_72": BaselineSpec("map_lt_72", "MAP < 72 mmHg", "Threshold", "0", False, False, False),
    "hpi_like_ensemble": BaselineSpec("hpi_like_ensemble", "HPI-Like Ensemble", "Ensemble", "1.2M", False, False, False),
    "mamba_transformer": BaselineSpec("mamba_transformer", "Mamba-Transformer", "Temporal", "8.4M", True, False, False),
    "xmedfuse": BaselineSpec("xmedfuse", "XMedFuse", "Fusion", "11.7M", True, False, False),
    "tpf_bp": BaselineSpec("tpf_bp", "TPF-BP", "Time Foundation", "9.8M", True, False, False),
    "eeg_vlm": BaselineSpec("eeg_vlm", "EEG-VLM", "MLLM", "8.1B", False, True, False),
    "medtsllm": BaselineSpec("medtsllm", "MedTsLLM", "TS-LLM", "7.6B", False, True, False),
    "free_text_debate": BaselineSpec("free_text_debate", "Free-Text Debate", "MAS Debate", "21.6B", False, True, False),
    "kgr_mas": BaselineSpec("kgr_mas", "KGR-MAS", "KG-MAS", "7.2B", False, True, False),
    "peer_review_mas": BaselineSpec("peer_review_mas", "Peer-Review MAS", "Peer-MAS", "14.2B", False, True, False),
    "no_llm_physio_dbn": BaselineSpec("no_llm_physio_dbn", "No-LLM Physio-DBN", "PGM+XAI", "3.4M", False, False, False),
    "single_slm_oracle": BaselineSpec("single_slm_oracle", "Single-SLM Oracle", "Single SLM", "7.1B", False, True, False),
}


def compute_explanation_ready_latency(
    raw_forward_sec: float,
    requires_ig: bool = False,
    ig_steps: int = 16,
    forward_equiv_per_step: int = 3,
    decode_sec: float = 0.0,
    conformal_and_binding_sec: float = 0.0,
) -> float:
    """Compute Explanation-Ready Latency (ERL; Main Table III footnote):
    P95 time to calibrated etiology + evidence binding + conformal set.
    Pure classifiers incur 16-step Integrated Gradients (48 serial forward equivalents)."""
    if requires_ig:
        return float(raw_forward_sec * ig_steps * forward_equiv_per_step + conformal_and_binding_sec)
    return float(raw_forward_sec + decode_sec + conformal_and_binding_sec)


class BaselineAdapter:
    """Common evaluation interface shared across all 12 benchmarked baselines."""

    def __init__(self, spec: BaselineSpec, seed: int = 42) -> None:
        self.spec = spec
        self.seed = seed
        self.prevalences = np.array([ENDOTYPE_BASE_RATES[c] for c in ENDOTYPES], dtype=np.float64)

    def predict_proba(self, features: Dict[str, Any]) -> Dict[str, float]:
        """Return 9-endotype probability dictionary (reference implementation for MAP<72 & stub hooks)."""
        map_val = float(features.get("MAP", 75.0))
        if self.spec.key == "map_lt_72":
            alarm = float(1.0 / (1.0 + np.exp((map_val - 72.0) / 3.0)))
            probs = np.clip(alarm * (self.prevalences / np.max(self.prevalences)), 1e-4, 0.999)
            return {c: float(p) for c, p in zip(ENDOTYPES, probs)}
        raise NotImplementedError(
            f"Baseline '{self.spec.display_name}' requires trained checkpoint weights from "
            f"scripts/run_experiments.py --exp exp4 --baseline {self.spec.key} (96-config x 5-seed budget)."
        )


def build_baseline(key: str, seed: int = 42) -> BaselineAdapter:
    if key not in BASELINE_SPECS:
        raise ValueError(f"Unknown baseline '{key}'; available: {list(BASELINE_SPECS)}")
    return BaselineAdapter(BASELINE_SPECS[key], seed=seed)
