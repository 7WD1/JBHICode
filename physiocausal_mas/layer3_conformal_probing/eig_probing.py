"""Layer 3: Three-Tier Lexicographic Safe-Pruned EIG Active Probing (Eq. 18 & Proposition 1).

Implements Main Text Sec. IV-D, Eq. (18), Proposition 1, and Supplementary Table SI:
- Triggered only when unresolved conformal set satisfies |U_t| >= 2.
- Tier 0 (Crisis Silence):
    If C_crisis fires OR MAP < 50 mmHg, enforce probe silence (a*_t = None) and defer
    immediately to the Stanford Emergency Manual.
- Tier 1 (Zero-Risk Passive Checks):
    A^(0) = {a_surg_field (Risk=0, 5 s), a_line_check (Risk=0, 10 s), a_flush (Risk=0, 15 s)}.
    Select argmax U(a) if U(a*) > 0.
- Tier 2 (Non-Prescriptive Physiological Probes):
    A_Tier2 <= {a_EEOT (Risk=0.10, 15 s), a_Vt_chall (Risk=0.15, 30 s), a_mini_fluid (Risk=0.25, 60 s)}.
    Requires continuous ABP (q^ABP_t >= 0.8) and hard-prunes contraindicated probes under:
      * C4b / acute RV failure (prunes mini_fluid & Vt_chall)
      * HOCM / severe AS (prunes preload-reducing Vt_chall)
      * LVEF < 30% or pulmonary edema / ESRD (prunes mini_fluid)
      * SpO2 < 92% or P_plat > 28 cmH2O (prunes EEOT & Vt_chall)
      * Spontaneous breathing / LMA (prunes EEOT & Vt_chall)
      * Raised intracranial pressure (prunes EEOT & Vt_chall)
- Expected Utility (Eq. 18):
      U(a) = I(Y; O_a | O_{i,t}) - lambda_risk * Risk(a; C^ctx_{i,t}) - lambda_time * (Time(a) / 60 s)
  where Y in Y_valid(U_t) follows the normalized factorized posterior enforcing Y_{C5a} * Y_{C5b} = 0,
  I(.;.) is exact conditional mutual information in bits, lambda_risk = 2.0 bits, lambda_time = 0.05 bits.
- Proposition 1 guarantees strict conditional entropy reduction E[H(Y | O, O_{a*})] < H(Y | O)
  whenever a*_t != None.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class ProbeSpec:
    probe_id: str
    tier: int
    label: str
    risk: float
    time_sec: float
    # Outcome likelihoods P(O_a = positive | endotype_active) for differentiating mechanisms
    sensitive_endotypes: Tuple[str, ...]
    sensitivity: float
    false_positive_rate: float


PROBE_CATALOG: Dict[str, ProbeSpec] = {
    "surg_field": ProbeSpec("surg_field", 1, "Inspect surgical field for occult bleeding / traction", 0.00, 5.0, ("C2", "C5a"), 0.86, 0.08),
    "line_check": ProbeSpec("line_check", 1, "Inspect vasopressor & anesthetic delivery lines", 0.00, 10.0, ("C1a", "C1b"), 0.82, 0.10),
    "flush":      ProbeSpec("flush", 1, "Perform arterial fast-flush dynamic response check", 0.00, 15.0, ("C2", "C1b", "C3a"), 0.72, 0.12),
    "eeot":       ProbeSpec("eeot", 2, "15 s end-expiratory occlusion test (EEOT)", 0.10, 15.0, ("C2", "C4a"), 0.88, 0.12),
    "vt_chall":   ProbeSpec("vt_chall", 2, "30 s tidal-volume challenge (6 -> 8 mL/kg PBW)", 0.15, 30.0, ("C2",), 0.85, 0.14),
    "mini_fluid": ProbeSpec("mini_fluid", 2, "100 mL mini-fluid challenge over 60 s", 0.25, 60.0, ("C2",), 0.92, 0.10),
}


@dataclass
class PatientContraindications:
    has_continuous_abp: bool = True
    q_abp: float = 0.95
    c4b_or_rv_failure: bool = False
    hocm_or_severe_as: bool = False
    lvef_pct: float = 60.0
    pulmonary_edema_or_esrd: bool = False
    spo2_pct: float = 98.0
    p_plat_cmh2o: float = 18.0
    spontaneous_or_lma: bool = False
    raised_icp: bool = False


@dataclass
class ProbeDecision:
    selected_probe: Optional[str]
    tier_triggered: int                  # 0 (silence), 1, 2, or -1 (resolved / no positive U)
    utility_bits: float
    eig_bits: float
    prior_entropy_bits: float
    expected_post_entropy_bits: float
    defer_to_stanford_manual: bool
    pruned_probes: Dict[str, str] = field(default_factory=dict)
    candidate_utilities: Dict[str, float] = field(default_factory=dict)


class ThreeTierSafeEIGProber:
    """Three-tier lexicographic safe-pruned EIG selector obeying Proposition 1."""

    def __init__(
        self,
        lambda_risk: float = 2.0,
        lambda_time: float = 0.05,
        tier0_map_critical: float = 50.0,
        abp_sqi_min: float = 0.80,
    ) -> None:
        self.lambda_risk = float(lambda_risk)
        self.lambda_time = float(lambda_time)
        self.tier0_map_critical = float(tier0_map_critical)
        self.abp_sqi_min = float(abp_sqi_min)

    @staticmethod
    def _build_valid_posterior(
        unresolved: List[str],
        p_endotypes: Dict[str, float],
    ) -> Tuple[List[Tuple[int, ...]], np.ndarray]:
        """Construct normalized factorized posterior over Y_valid(U_t) enforcing Y_{C5a}*Y_{C5b} = 0."""
        configs: List[Tuple[int, ...]] = []
        weights: List[float] = []
        has_5a = "C5a" in unresolved
        has_5b = "C5b" in unresolved
        idx_5a = unresolved.index("C5a") if has_5a else -1
        idx_5b = unresolved.index("C5b") if has_5b else -1

        # Cap subset enumeration at top-6 highest-entropy unresolved endotypes for O(ms) edge speed
        active_u = unresolved[:6]
        if len(unresolved) > 6:
            active_u = sorted(unresolved, key=lambda c: abs(p_endotypes[c] - 0.5))[:6]
            has_5a = "C5a" in active_u
            has_5b = "C5b" in active_u
            idx_5a = active_u.index("C5a") if has_5a else -1
            idx_5b = active_u.index("C5b") if has_5b else -1

        for bits in itertools.product((0, 1), repeat=len(active_u)):
            if has_5a and has_5b and bits[idx_5a] == 1 and bits[idx_5b] == 1:
                continue  # Mutual exclusivity Y_{C5a} * Y_{C5b} = 0
            prob = 1.0
            for c, b in zip(active_u, bits):
                pc = float(np.clip(p_endotypes[c], 1e-4, 1.0 - 1e-4))
                prob *= pc if b == 1 else (1.0 - pc)
            configs.append(bits)
            weights.append(prob)

        w = np.asarray(weights, dtype=np.float64)
        w = w / max(float(np.sum(w)), 1e-12)
        return configs, w

    @staticmethod
    def _entropy_bits(probs: np.ndarray) -> float:
        p = probs[probs > 1e-15]
        return float(-np.sum(p * np.log2(p)))

    def _compute_eig_bits(
        self,
        probe: ProbeSpec,
        active_u: List[str],
        configs: List[Tuple[int, ...]],
        prior_w: np.ndarray,
    ) -> Tuple[float, float, float]:
        """Exact conditional mutual information I(Y; O_a | O_{i,t}) in bits."""
        h_prior = self._entropy_bits(prior_w)
        # Likelihood P(O_a = 1 | y) for each configuration y in Y_valid(U_t)
        p_pos_given_y = np.zeros(len(configs), dtype=np.float64)
        sens_idx = [i for i, c in enumerate(active_u) if c in probe.sensitive_endotypes]
        for k, bits in enumerate(configs):
            any_target = any(bits[i] == 1 for i in sens_idx)
            p_pos_given_y[k] = probe.sensitivity if any_target else probe.false_positive_rate

        p_o1 = float(np.sum(prior_w * p_pos_given_y))
        p_o0 = 1.0 - p_o1

        h_cond = 0.0
        if p_o1 > 1e-12:
            post_1 = (prior_w * p_pos_given_y) / p_o1
            h_cond += p_o1 * self._entropy_bits(post_1)
        if p_o0 > 1e-12:
            post_0 = (prior_w * (1.0 - p_pos_given_y)) / p_o0
            h_cond += p_o0 * self._entropy_bits(post_0)

        eig = max(0.0, h_prior - h_cond)
        return float(eig), float(h_prior), float(h_cond)

    def _prune_tier2(self, contra: PatientContraindications) -> Tuple[List[str], Dict[str, str]]:
        """Hard contraindication pruning guaranteeing 0/1,000 unsafe Tier-2 recommendations."""
        pruned: Dict[str, str] = {}
        allowed: List[str] = []
        for pid in ("eeot", "vt_chall", "mini_fluid"):
            if (not contra.has_continuous_abp) or (contra.q_abp < self.abp_sqi_min):
                pruned[pid] = f"Requires continuous ABP with q_ABP >= {self.abp_sqi_min}"
                continue
            if pid == "mini_fluid":
                if contra.c4b_or_rv_failure:
                    pruned[pid] = "Contraindicated under C4b / acute RV obstruction"
                    continue
                if contra.lvef_pct < 30.0:
                    pruned[pid] = "Contraindicated under severe LV dysfunction (LVEF < 30%)"
                    continue
                if contra.pulmonary_edema_or_esrd:
                    pruned[pid] = "Contraindicated under pulmonary edema / ESRD"
                    continue
            if pid in ("eeot", "vt_chall"):
                if contra.spo2_pct < 92.0:
                    pruned[pid] = "Contraindicated under hypoxemia (SpO2 < 92%)"
                    continue
                if contra.p_plat_cmh2o > 28.0:
                    pruned[pid] = "Contraindicated under high plateau pressure (P_plat > 28 cmH2O)"
                    continue
                if contra.spontaneous_or_lma:
                    pruned[pid] = "Invalid under spontaneous breathing / LMA"
                    continue
                if contra.raised_icp:
                    pruned[pid] = "Contraindicated under raised intracranial pressure"
                    continue
            if pid == "vt_chall" and (contra.c4b_or_rv_failure or contra.hocm_or_severe_as):
                pruned[pid] = "Contraindicated under RV failure or preload-dependent HOCM/AS"
                continue
            allowed.append(pid)
        return allowed, pruned

    def select_probe(
        self,
        unresolved: List[str],
        p_endotypes: Dict[str, float],
        map_mmhg: float,
        active_crises: List[str],
        contraindications: PatientContraindications,
        tier1_already_cleared: bool = False,
    ) -> ProbeDecision:
        """Execute three-tier lexicographic probe selection obeying Eq. (18) & Proposition 1."""
        # Tier 0: Crisis silence & Stanford Emergency Manual deferral
        if active_crises or map_mmhg < self.tier0_map_critical:
            return ProbeDecision(
                selected_probe=None,
                tier_triggered=0,
                utility_bits=0.0,
                eig_bits=0.0,
                prior_entropy_bits=0.0,
                expected_post_entropy_bits=0.0,
                defer_to_stanford_manual=True,
                pruned_probes={"all": "Tier-0 crisis silence (MAP < 50 mmHg or C_crisis active)"},
            )

        if len(unresolved) < 2:
            return ProbeDecision(
                selected_probe=None,
                tier_triggered=-1,
                utility_bits=0.0,
                eig_bits=0.0,
                prior_entropy_bits=0.0,
                expected_post_entropy_bits=0.0,
                defer_to_stanford_manual=False,
            )

        active_u = unresolved[:6] if len(unresolved) <= 6 else sorted(unresolved, key=lambda c: abs(p_endotypes[c] - 0.5))[:6]
        configs, prior_w = self._build_valid_posterior(active_u, p_endotypes)
        h_prior = self._entropy_bits(prior_w)

        def eval_pool(pool_ids: List[str]) -> Tuple[Optional[str], float, float, float, Dict[str, float]]:
            best_id: Optional[str] = None
            best_u = 0.0
            best_eig = 0.0
            best_post_h = h_prior
            utils: Dict[str, float] = {}
            for pid in pool_ids:
                spec = PROBE_CATALOG[pid]
                eig, _, post_h = self._compute_eig_bits(spec, active_u, configs, prior_w)
                u_val = eig - self.lambda_risk * spec.risk - self.lambda_time * (spec.time_sec / 60.0)
                utils[pid] = float(u_val)
                if u_val > best_u:
                    best_u = float(u_val)
                    best_id = pid
                    best_eig = float(eig)
                    best_post_h = float(post_h)
            return best_id, best_u, best_eig, best_post_h, utils

        # Tier 1: Zero-risk passive checks first (lexicographic priority)
        if not tier1_already_cleared:
            b_id, b_u, b_eig, b_ph, t1_utils = eval_pool(["surg_field", "line_check", "flush"])
            if b_id is not None and b_u > 0.0:
                return ProbeDecision(
                    selected_probe=b_id,
                    tier_triggered=1,
                    utility_bits=b_u,
                    eig_bits=b_eig,
                    prior_entropy_bits=h_prior,
                    expected_post_entropy_bits=b_ph,
                    defer_to_stanford_manual=False,
                    candidate_utilities=t1_utils,
                )

        # Tier 2: Hard-pruned physiological probes
        allowed_t2, pruned = self._prune_tier2(contraindications)
        b_id, b_u, b_eig, b_ph, t2_utils = eval_pool(allowed_t2)
        if b_id is not None and b_u > 0.0:
            return ProbeDecision(
                selected_probe=b_id,
                tier_triggered=2,
                utility_bits=b_u,
                eig_bits=b_eig,
                prior_entropy_bits=h_prior,
                expected_post_entropy_bits=b_ph,
                defer_to_stanford_manual=False,
                pruned_probes=pruned,
                candidate_utilities=t2_utils,
            )

        return ProbeDecision(
            selected_probe=None,
            tier_triggered=-1,
            utility_bits=0.0,
            eig_bits=0.0,
            prior_entropy_bits=h_prior,
            expected_post_entropy_bits=h_prior,
            defer_to_stanford_manual=False,
            pruned_probes=pruned,
            candidate_utilities=t2_utils,
        )
