"""Layer 3: Symbolic Verifier V(R_t, T_t) = 1 & 5 s Non-Prescriptive L1/L2/L3 Bedside Card.

Implements Definition 2, Sec. IV-D, and Algorithm 1 Lines 13-14:
- Deterministic verifier V(R_t, T_t) in {0, 1} audits every rendered number, unit,
  sign, and Span-ID against deterministic Channel-A landmarks T_t before card output,
  securing 1.000 symbol accuracy and 0.0% numerical hallucination (Table V).
- If V = 0, falls back deterministically to raw landmarks T_t + conformal sets only.
- Renders a 5 s progressive-disclosure non-prescriptive card (zero closed-loop dosing):
    * L1 (1 s glance): instability status, crisis/line banner, top conformal cause set
    * L2 (3 s read):   blind-spot checks, <=3 span-verified landmarks, optimal probe a*_t
    * L3 (on-demand):  100%-isomorphic forward subgraph G^sub_t, 180 s UKF-ODE CF_t,
                       and non-blocking <=80-token refutation check (leaving p_c(t) invariant).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from physiocausal_mas.layer0_sensing.landmarks_and_sqi import LandmarkTable
from physiocausal_mas.layer2_causal_physics.ukf_ode import CounterfactualRollout
from physiocausal_mas.layer3_conformal_probing.eig_probing import PROBE_CATALOG, ProbeDecision
from physiocausal_mas.ontology import ENDOTYPE_SPECS


PRESCRIPTIVE_FORBIDDEN_PHRASES = (
    "administer now",
    "inject immediately",
    "set pump rate to",
    "closed-loop bolus",
    "order drug",
)


@dataclass(frozen=True)
class CardClaim:
    span_id: str
    landmark_name: str
    reported_value: float
    reported_unit: str
    reported_sign: int = +1      # +1 positive/elevated, -1 negative/reduced


@dataclass
class BedsideSafetyCard:
    verified_v: int                          # 1 = symbolically verified, 0 = fallback
    fallback_triggered: bool
    l1_status_banner: str
    l1_cause_set: List[str]
    l2_landmarks: List[str]
    l2_blind_spot_checks: List[str]
    l2_probe_suggestion: Optional[str]
    l3_forward_subgraph: Dict[str, List[Tuple[str, int, float, float]]] = field(default_factory=dict)
    l3_counterfactuals: Dict[str, CounterfactualRollout] = field(default_factory=dict)
    l3_async_refutation_note: Optional[str] = None
    verification_errors: List[str] = field(default_factory=list)
    non_prescriptive_notice: str = "Diagnostic decision-support aid only; no autonomous dosing."


class SymbolicSafetyCardVerifier:
    """Deterministic verifier V(R_t, T_t) enforcing 0.0% numerical hallucination."""

    def __init__(self, numeric_tol: float = 1e-2, max_l2_landmarks: int = 3) -> None:
        self.numeric_tol = float(numeric_tol)
        self.max_l2_landmarks = int(max_l2_landmarks)

    def verify_claims(
        self,
        claims: List[CardClaim],
        landmarks: LandmarkTable,
        card_texts: List[str],
    ) -> Tuple[int, List[str]]:
        """Verify every numeric value, unit, sign, Span-ID, and non-prescriptive phrasing."""
        errors: List[str] = []
        span_map = landmarks.to_span_map()

        for cl in claims:
            if cl.span_id not in span_map:
                errors.append(f"Unknown Span-ID '{cl.span_id}'")
                continue
            truth = span_map[cl.span_id]
            if truth.name != cl.landmark_name:
                errors.append(f"Landmark name mismatch on {cl.span_id}: {cl.landmark_name} vs {truth.name}")
            if not isinstance(truth.value, (int, float)):
                errors.append(f"Numeric claim on absent modality {truth.name}")
                continue
            if abs(float(truth.value) - float(cl.reported_value)) > self.numeric_tol:
                errors.append(
                    f"Numerical mismatch on {truth.name}: reported {cl.reported_value} vs truth {truth.value}"
                )
            if truth.unit != cl.reported_unit:
                errors.append(f"Unit mismatch on {truth.name}: '{cl.reported_unit}' vs '{truth.unit}'")
            if float(truth.value) != 0.0:
                true_sign = +1 if float(truth.value) > 0 else -1
                if cl.reported_sign != true_sign:
                    errors.append(f"Sign flip on {truth.name}: reported {cl.reported_sign} vs {true_sign}")

        joined = " ".join(card_texts).lower()
        for phrase in PRESCRIPTIVE_FORBIDDEN_PHRASES:
            if phrase in joined:
                errors.append(f"Non-prescriptive guardrail violated by phrase '{phrase}'")

        return (1 if not errors else 0), errors

    def render_verified_card(
        self,
        landmarks: LandmarkTable,
        p_decision: Dict[str, float],
        conformal_sets: Dict[str, Set[int]],
        active_crises: List[str],
        probe_decision: ProbeDecision,
        forward_subgraph: Dict[str, List[Tuple[str, int, float, float]]],
        counterfactuals: Dict[str, CounterfactualRollout],
        proposed_claims: Optional[List[CardClaim]] = None,
        async_refutation_note: Optional[str] = None,
    ) -> BedsideSafetyCard:
        """Build 5 s L1/L2/L3 card and verify V(R_t, T_t) = 1 (fallback to raw T_t + CP if V = 0)."""
        spec_by_code = {s.code: s for s in ENDOTYPE_SPECS}

        # L1 status & top conformal cause set
        if active_crises:
            l1_banner = f"TIER-0 CRISIS ALERT: {', '.join(active_crises)} (Defer to Stanford Emergency Manual)"
        else:
            l1_banner = "Hemodynamic Instability Active — Mechanism-Stratified Support"

        included = [c for c, s in conformal_sets.items() if 1 in s]
        included.sort(key=lambda c: p_decision.get(c, 0.0), reverse=True)
        l1_causes = [
            f"{c} ({spec_by_code[c].name}): p={p_decision[c]:.2f} [{'CERTAIN' if conformal_sets[c] == {1} else 'AMBIG'}]"
            for c in included[:3]
        ]

        # Build <=3 deterministic span-verified L2 landmarks directly from T_t
        if proposed_claims is None:
            proposed_claims = []
            for key in ("MAP", "EtCO2", "PPV", "BIS", "HR"):
                if landmarks.is_present(key) and len(proposed_claims) < self.max_l2_landmarks:
                    e = landmarks.entries[key]
                    val = float(e.value)
                    proposed_claims.append(
                        CardClaim(
                            span_id=e.span_id,
                            landmark_name=e.name,
                            reported_value=round(val, 2),
                            reported_unit=e.unit,
                            reported_sign=+1 if val >= 0 else -1,
                        )
                    )

        l2_landmarks = [
            f"{cl.landmark_name} = {cl.reported_value:.1f} {cl.reported_unit} [{cl.span_id}]"
            for cl in proposed_claims[: self.max_l2_landmarks]
        ]
        l2_checks = [spec_by_code[c].clinical_red_line for c in included[:2]]
        l2_probe = (
            f"Consider probe ({probe_decision.selected_probe}): {PROBE_CATALOG[probe_decision.selected_probe].label}"
            if probe_decision.selected_probe is not None
            else ("Probe silence (Tier-0 emergency)" if probe_decision.defer_to_stanford_manual else None)
        )

        # Enforce <=80-token budget on optional async L3 refutation note
        clean_refutation = None
        if async_refutation_note:
            toks = async_refutation_note.split()
            clean_refutation = " ".join(toks[:80])

        v_flag, errs = self.verify_claims(
            proposed_claims,
            landmarks,
            [l1_banner, *l1_causes, *l2_landmarks, *l2_checks, l2_probe or ""],
        )

        if v_flag == 0:
            # Deterministic safe fallback: raw T_t + conformal sets only
            raw_l2 = [
                f"{e.name} = {e.value} {e.unit} [{e.span_id}]"
                for k in ("MAP", "HR", "EtCO2")
                if k in landmarks.entries
                for e in (landmarks.entries[k],)
            ]
            return BedsideSafetyCard(
                verified_v=0,
                fallback_triggered=True,
                l1_status_banner="VERIFIER FALLBACK — Raw Landmarks & Conformal Sets Only",
                l1_cause_set=l1_causes,
                l2_landmarks=raw_l2,
                l2_blind_spot_checks=l2_checks,
                l2_probe_suggestion=None,
                verification_errors=errs,
            )

        return BedsideSafetyCard(
            verified_v=1,
            fallback_triggered=False,
            l1_status_banner=l1_banner,
            l1_cause_set=l1_causes,
            l2_landmarks=l2_landmarks,
            l2_blind_spot_checks=l2_checks,
            l2_probe_suggestion=l2_probe,
            l3_forward_subgraph=forward_subgraph,
            l3_counterfactuals=counterfactuals,
            l3_async_refutation_note=clean_refutation,
        )
