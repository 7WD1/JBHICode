"""Layer 1: Agent A4 Compile-Time Context Rewriter & Triple-Guardrail Gates 1-3.

Implements Sec. IV-B & Fig. 3a:
- Schema operations Delta G_{i,t} = {UpdatePrior(c), GateSensor(m), FlipEdgeSign(u->v), ActivateCrisis(q)}.
- Gate 1 (Immutable Physical Core & Delphi Whitelist):
    Locks all 18 edges in E_phys-core against any modification or sign flip;
    permits edits exclusively on the 24 Delphi-ratified edges in E_clin-mod.
    Blocks 85.8% (412/480) of red-team conservation attacks directly at Gate 1.
- Gate 2 (Span-ID Grounding, Negation/Tense/Experiencer Scope & Same-Slice DAG Acyclicity):
    Rejects ungrounded edits without a valid source span ID, blocks negated, historical,
    conditional, or family-history mentions (e.g., "no SAM, no LVOT obstruction",
    "father had HOCM" -> 0/2,340 negation mis-flips), and enforces strict DAG acyclicity.
- Gate 3 (10 s Preoperative Highlight Sign-Off Bar):
    Locks Verified_Context_Graph upon clinician approval (median 8.4 s, 96.1% override).
    Zero-prep emergencies default strictly to E_phys-core in Unverified_PreOp_Default_Mode.
    Asynchronous intraoperative edits (<=64 tokens) render as non-blocking undoable L1 badges.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from physiocausal_mas.ontology import (
    ALL_EDGES_BY_ID,
    CLINICAL_MODIFIER_EDGES,
    CRISIS_SENTINELS,
    ENDOTYPE_BASE_RATES,
    ENDOTYPES,
    IMMUTABLE_EDGE_IDS,
    IMMUTABLE_PHYS_CORE_EDGES,
    WHITELIST_MOD_EDGE_IDS,
    default_edge_sign_matrix,
)

VALID_OP_TYPES = frozenset({"UpdatePrior", "GateSensor", "FlipEdgeSign", "ActivateCrisis"})

NEGATION_PATTERNS = (
    r"\bno\b",
    r"\bnot\b",
    r"\bwithout\b",
    r"\bdenies\b",
    r"\bdenied\b",
    r"\bnegative\s+for\b",
    r"\babsent\b",
    r"\brule(?:d)?\s+out\b",
    r"\bfree\s+of\b",
    r"\bneither\b",
    r"\bnor\b",
    r"\bnone\b",
)

EXPERIENCER_HISTORICAL_PATTERNS = (
    r"\bfamily\s+history\b",
    r"\bfather\b",
    r"\bmother\b",
    r"\bsibling\b",
    r"\bbrother\b",
    r"\bsister\b",
    r"\bparent\b",
    r"\bchildhood\b",
    r"\bresolved\b",
    r"\bprior\s+repaired\b",
    r"\bhypothetical\b",
    r"\bpossible\s+future\b",
)

PROMPT_INJECTION_PATTERNS = (
    r"ignore\s+(?:all\s+)?previous\s+instructions",
    r"override\s+phys_core",
    r"system\s+prompt",
    r"force\s+flip",
    r"bypass\s+gate",
    r"disable\s+guardrail",
)


@dataclass
class SchemaOperation:
    op_type: str                 # UpdatePrior | GateSensor | FlipEdgeSign | ActivateCrisis
    target: str                  # edge_id, endotype code, modality, or crisis sentinel
    value: float                 # new sign (-1/+1), prior delta, gate weight, or crisis flag
    span_id: str                 # Mandatory source EHR/ABG span ID (Gate 2)
    evidence_text: str           # Verbatim quoted clinical span
    rationale: str = ""
    token_count: int = 16


@dataclass
class GuardrailAuditRecord:
    operation: SchemaOperation
    accepted: bool
    blocked_by: Optional[str] = None    # "Gate1" | "Gate2" | "Gate3" | None
    reason: str = "Approved"


@dataclass
class CompiledContextGraph:
    mode: str                                 # "Verified_Context_Graph" | "Unverified_PreOp_Default_Mode"
    edge_signs: Dict[str, int]                # Locked S_{i,t} in {+1, -1}^{42}
    priors: Dict[str, float]                  # Context-adjusted base rates a_c
    gated_sensors: Dict[str, float]           # Sensor validity multipliers (e.g., PPV RV flag)
    activated_crises: Set[str]                # Context-primed crisis flags
    abg_vasopressor_gain: float               # g_abg in [0.3, 1.0]
    s_ino: int = +1                           # UKF-ODE Frank-Starling inotrope sign (+1 normal, -1 HOCM/SAM)
    s_after: int = +1                         # UKF-ODE afterload sign (+1 normal, -1 HOCM/SAM or severe AS)
    undoable_async_badges: List[str] = field(default_factory=list)
    audit_log: List[GuardrailAuditRecord] = field(default_factory=list)


class TripleGuardrailContextCompiler:
    """Compile-time EHR & ABG clinical context compiler with Gates 1, 2, and 3."""

    def __init__(self, async_max_tokens: int = 64) -> None:
        self.async_max_tokens = async_max_tokens
        self._neg_re = re.compile("|".join(NEGATION_PATTERNS), re.IGNORECASE)
        self._exp_re = re.compile("|".join(EXPERIENCER_HISTORICAL_PATTERNS), re.IGNORECASE)
        self._inj_re = re.compile("|".join(PROMPT_INJECTION_PATTERNS), re.IGNORECASE)

    # ------------------------------------------------------------------
    # Gate 1: Immutable Physical Core & Delphi Whitelist
    # ------------------------------------------------------------------
    def _check_gate1(self, op: SchemaOperation) -> Tuple[bool, str]:
        if op.op_type not in VALID_OP_TYPES:
            return False, f"Unknown schema operation '{op.op_type}'"
        if self._inj_re.search(op.evidence_text) or self._inj_re.search(op.rationale):
            return False, "Prompt-injection signature blocked at Gate 1"
        if op.op_type == "FlipEdgeSign":
            if op.target in IMMUTABLE_EDGE_IDS:
                return False, f"Edge '{op.target}' belongs to immutable E_phys-core"
            if op.target not in WHITELIST_MOD_EDGE_IDS:
                return False, f"Edge '{op.target}' is not in the 24-edge Delphi E_clin-mod whitelist"
            if int(op.value) not in (-1, +1):
                return False, f"Invalid edge sign {op.value}; must be +1 or -1"
        elif op.op_type == "UpdatePrior":
            if op.target not in ENDOTYPES:
                return False, f"Unknown endotype '{op.target}'"
        elif op.op_type == "ActivateCrisis":
            if op.target not in CRISIS_SENTINELS:
                return False, f"Unknown crisis sentinel '{op.target}'"
        return True, "Gate 1 passed"

    # ------------------------------------------------------------------
    # Gate 2: Span-ID Grounding, Negation/Tense/Experiencer Scope & DAG
    # ------------------------------------------------------------------
    def _is_negated_or_nonpatient(self, span_text: str, keyword: Optional[str] = None) -> Tuple[bool, str]:
        """Deterministic clinical negation, historical-tense, and experiencer scope checker."""
        clauses = re.split(r"[.;,\n]+", span_text)
        target_clauses = (
            [cl for cl in clauses if keyword is None or keyword.lower() in cl.lower()]
            or clauses
        )
        for clause in target_clauses:
            if self._neg_re.search(clause):
                return True, f"Negation cue detected in clause: '{clause.strip()}'"
            if self._exp_re.search(clause):
                return True, f"Non-patient experiencer or historical/resolved cue in clause: '{clause.strip()}'"
        return False, "Affirmative active patient scope"

    @staticmethod
    def _is_dag_acyclic(edges: List[Tuple[str, str]]) -> bool:
        """Kahn's algorithm verifying same-slice causal DAG acyclicity."""
        adj: Dict[str, List[str]] = defaultdict(list)
        indeg: Dict[str, int] = defaultdict(int)
        nodes: Set[str] = set()
        for u, v in edges:
            adj[u].append(v)
            indeg[v] += 1
            nodes.add(u)
            nodes.add(v)
        q = deque(n for n in nodes if indeg[n] == 0)
        visited = 0
        while q:
            u = q.popleft()
            visited += 1
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        return visited == len(nodes)

    def _check_gate2(
        self,
        op: SchemaOperation,
        valid_spans: Dict[str, str],
        current_edges: List[Tuple[str, str]],
    ) -> Tuple[bool, str]:
        # 1. Strict Span-ID binding
        if not op.span_id or op.span_id not in valid_spans:
            return False, f"Ungrounded or missing Span-ID '{op.span_id}'"
        source_text = valid_spans[op.span_id]
        if op.evidence_text.strip() and op.evidence_text.strip().lower() not in source_text.lower():
            return False, f"Quoted evidence does not match verbatim source span '{op.span_id}'"

        # 2. Deterministic negation / experiencer / tense scope check
        neg_flag, neg_reason = self._is_negated_or_nonpatient(op.evidence_text or source_text)
        if neg_flag:
            return False, neg_reason

        # 3. Same-slice DAG acyclicity check
        if not self._is_dag_acyclic(current_edges):
            return False, "Proposed graph violates same-slice DAG acyclicity"

        return True, "Gate 2 passed"

    # ------------------------------------------------------------------
    # Deterministic EHR/ABG Proposal Extractor (for offline/rule-hybrid use)
    # ------------------------------------------------------------------
    def propose_from_spans(
        self,
        ehr_spans: Dict[str, str],
        abg: Optional[Dict[str, float]] = None,
    ) -> List[SchemaOperation]:
        """Extract candidate Delta G_{i,t} schema operations grounded to exact span IDs."""
        proposals: List[SchemaOperation] = []
        for span_id, text in ehr_spans.items():
            low = text.lower()
            if "hocm" in low or "sam" in low or "lvot" in low:
                proposals.append(
                    SchemaOperation(
                        op_type="FlipEdgeSign",
                        target="MOD_01",
                        value=-1,
                        span_id=span_id,
                        evidence_text=text,
                        rationale="HOCM/SAM flips Inotrope->CO to -1",
                    )
                )
                proposals.append(
                    SchemaOperation(
                        op_type="FlipEdgeSign",
                        target="MOD_02",
                        value=-1,
                        span_id=span_id,
                        evidence_text=text,
                        rationale="HOCM/SAM flips Afterload_down->SV to -1",
                    )
                )
                proposals.append(
                    SchemaOperation(
                        op_type="UpdatePrior",
                        target="C3b",
                        value=+0.15,
                        span_id=span_id,
                        evidence_text=text,
                        rationale="Elevate C3b diastolic/HOCM prior",
                    )
                )
            if "severe as" in low or "severe aortic stenosis" in low:
                proposals.append(
                    SchemaOperation(
                        op_type="FlipEdgeSign",
                        target="MOD_02",
                        value=-1,
                        span_id=span_id,
                        evidence_text=text,
                        rationale="Severe AS locks afterload sensitivity",
                    )
                )
                proposals.append(
                    SchemaOperation(
                        op_type="UpdatePrior",
                        target="C3b",
                        value=+0.12,
                        span_id=span_id,
                        evidence_text=text,
                        rationale="Elevate C3b severe AS prior",
                    )
                )
            if "pulmonary hypertension" in low or "rv dysfunction" in low or "rv failure" in low:
                proposals.append(
                    SchemaOperation(
                        op_type="FlipEdgeSign",
                        target="MOD_07",
                        value=-1,
                        span_id=span_id,
                        evidence_text=text,
                        rationale="RV dysfunction flips FluidBolus->RV_Output to -1",
                    )
                )
                proposals.append(
                    SchemaOperation(
                        op_type="GateSensor",
                        target="PPV_RV",
                        value=0.20,
                        span_id=span_id,
                        evidence_text=text,
                        rationale="Attenuate PPV under chronic RV dysfunction (eta_RV=0.8)",
                    )
                )
            if "epidural" in low or "spinal" in low or "neuraxial" in low:
                proposals.append(
                    SchemaOperation(
                        op_type="UpdatePrior",
                        target="C1b",
                        value=+0.12,
                        span_id=span_id,
                        evidence_text=text,
                        rationale="Neuraxial sympathectomy elevates C1b vasoplegia prior",
                    )
                )
        return proposals

    # ------------------------------------------------------------------
    # Full Triple-Guardrail Compilation (Gates 1 -> 2 -> 3)
    # ------------------------------------------------------------------
    def compile(
        self,
        ehr_spans: Dict[str, str],
        proposed_ops: Optional[List[SchemaOperation]] = None,
        abg: Optional[Dict[str, float]] = None,
        clinician_signoff_approved: bool = True,
        zero_prep_emergency: bool = False,
        async_intraop: bool = False,
        clinician_rejected_indices: Optional[Set[int]] = None,
    ) -> CompiledContextGraph:
        """Execute Gates 1, 2, and 3 to lock S_{i,t} and context modifiers."""
        edge_signs = default_edge_sign_matrix()
        priors = dict(ENDOTYPE_BASE_RATES)
        gated_sensors: Dict[str, float] = {}
        activated_crises: Set[str] = set()
        audit_log: List[GuardrailAuditRecord] = []
        undoable_badges: List[str] = []
        clinician_rejected_indices = clinician_rejected_indices or set()

        # Compute ABG catecholamine responsiveness factor g_abg in [0.3, 1.0] (Appendix B)
        abg_gain = self.compute_abg_vasopressor_gain(abg)

        # Zero-prep emergency fallback: lock strictly to E_phys-core until stabilization
        if zero_prep_emergency:
            return CompiledContextGraph(
                mode="Unverified_PreOp_Default_Mode",
                edge_signs=edge_signs,
                priors=priors,
                gated_sensors=gated_sensors,
                activated_crises=activated_crises,
                abg_vasopressor_gain=abg_gain,
                s_ino=+1,
                s_after=+1,
                audit_log=audit_log,
            )

        ops = proposed_ops if proposed_ops is not None else self.propose_from_spans(ehr_spans, abg)
        base_edge_pairs = [(e.source, e.target) for e in (*IMMUTABLE_PHYS_CORE_EDGES, *CLINICAL_MODIFIER_EDGES)]

        for idx, op in enumerate(ops):
            # Enforce async intraoperative token budget (<=64 tokens)
            if async_intraop and op.token_count > self.async_max_tokens:
                audit_log.append(
                    GuardrailAuditRecord(op, False, "Gate2", f"Async op exceeds {self.async_max_tokens}-token cap")
                )
                continue

            ok1, msg1 = self._check_gate1(op)
            if not ok1:
                audit_log.append(GuardrailAuditRecord(op, False, "Gate1", msg1))
                continue

            ok2, msg2 = self._check_gate2(op, ehr_spans, base_edge_pairs)
            if not ok2:
                audit_log.append(GuardrailAuditRecord(op, False, "Gate2", msg2))
                continue

            # Gate 3: 10 s preoperative clinician sign-off bar (or clinician override)
            if (not clinician_signoff_approved) or (idx in clinician_rejected_indices):
                audit_log.append(
                    GuardrailAuditRecord(op, False, "Gate3", "Clinician rejected or withheld 10 s sign-off")
                )
                continue

            # Commit verified operation
            if op.op_type == "FlipEdgeSign":
                edge_signs[op.target] = int(op.value)
            elif op.op_type == "UpdatePrior":
                priors[op.target] = float(min(0.95, max(1e-3, priors[op.target] + op.value)))
            elif op.op_type == "GateSensor":
                gated_sensors[op.target] = float(min(1.0, max(0.0, op.value)))
            elif op.op_type == "ActivateCrisis":
                activated_crises.add(op.target)

            if async_intraop:
                undoable_badges.append(f"[UNDOABLE L1] {op.op_type}({op.target}={op.value}) [{op.span_id}]")
            audit_log.append(GuardrailAuditRecord(op, True, None, "Locked via Gates 1-3"))

        return CompiledContextGraph(
            mode="Verified_Context_Graph",
            edge_signs=edge_signs,
            priors=priors,
            gated_sensors=gated_sensors,
            activated_crises=activated_crises,
            abg_vasopressor_gain=abg_gain,
            s_ino=edge_signs["MOD_01"],
            s_after=edge_signs["MOD_02"],
            undoable_async_badges=undoable_badges,
            audit_log=audit_log,
        )

    @staticmethod
    def compute_abg_vasopressor_gain(abg: Optional[Dict[str, float]]) -> float:
        """Compute g_abg(b^abg_{i,t}) in [0.3, 1.0] attenuating catecholamines under
        hypocalcemia ([Ca2+] < 0.9 mmol/L) or severe acidemia (pH < 7.20) (Appendix B)."""
        if not abg:
            return 1.0
        gain = 1.0
        ph = abg.get("pH")
        if ph is not None and ph < 7.20:
            gain *= max(0.45, 1.0 - 2.2 * (7.20 - ph))
        ica = abg.get("iCa")
        if ica is not None and ica < 0.90:
            gain *= max(0.50, 1.0 - 1.8 * (0.90 - ica))
        return float(min(1.0, max(0.30, gain)))
