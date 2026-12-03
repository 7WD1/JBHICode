"""Three-layer decoupled hemodynamic ontology, latent mechanisms, agent views, and Delphi causal graph.

Implements:
- Definition 1 (Three-Layer Decoupled Ontology):
    * Layer 0: G_art(t), G_line(t) in [0, 1]
    * Layer 1: Nine-subtype conflict-free multi-label ontology C = {C1a..C5b} (Table I)
               with C5a--C5b mutual exclusivity
    * Layer 2: Six red-flag crisis sentinels C_crisis (Table SI)
- Nine latent physiological mechanisms V_lat (Sec. IV-B)
- Four overlapping agent mechanism views V_1..V_4 (Supplementary Table SI)
- Parent map Pa(c) with frozen convex weights gamma_{v->c} and polarities s_{v->c} (Table SI)
- 18 immutable physical conservation edges E_phys-core + 24 Delphi-ratified clinical modifier
  edges E_clin-mod (>=85% two-round consensus across five surgical subspecialties; App. B)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class EndotypeSpec:
    code: str
    name: str
    vitaldb_prevalence: float
    primary_action: str
    clinical_red_line: str
    exclusive_with: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CausalEdge:
    edge_id: str
    source: str
    target: str
    default_sign: int  # +1 or -1
    category: str      # "phys_core" or "clin_mod"
    description: str


# ------------------------------------------------------------------------------
# Layer 1: Nine-Subtype Conflict-Free Etiology Ontology (Main Table I)
# ------------------------------------------------------------------------------
ENDOTYPE_SPECS: Tuple[EndotypeSpec, ...] = (
    EndotypeSpec(
        code="C1a",
        name="Anesthetic-excess vasodilation",
        vitaldb_prevalence=0.246,
        primary_action="Lighten anesthetic depth + transient vasopressor",
        clinical_red_line="Exclude hypoperfusion-induced low-BIS inversion before lightening",
    ),
    EndotypeSpec(
        code="C1b",
        name="Non-anesthetic vasoplegia",
        vitaldb_prevalence=0.175,
        primary_action="Vasopressor support / neuraxial block & inflammatory check",
        clinical_red_line="Do not lighten anesthesia (awareness risk)",
    ),
    EndotypeSpec(
        code="C2",
        name="Hypovolemia / hemorrhage",
        vitaldb_prevalence=0.369,
        primary_action="Check surgical field, volume resuscitation / transfusion",
        clinical_red_line="Verify occult hemorrhage when MAP and EtCO2 drop before BIS",
    ),
    EndotypeSpec(
        code="C3a",
        name="LV systolic depression",
        vitaldb_prevalence=0.104,
        primary_action="Optimize coronary perfusion, assess inotropic support",
        clinical_red_line="Check ischemia / ST-segment changes and acidemia/iCa2+",
    ),
    EndotypeSpec(
        code="C3b",
        name="Diastolic / HOCM / severe AS",
        vitaldb_prevalence=0.060,
        primary_action="Preserve sinus rhythm, preload, and systemic afterload",
        clinical_red_line="No inotrope or vasodilator (dynamic LVOT / SAM collapse risk)",
    ),
    EndotypeSpec(
        code="C4a",
        name="Reversible P_it / PEEP obstruction",
        vitaldb_prevalence=0.130,
        primary_action="Lower insufflation pressure, adjust PEEP / ventilator settings",
        clinical_red_line="Verify dynamic compliance and pneumoperitoneum pressure",
    ),
    EndotypeSpec(
        code="C4b",
        name="Acute RV obstruction / pulmonary embolism",
        vitaldb_prevalence=0.035,
        primary_action="Relieve RV obstruction / pulmonary afterload reduction",
        clinical_red_line="No blind fluid bolus (worsens RV distension and septal shift)",
    ),
    EndotypeSpec(
        code="C5a",
        name="Vagal reflex / bradycardia",
        vitaldb_prevalence=0.101,
        primary_action="Halt surgical traction + anticholinergic assessment",
        clinical_red_line="Mutually exclusive with C5b",
        exclusive_with=("C5b",),
    ),
    EndotypeSpec(
        code="C5b",
        name="Tachyarrhythmia",
        vitaldb_prevalence=0.071,
        primary_action="Rate / rhythm control and cardioversion readiness",
        clinical_red_line="Mutually exclusive with C5a",
        exclusive_with=("C5a",),
    ),
)

ENDOTYPES: Tuple[str, ...] = tuple(spec.code for spec in ENDOTYPE_SPECS)
ENDOTYPE_TO_IDX: Dict[str, int] = {code: idx for idx, code in enumerate(ENDOTYPES)}
ENDOTYPE_BASE_RATES: Dict[str, float] = {
    spec.code: spec.vitaldb_prevalence for spec in ENDOTYPE_SPECS
}

# ------------------------------------------------------------------------------
# Layer 2: Six Red-Flag Crisis Sentinels C_crisis (Supplementary Table SI)
# ------------------------------------------------------------------------------
CRISIS_SENTINELS: Tuple[str, ...] = (
    "anaphylaxis",
    "massive_pe_air_embolism",
    "tension_pneumothorax",
    "malignant_hyperthermia",
    "local_anesthetic_systemic_toxicity",
    "catastrophic_hemorrhage",
)

# ------------------------------------------------------------------------------
# Nine Latent Physiological Mechanisms V_lat (Sec. IV-B & Table SI)
# ------------------------------------------------------------------------------
LATENT_MECHANISMS: Tuple[str, ...] = (
    "Preload_down",
    "SVR_down",
    "AnesDepth_up",
    "Contractility_down",
    "DiastFill_down",
    "Pit_up",
    "PVR_RV_up",
    "HR_down",
    "HR_up_Arrhy",
)
MECHANISM_TO_IDX: Dict[str, int] = {m: idx for idx, m in enumerate(LATENT_MECHANISMS)}

# ------------------------------------------------------------------------------
# Four Overlapping Multi-LoRA Agent Views V_1..V_4 (Supplementary Table SI)
# ------------------------------------------------------------------------------
AGENT_IDS: Tuple[str, ...] = ("A1_hemodyn", "A2_neuro_pkpd", "A3_resp_rv", "A4_context_abg")

AGENT_VIEWS: Dict[str, Tuple[str, ...]] = {
    "A1_hemodyn": (
        "Preload_down",
        "SVR_down",
        "Contractility_down",
        "DiastFill_down",
        "HR_down",
        "HR_up_Arrhy",
    ),
    "A2_neuro_pkpd": (
        "AnesDepth_up",
        "SVR_down",
        "Preload_down",
        "HR_down",
    ),
    "A3_resp_rv": (
        "Pit_up",
        "PVR_RV_up",
        "Preload_down",
        "SVR_down",
    ),
    "A4_context_abg": LATENT_MECHANISMS,
}

# Agent channel ownership M_k with normalized weights sum_m nu_{k,m} = 1 (Eq. 5)
AGENT_CHANNEL_WEIGHTS: Dict[str, Dict[str, float]] = {
    "A1_hemodyn": {"abp": 0.55, "ecg": 0.25, "ppg": 0.20},
    "A2_neuro_pkpd": {"eeg": 0.60, "abp": 0.25, "capno": 0.15},
    "A3_resp_rv": {"capno": 0.45, "abp": 0.35, "ppg": 0.20},
    "A4_context_abg": {"abp": 0.30, "ecg": 0.20, "ppg": 0.15, "eeg": 0.15, "capno": 0.20},
}

# ------------------------------------------------------------------------------
# Parent Map Pa(c) with Polarities s_{v->c} and Frozen Convex Weights gamma_{v->c}
# Calibrated on VitalDB development split and frozen online (Supplementary Table SI)
# ------------------------------------------------------------------------------
ENDOTYPE_PARENTS: Dict[str, Tuple[Tuple[str, int, float], ...]] = {
    # Format: (mechanism_name, polarity s_{v->c} in {+1, -1}, frozen convex weight gamma_{v->c})
    "C1a": (("SVR_down", +1, 0.55), ("AnesDepth_up", +1, 0.45)),
    "C1b": (("SVR_down", +1, 0.62), ("AnesDepth_up", -1, 0.38)),
    "C2":  (("Preload_down", +1, 1.00),),
    "C3a": (("Contractility_down", +1, 1.00),),
    "C3b": (("DiastFill_down", +1, 0.65), ("SVR_down", +1, 0.35)),
    "C4a": (("Pit_up", +1, 0.60), ("Preload_down", +1, 0.40)),
    "C4b": (("PVR_RV_up", +1, 0.70), ("Preload_down", -1, 0.30)),
    "C5a": (("HR_down", +1, 1.00),),
    "C5b": (("HR_up_Arrhy", +1, 1.00),),
}

# Verify convexity invariant at import time
for _c, _parents in ENDOTYPE_PARENTS.items():
    _w_sum = sum(w for _, _, w in _parents)
    assert abs(_w_sum - 1.0) < 1e-9, f"Weights for {_c} must sum to 1.0, got {_w_sum}"


# ------------------------------------------------------------------------------
# Gate 1 Immutable Physical Core E_phys-core (18 Edges, Locked Against Rewrites)
# ------------------------------------------------------------------------------
IMMUTABLE_PHYS_CORE_EDGES: Tuple[CausalEdge, ...] = (
    CausalEdge("PHYS_01", "CO", "MAP_minus_Pra", +1, "phys_core", "Ohm law: MAP - P_ra = CO * SVR"),
    CausalEdge("PHYS_02", "SVR", "MAP_minus_Pra", +1, "phys_core", "Ohm law: systemic vascular resistance"),
    CausalEdge("PHYS_03", "HR", "CO", +1, "phys_core", "Cardiac output identity: CO = HR * SV"),
    CausalEdge("PHYS_04", "SV", "CO", +1, "phys_core", "Cardiac output identity: stroke volume"),
    CausalEdge("PHYS_05", "V_eff", "VenousReturn", +1, "phys_core", "Guyton stressed-volume venous return"),
    CausalEdge("PHYS_06", "P_ra", "VenousReturn", -1, "phys_core", "Right-atrial back-pressure opposition"),
    CausalEdge("PHYS_07", "P_it", "P_ra", +1, "phys_core", "Intrathoracic pressure transmission to RA"),
    CausalEdge("PHYS_08", "VenousReturn", "Preload", +1, "phys_core", "Venous return governs ventricular preload"),
    CausalEdge("PHYS_09", "Preload", "SV", +1, "phys_core", "Frank-Starling ascending limb"),
    CausalEdge("PHYS_10", "SVR", "tau_WK", +1, "phys_core", "Windkessel diastolic decay tau_WK = R * C"),
    CausalEdge("PHYS_11", "E_es", "dPdt_max", +1, "phys_core", "Early-systolic contractility slope"),
    CausalEdge("PHYS_12", "CO", "EtCO2", +1, "phys_core", "Pulmonary perfusion coupling to EtCO2"),
    CausalEdge("PHYS_13", "P_plat", "P_it", +1, "phys_core", "Airway plateau pressure transmission"),
    CausalEdge("PHYS_14", "PEEP", "P_it", +1, "phys_core", "PEEP intrathoracic pressure transmission"),
    CausalEdge("PHYS_15", "P_insuff", "P_it", +1, "phys_core", "Pneumoperitoneum diaphragmatic load"),
    CausalEdge("PHYS_16", "Hemorrhage", "V_eff", -1, "phys_core", "Blood loss depletes effective circulating volume"),
    CausalEdge("PHYS_17", "PVR", "RV_Afterload", +1, "phys_core", "Pulmonary vascular resistance drives RV load"),
    CausalEdge("PHYS_18", "RV_Afterload", "LV_Preload", -1, "phys_core", "Ventricular interdependence under RV overload"),
)

# ------------------------------------------------------------------------------
# Gate 1 Five-Subspecialty Delphi Clinical Modifier Whitelist E_clin-mod (24 Edges)
# ------------------------------------------------------------------------------
CLINICAL_MODIFIER_EDGES: Tuple[CausalEdge, ...] = (
    CausalEdge("MOD_01", "Inotrope", "CO", +1, "clin_mod", "HOCM/SAM flips +1 -> -1 via dynamic LVOT obstruction"),
    CausalEdge("MOD_02", "Afterload_down", "SV", +1, "clin_mod", "HOCM/SAM or severe AS flips +1 -> -1"),
    CausalEdge("MOD_03", "AlphaAgonist", "SV", +1, "clin_mod", "HOCM/SAM pure alpha-agonist enhances LVOT geometry"),
    CausalEdge("MOD_04", "BetaAgonist", "LVOT_Grad", +1, "clin_mod", "HOCM/SAM beta-stimulation worsens obstruction"),
    CausalEdge("MOD_05", "Tachycardia", "DiastFill", -1, "clin_mod", "Severe AS / diastolic dysfunction rate sensitivity"),
    CausalEdge("MOD_06", "LossOfSinus", "Preload", -1, "clin_mod", "Atrial kick dependence in severe AS / LVH"),
    CausalEdge("MOD_07", "FluidBolus", "RV_Output", +1, "clin_mod", "Pulmonary HTN / acute RV failure flips +1 -> -1"),
    CausalEdge("MOD_08", "Hypercapnia", "PVR", +1, "clin_mod", "Pulmonary hypertension hypoxic/hypercapnic vasoconstriction"),
    CausalEdge("MOD_09", "Acidemia_pH", "VasopressorGain", +1, "clin_mod", "pH < 7.20 blunts alpha-adrenergic pressor response"),
    CausalEdge("MOD_10", "Hypocalcemia_iCa", "VasopressorGain", +1, "clin_mod", "iCa2+ < 0.9 mmol/L blunts vascular & inotropic tone"),
    CausalEdge("MOD_11", "Hypocalcemia_iCa", "Contractility", +1, "clin_mod", "Ionized calcium myocardial excitation-contraction coupling"),
    CausalEdge("MOD_12", "NeuraxialBlock", "SVR", -1, "clin_mod", "Thoracic epidural / spinal sympathectomy vasoplegia"),
    CausalEdge("MOD_13", "NeuraxialBlock", "HR", -1, "clin_mod", "High thoracic T1-T4 cardioaccelerator blockade"),
    CausalEdge("MOD_14", "VolatileAnes", "SVR", -1, "clin_mod", "Volatile anesthetic dose-dependent vasodilation"),
    CausalEdge("MOD_15", "Propofol_Ce", "VenousTone", -1, "clin_mod", "Propofol venodilation & unstressed volume shift"),
    CausalEdge("MOD_16", "PeritonealTraction", "VagalTone", +1, "clin_mod", "Visceral traction reflex bradycardia (C5a)"),
    CausalEdge("MOD_17", "OcularCarotidTraction", "VagalTone", +1, "clin_mod", "Oculocardiac / carotid sinus reflex"),
    CausalEdge("MOD_18", "BoneCement", "PVR", +1, "clin_mod", "Orthopedic bone-cement implantation syndrome RV load"),
    CausalEdge("MOD_19", "OneLungVent", "PVR", +1, "clin_mod", "Thoracic one-lung ventilation hypoxic pulmonary constriction"),
    CausalEdge("MOD_20", "OpenChest", "PPV_Validity", -1, "clin_mod", "Open thorax invalidates cyclic PPV fluid tracking"),
    CausalEdge("MOD_21", "Pneumoperitoneum", "PPV_Validity", -1, "clin_mod", "Laparoscopic insufflation attenuates PPV specificity"),
    CausalEdge("MOD_22", "ChronicBetaBlocker", "HR_Response", -1, "clin_mod", "Preop beta-blocker blunts compensatory tachycardia"),
    CausalEdge("MOD_23", "ACEi_ARB_Preop", "VasoplegiaPrior", +1, "clin_mod", "Preop ACEi/ARB elevates refractory vasoplegia prior"),
    CausalEdge("MOD_24", "SepsisInflam", "VasoplegiaPrior", +1, "clin_mod", "Systemic inflammation elevates C1b prior"),
)

assert len(IMMUTABLE_PHYS_CORE_EDGES) == 18
assert len(CLINICAL_MODIFIER_EDGES) == 24

IMMUTABLE_EDGE_IDS = frozenset(e.edge_id for e in IMMUTABLE_PHYS_CORE_EDGES)
WHITELIST_MOD_EDGE_IDS = frozenset(e.edge_id for e in CLINICAL_MODIFIER_EDGES)
ALL_EDGES_BY_ID: Dict[str, CausalEdge] = {
    e.edge_id: e for e in (*IMMUTABLE_PHYS_CORE_EDGES, *CLINICAL_MODIFIER_EDGES)
}
ALL_EDGES_BY_PAIR: Dict[Tuple[str, str], CausalEdge] = {
    (e.source, e.target): e for e in (*IMMUTABLE_PHYS_CORE_EDGES, *CLINICAL_MODIFIER_EDGES)
}


def default_edge_sign_matrix() -> Dict[str, int]:
    """Return baseline locked edge-sign map S_{i,0} in {+1, -1}^{|E|} (42 edges)."""
    return {e.edge_id: e.default_sign for e in (*IMMUTABLE_PHYS_CORE_EDGES, *CLINICAL_MODIFIER_EDGES)}


def get_mechanism_agents(mechanism: str) -> List[str]:
    """Return ordered list of agent IDs K_v = {k : v in V_k}."""
    return [agent_id for agent_id in AGENT_IDS if mechanism in AGENT_VIEWS[agent_id]]
