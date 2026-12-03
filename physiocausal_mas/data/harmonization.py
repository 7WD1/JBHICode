"""Cross-EHR Pharmacokinetic/Pharmacodynamic Harmonization (Greco-Minto & NEE) and INSPIRE De-Overlap.

Implements Sec. IV-A, Sec. V-A, and Supplementary Appendix B:
- Unified Greco-Minto synergistic anesthetic exposure c_e(t) uniting TIVA (propofol + remifentanil
  effect-site concentrations) and volatile minimum alveolar concentration (MAC) across VitalDB,
  MOVER (SIS and EPIC exports), MIMIC-IV/III WF, and INSPIRE.
- Standardized norepinephrine-equivalent (NEE) vasopressor infusion rate (ug / kg / min).
- De-overlapped INSPIRE cohort filter strictly excluding the 2016-2017 SNUH VitalDB window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np


# Standard clinical norepinephrine-equivalent conversion factors (Goradia et al. / Kotani et al.)
NEE_FACTORS: Dict[str, float] = {
    "norepinephrine_ug_kg_min": 1.0,
    "epinephrine_ug_kg_min": 1.0,
    "phenylephrine_ug_kg_min": 0.1,     # 10 ug/kg/min phenylephrine ~= 1 ug/kg/min NE
    "dopamine_ug_kg_min": 0.01,         # 100 ug/kg/min dopamine ~= 1 ug/kg/min NE
    "vasopressin_u_min": 2.5,           # 0.04 U/min vasopressin ~= 0.1 ug/kg/min NE (70 kg ref)
    "ephedrine_mg_min": 0.015,
}


def compute_nee_ug_kg_min(infusions: Dict[str, float], weight_kg: float = 70.0) -> float:
    """Compute standardized norepinephrine-equivalent dose NEE(t) in ug * kg^-1 * min^-1."""
    total = 0.0
    for key, factor in NEE_FACTORS.items():
        val = float(infusions.get(key, 0.0))
        if val <= 0.0:
            continue
        if key == "vasopressin_u_min":
            total += val * factor * (70.0 / max(weight_kg, 30.0))
        else:
            total += val * factor
    return float(max(0.0, total))


@dataclass
class BolusEvent:
    time_sec: float
    drug: str            # "propofol" | "remifentanil" | "phenylephrine" | "ephedrine" | "norepinephrine"
    dose_mg_or_ug: float


class GrecoMintoHarmonizer:
    """Project discrete IV boluses & volatile MAC onto unified Greco-Minto effect-site surface."""

    # Representative effect-site equilibration constants k_e0 (min^-1) & elimination k_10 (min^-1)
    PK_PARAMS: Dict[str, tuple[float, float, float]] = {
        # drug: (k_e0_per_min, k_10_per_min, c50_ref)
        "propofol":      (0.456, 0.119, 3.4),    # Schnider/Marsh approximation, C50 ~ 3.4 ug/mL
        "remifentanil":  (0.595, 0.514, 12.0),   # Minto approximation, C50 ~ 12 ng/mL
        "phenylephrine": (0.850, 0.420, 100.0),
        "ephedrine":     (0.350, 0.080, 10.0),
        "norepinephrine": (1.200, 0.550, 5.0),
    }

    def simulate_effect_site(
        self,
        times_sec: np.ndarray,
        boluses: Sequence[BolusEvent],
        drug: str,
        weight_kg: float = 70.0,
    ) -> np.ndarray:
        """Bi-exponential compartment projection from discrete SIS/EPIC boluses to C_e(t)."""
        k_e0, k_10, _ = self.PK_PARAMS[drug]
        t_min = np.asarray(times_sec, dtype=np.float64) / 60.0
        ce = np.zeros_like(t_min)
        vd_scale = max(weight_kg / 70.0, 0.4)
        for ev in boluses:
            if ev.drug != drug:
                continue
            dt = t_min - (ev.time_sec / 60.0)
            m = dt >= 0.0
            if not np.any(m):
                continue
            # Bateman effect-site impulse response
            denom = max(k_e0 - k_10, 1e-4)
            imp = (k_e0 / denom) * (np.exp(-k_10 * dt[m]) - np.exp(-k_e0 * dt[m]))
            ce[m] += (ev.dose_mg_or_ug / (20.0 * vd_scale)) * np.maximum(imp, 0.0)
        return ce

    def greco_minto_exposure(
        self,
        ce_propofol: np.ndarray,
        ce_remifentanil: np.ndarray,
        volatile_mac: np.ndarray,
        alpha_synergy: float = 1.4,
    ) -> np.ndarray:
        """Compute unified MAC-equivalent Greco-Minto response-surface exposure c_hat_e(t)."""
        u_p = np.maximum(ce_propofol, 0.0) / self.PK_PARAMS["propofol"][2]
        u_r = np.maximum(ce_remifentanil, 0.0) / self.PK_PARAMS["remifentanil"][2]
        u_v = np.maximum(volatile_mac, 0.0)
        # Greco synergistic interaction surface combining hypnotic + opioid + volatile MAC
        return u_p + u_v + u_r + alpha_synergy * (u_p + u_v) * u_r


def deoverlap_inspire_records(
    records: List[Dict[str, Any]],
    vitaldb_case_ids: set[str] | None = None,
    excluded_years: tuple[int, ...] = (2016, 2017),
) -> List[Dict[str, Any]]:
    """Filter INSPIRE cases strictly excluding 2016-2017 SNUH VitalDB overlap (Sec. V-A)."""
    vitaldb_case_ids = vitaldb_case_ids or set()
    kept = []
    for rec in records:
        yr = int(rec.get("surgery_year", 0))
        cid = str(rec.get("case_id", ""))
        if yr in excluded_years or cid in vitaldb_case_ids:
            continue
        kept.append(rec)
    return kept
