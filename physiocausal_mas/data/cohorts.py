"""Cohort Split Builders, Subject-Disjoint Firewalls, Modality Masking, and 6-Class Fault Injection.

Implements Exp-1 cohort splitting (Table II & Table SIII) and Exp-8 robustness protocols
(structured modality masking across ABP/EEG/TCI/EHR and six injected intraoperative fault classes).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class CohortSplitSpec:
    name: str
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    group_key: str = "subjectid"


def subject_disjoint_split(
    records: Sequence[Dict[str, Any]],
    spec: CohortSplitSpec,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Partition cohort into strictly subject-disjoint 70/15/15 train/val/test splits."""
    rng = np.random.default_rng(seed)
    unique_subjects = sorted({str(r[spec.group_key]) for r in records})
    perm = rng.permutation(unique_subjects)
    n = len(perm)
    n_tr = int(round(n * spec.train_frac))
    n_va = int(round(n * spec.val_frac))
    tr_set = set(perm[:n_tr])
    va_set = set(perm[n_tr : n_tr + n_va])
    te_set = set(perm[n_tr + n_va :])

    assert tr_set.isdisjoint(va_set) and tr_set.isdisjoint(te_set) and va_set.isdisjoint(te_set)
    train = [r for r in records if str(r[spec.group_key]) in tr_set]
    val = [r for r in records if str(r[spec.group_key]) in va_set]
    test = [r for r in records if str(r[spec.group_key]) in te_set]
    return train, val, test


class ModalityMasker:
    """Exp-8 structured modality masking (w/o ABP, w/o EEG/BIS, w/o TCI pumps, w/o EHR)."""

    MODALITY_GROUPS: Dict[str, Tuple[str, ...]] = {
        "no_abp": ("abp_125hz", "MAP", "dPdt_max", "PPV", "SVV", "tau_WK"),
        "no_eeg_bis": ("BIS", "SEF95", "BSR", "EMG"),
        "no_tci_pumps": ("c_e_anes", "NEE", "dNEE_dt"),
        "no_ehr": ("ehr_spans",),
    }

    @classmethod
    def mask_sample(cls, sample: Dict[str, Any], condition: str) -> Dict[str, Any]:
        masked = dict(sample)
        if condition not in cls.MODALITY_GROUPS:
            raise ValueError(f"Unknown masking condition '{condition}'")
        for key in cls.MODALITY_GROUPS[condition]:
            if key in masked:
                masked[key] = None
        if "trends" in masked and isinstance(masked["trends"], dict):
            trends_copy = dict(masked["trends"])
            for key in cls.MODALITY_GROUPS[condition]:
                trends_copy.pop(key, None)
            masked["trends"] = trends_copy
        return masked


class FaultInjector:
    """Exp-8 six-class intraoperative sensing/delivery fault injection suite."""

    FAULT_CLASSES: Tuple[str, ...] = (
        "electrocautery",
        "arterial_damping",
        "fast_flush",
        "clock_drift",
        "pressor_detachment",
        "transducer_slip",
    )

    @staticmethod
    def inject(
        abp_125hz: np.ndarray,
        fault_class: str,
        fs_hz: float = 125.0,
        seed: int = 42,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Inject one of the six Exp-8 fault signatures and return (corrupted_abp, metadata)."""
        rng = np.random.default_rng(seed)
        x = np.asarray(abp_125hz, dtype=np.float64).copy()
        meta: Dict[str, Any] = {"fault_class": fault_class}

        if fault_class == "electrocautery":
            t = np.arange(x.size) / fs_hz
            x += 45.0 * np.sin(2.0 * np.pi * 35.0 * t) + rng.normal(0.0, 22.0, size=x.size)
        elif fault_class == "arterial_damping":
            mean_v = float(np.mean(x))
            x = mean_v + 0.12 * (x - mean_v)
            meta.update({"gardner_fn_hz": 7.5, "gardner_zeta": 1.45})
        elif fault_class == "fast_flush":
            n_flush = min(x.size, int(0.8 * fs_hz))
            x[-n_flush:] = 285.0
        elif fault_class == "clock_drift":
            meta["clock_skew_sec"] = 12.0
        elif fault_class == "pressor_detachment":
            x -= 22.0
            meta.update({"pump_pressure_mmhg": 0.0, "abrupt_map_drop_mmhg": 22.0})
        elif fault_class == "transducer_slip":
            x -= 28.0
            meta["nibp_map_mmhg"] = float(np.mean(abp_125hz))
        else:
            raise ValueError(f"Unknown fault class '{fault_class}'")
        return x, meta
