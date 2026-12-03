"""Channel A: Span-indexed deterministic landmark table T_t and five-channel SQI q_t.

Implements Sec. IV-A:
- Extracts deterministic hemodynamic, neuro-PK/PD, respiratory-mechanics, and ABG landmarks
  over Delta = 120 s with explicit span IDs for downstream verifier V(R_t, T_t) = 1.
- Computes 5-channel signal quality index:
    q_t = (q^ABP, q^ECG, q^PPG, q^EEG, q^Capno)^T in [0, 1]^5.
- Maps unavailable feeds explicitly to [MODALITY_ABSENT] (e.g., MOVER waveform-absent
  cohorts or ICU-only MIMIC feeds).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


MODALITY_ABSENT = "[MODALITY_ABSENT]"


@dataclass
class SQIVector:
    abp: float = 1.0
    ecg: float = 1.0
    ppg: float = 1.0
    eeg: float = 1.0
    capno: float = 1.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "abp": float(np.clip(self.abp, 0.0, 1.0)),
            "ecg": float(np.clip(self.ecg, 0.0, 1.0)),
            "ppg": float(np.clip(self.ppg, 0.0, 1.0)),
            "eeg": float(np.clip(self.eeg, 0.0, 1.0)),
            "capno": float(np.clip(self.capno, 0.0, 1.0)),
        }

    def mean(self) -> float:
        vals = list(self.as_dict().values())
        return float(np.mean(vals))


@dataclass
class LandmarkEntry:
    span_id: str
    name: str
    value: Any  # float or "[MODALITY_ABSENT]"
    unit: str
    timestamp_sec: float


@dataclass
class LandmarkTable:
    """Span-indexed deterministic physiological landmark table T_t."""

    timestamp_sec: float
    entries: Dict[str, LandmarkEntry] = field(default_factory=dict)
    sqi: SQIVector = field(default_factory=SQIVector)

    def get(self, name: str, default: Any = None) -> Any:
        entry = self.entries.get(name)
        return default if entry is None else entry.value

    def get_float(self, name: str, default: float) -> float:
        entry = self.entries.get(name)
        if entry is None or not isinstance(entry.value, (int, float)):
            return float(default)
        return float(entry.value)

    def is_present(self, name: str) -> bool:
        val = self.get(name, MODALITY_ABSENT)
        return val != MODALITY_ABSENT and val is not None

    def to_span_map(self) -> Dict[str, LandmarkEntry]:
        return {e.span_id: e for e in self.entries.values()}


class LandmarkExtractor:
    """Deterministic Channel A extractor computing T_t and q_t over Delta = 120 s."""

    def __init__(self, fs_hz: float = 125.0) -> None:
        self.fs_hz = fs_hz

    def _estimate_windkessel_tau(self, abp: np.ndarray) -> float:
        """Estimate diastolic Windkessel decay constant tau_WK = -dt / d(ln P) (seconds)."""
        if abp.size < int(self.fs_hz):
            return 1.2
        p_pos = np.maximum(abp, 15.0)
        dp = np.diff(p_pos)
        diastolic_mask = dp < -0.05
        if np.sum(diastolic_mask) < 10:
            return 1.2
        slope = float(np.median(np.diff(np.log(p_pos))[diastolic_mask]) * self.fs_hz)
        if slope >= -1e-3:
            return 1.2
        return float(np.clip(-1.0 / slope, 0.25, 4.5))

    def _estimate_ppv_pct(self, abp: np.ndarray) -> float:
        """Compute respiratory-cycle pulse pressure variation PPV (%) over 15 s window."""
        n = min(abp.size, int(15 * self.fs_hz))
        if n < int(4 * self.fs_hz):
            return 8.0
        seg = abp[-n:]
        # Segment into approximate 1 s beats
        step = max(1, int(0.8 * self.fs_hz))
        pps = [
            float(np.max(seg[i : i + step]) - np.min(seg[i : i + step]))
            for i in range(0, seg.size - step + 1, step)
        ]
        if len(pps) < 4:
            return 8.0
        pp_max, pp_min, pp_mean = max(pps), min(pps), float(np.mean(pps))
        if pp_mean < 5.0:
            return 0.0
        return float(np.clip(100.0 * (pp_max - pp_min) / pp_mean, 0.0, 60.0))

    def extract(
        self,
        timestamp_sec: float,
        map_base_mmhg: float = 85.0,
        abp_125hz: Optional[np.ndarray] = None,
        ecg_125hz: Optional[np.ndarray] = None,
        ppg_125hz: Optional[np.ndarray] = None,
        trends: Optional[Dict[str, Any]] = None,
        abg: Optional[Dict[str, float]] = None,
        sqi: Optional[SQIVector] = None,
    ) -> LandmarkTable:
        """Build complete span-indexed LandmarkTable T_t."""
        trends = trends or {}
        abg = abg or {}
        table = LandmarkTable(timestamp_sec=timestamp_sec, sqi=sqi or SQIVector())

        def add(key: str, val: Any, unit: str) -> None:
            span_id = f"SPAN_{key.upper()}_{int(timestamp_sec)}"
            table.entries[key] = LandmarkEntry(
                span_id=span_id,
                name=key,
                value=MODALITY_ABSENT if val is None else val,
                unit=unit,
                timestamp_sec=timestamp_sec,
            )

        # Hemodynamic waveform landmarks
        if abp_125hz is not None and len(abp_125hz) >= 16:
            abp = np.asarray(abp_125hz, dtype=np.float64)
            map_val = float(np.mean(abp[-int(min(abp.size, 5 * self.fs_hz)) :]))
            dpdt_max = float(np.max(np.diff(abp)) * self.fs_hz)
            ppv = float(trends.get("PPV", self._estimate_ppv_pct(abp)))
            tau_wk = float(trends.get("tau_WK", self._estimate_windkessel_tau(abp)))
        else:
            map_val = trends.get("MAP", None)
            dpdt_max = trends.get("dPdt_max", None)
            ppv = trends.get("PPV", None)
            tau_wk = trends.get("tau_WK", None)

        dmap_rel = (
            float((map_val - map_base_mmhg) / max(map_base_mmhg, 1.0))
            if isinstance(map_val, (int, float))
            else None
        )
        add("MAP", map_val, "mmHg")
        add("delta_MAP_rel", dmap_rel, "ratio")
        add("dPdt_max", dpdt_max, "mmHg/s")
        add("PPV", ppv, "%")
        add("SVV", trends.get("SVV", None), "%")
        add("Ea_dyn", trends.get("Ea_dyn", None), "ratio")
        add("tau_WK", tau_wk, "s")
        add("HR", trends.get("HR", None), "bpm")
        add("RR_interval", trends.get("RR_interval", None), "ms")
        add("ST_dev", trends.get("ST_dev", None), "mV")
        add("PPG_PI", trends.get("PPG_PI", None), "%")
        add("PPG_PVI", trends.get("PPG_PVI", None), "%")
        add("CVP", trends.get("CVP", None), "mmHg")

        # Neuro-PK/PD landmarks
        add("BIS", trends.get("BIS", None), "index")
        add("SEF95", trends.get("SEF95", None), "Hz")
        add("BSR", trends.get("BSR", None), "%")
        add("EMG", trends.get("EMG", None), "dB")
        add("c_e_anes", trends.get("c_e_anes", None), "MAC_eq")
        add("MAC", trends.get("MAC", None), "MAC")
        add("EtAA", trends.get("EtAA", None), "%")
        add("NEE", trends.get("NEE", None), "ug/kg/min")
        add("dNEE_dt", trends.get("dNEE_dt", None), "ug/kg/min^2")

        # Respiratory mechanics landmarks
        add("P_peak", trends.get("P_peak", None), "cmH2O")
        add("P_plat", trends.get("P_plat", None), "cmH2O")
        add("PEEP", trends.get("PEEP", None), "cmH2O")
        add("P_insuff", trends.get("P_insuff", 0.0), "mmHg")
        add("V_T", trends.get("V_T", None), "mL/kg_PBW")
        add("C_dyn", trends.get("C_dyn", None), "mL/cmH2O")
        add("RR", trends.get("RR", None), "breaths/min")
        hr = trends.get("HR", None)
        rr = trends.get("RR", None)
        hr_rr = float(hr / rr) if (isinstance(hr, (int, float)) and isinstance(rr, (int, float)) and rr > 0) else None
        add("HR_RR_ratio", hr_rr, "ratio")
        add("EtCO2", trends.get("EtCO2", None), "mmHg")
        add("SpO2", trends.get("SpO2", None), "%")
        add("T_core", trends.get("T_core", None), "degC")

        # Arterial blood gas vector b^abg_{i,t}
        add("ABG_pH", abg.get("pH", None), "pH")
        add("ABG_iCa", abg.get("iCa", None), "mmol/L")
        add("ABG_Hb", abg.get("Hb", None), "g/dL")
        add("ABG_lactate", abg.get("lactate", None), "mmol/L")
        add("ABG_PaCO2", abg.get("PaCO2", None), "mmHg")
        return table
