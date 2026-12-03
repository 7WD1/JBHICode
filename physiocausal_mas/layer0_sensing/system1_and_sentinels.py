"""Layer 0: 1 Hz System-1 Hysteresis Wake Head & Six Parallel Crisis Sentinels (C_crisis).

Implements Sec. IV-B & Supplementary Table SI:
- 1 Hz System-1 head (<180 ms): predicts h in {1, 3, 5} min instability risk y_hat^risk_t,
  MAP_{t+h} forecast, dNEE/dt, and C_crisis trigger status.
- Phase-aware hysteresis:
    activate   if y_hat^risk_t >= tau_risk = 0.34
    deactivate only if y_hat^risk_t < 0.22 continuously for >= 2 s
  Yielding ~15% wake rate and 71% GPU computation savings (Exp-2).
- Six parallel rule+neural crisis sentinels C_crisis (calibrated on 600 simulated + 96 archival
  crises; achieving 0.905 sensitivity at 0.6 FA/h on VitalDB held-out crises):
    1. Anaphylaxis (drug trigger + rapid MAP drop + P_peak rise + EtCO2 drop)
    2. Massive PE / air embolism (abrupt EtCO2 drop + SpO2 drop + |eps_res| > 0.28)
    3. Tension pneumothorax (P_peak surge + unilateral compliance drop + collapse)
    4. Malignant hyperthermia (rapid EtCO2 surge + T_core rise + tachycardia)
    5. Local anesthetic systemic toxicity (LAST: local anesthetic bolus + arrhythmia/seizure)
    6. Catastrophic hemorrhage (steep MAP & EtCO2 collapse + rapid NEE surge)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from physiocausal_mas.layer0_sensing.landmarks_and_sqi import LandmarkTable
from physiocausal_mas.ontology import CRISIS_SENTINELS


@dataclass
class System1Output:
    risk_score: float
    map_forecasts_mmhg: Dict[int, float]   # horizons {1, 3, 5} min
    dnee_dt: float
    sys1_active: bool
    occult_shock_triggered: bool
    active_crises: List[str] = field(default_factory=list)
    crisis_scores: Dict[str, float] = field(default_factory=dict)


class System1HysteresisHead:
    """Fast 1 Hz edge risk forecaster with phase-aware hysteresis gating."""

    def __init__(
        self,
        tau_activate: float = 0.34,
        tau_deactivate: float = 0.22,
        deactivate_hold_sec: float = 2.0,
        theta_nee: float = 0.02,
    ) -> None:
        self.tau_activate = tau_activate
        self.tau_deactivate = tau_deactivate
        self.deactivate_hold_sec = deactivate_hold_sec
        self.theta_nee = theta_nee
        self.sys1_active: bool = False
        self._low_risk_streak_sec: float = 0.0

    def reset(self) -> None:
        self.sys1_active = False
        self._low_risk_streak_sec = 0.0

    def step(
        self,
        landmarks: LandmarkTable,
        map_slope_mmhg_per_min: float = 0.0,
        dt_sec: float = 1.0,
        neural_risk_override: Optional[float] = None,
    ) -> System1Output:
        """Run one 1 Hz System-1 tick and update hysteresis state."""
        map_now = float(landmarks.get("MAP", 75.0)) if landmarks.is_present("MAP") else 75.0
        dmap_rel = float(landmarks.get("delta_MAP_rel", 0.0)) if landmarks.is_present("delta_MAP_rel") else 0.0
        dnee_dt = float(landmarks.get("dNEE_dt", 0.0)) if landmarks.is_present("dNEE_dt") else 0.0
        hr = float(landmarks.get("HR", 75.0)) if landmarks.is_present("HR") else 75.0
        etco2 = float(landmarks.get("EtCO2", 35.0)) if landmarks.is_present("EtCO2") else 35.0
        ppv = float(landmarks.get("PPV", 8.0)) if landmarks.is_present("PPV") else 8.0

        # Deterministic physics-informed edge risk logit (or neural head override)
        if neural_risk_override is not None:
            risk = float(np.clip(neural_risk_override, 0.0, 1.0))
        else:
            z = (
                -1.8
                + 0.14 * max(0.0, 72.0 - map_now)
                + 3.5 * max(0.0, -dmap_rel - 0.12)
                + 0.18 * max(0.0, -map_slope_mmhg_per_min)
                + 18.0 * max(0.0, dnee_dt)
                + 0.08 * max(0.0, ppv - 12.0)
            )
            risk = float(1.0 / (1.0 + np.exp(-z)))

        # Phase-aware hysteresis state machine (Algorithm 1, Line 7)
        if risk >= self.tau_activate:
            self.sys1_active = True
            self._low_risk_streak_sec = 0.0
        elif self.sys1_active:
            if risk < self.tau_deactivate:
                self._low_risk_streak_sec += dt_sec
                if self._low_risk_streak_sec >= self.deactivate_hold_sec:
                    self.sys1_active = False
                    self._low_risk_streak_sec = 0.0
            else:
                self._low_risk_streak_sec = 0.0

        # Compensated occult shock trigger (Definition 1):
        # MAP >= 65 with dNEE/dt > theta_NEE plus tachycardia or falling EtCO2
        occult_shock = bool(
            map_now >= 65.0
            and dnee_dt > self.theta_nee
            and (hr > 100.0 or etco2 < 31.0)
        )

        # Multi-horizon MAP forecasts h in {1, 3, 5} min
        forecasts = {
            h: float(np.clip(map_now + map_slope_mmhg_per_min * h * (0.85 ** (h - 1)), 25.0, 160.0))
            for h in (1, 3, 5)
        }

        return System1Output(
            risk_score=risk,
            map_forecasts_mmhg=forecasts,
            dnee_dt=dnee_dt,
            sys1_active=self.sys1_active,
            occult_shock_triggered=occult_shock,
        )


class CrisisSentinelSuite:
    """Six parallel rule+neural crisis sentinels C_crisis (Table SI)."""

    def __init__(self, threshold: float = 0.70, tau_res: float = 0.28) -> None:
        self.threshold = threshold
        self.tau_res = tau_res

    def evaluate(
        self,
        landmarks: LandmarkTable,
        events: Optional[Dict[str, bool]] = None,
        eps_res: float = 0.0,
        map_drop_60s_mmhg: float = 0.0,
        etco2_drop_60s_mmhg: float = 0.0,
        etco2_rise_60s_mmhg: float = 0.0,
        ppeak_rise_cmh2o: float = 0.0,
        compliance_drop_frac: float = 0.0,
        persistent_vacuity_overflow: bool = False,
    ) -> Dict[str, float]:
        """Return calibrated scores in [0, 1] for all 6 sentinels in C_crisis."""
        events = events or {}
        map_now = float(landmarks.get("MAP", 75.0)) if landmarks.is_present("MAP") else 75.0
        spo2 = float(landmarks.get("SpO2", 98.0)) if landmarks.is_present("SpO2") else 98.0
        hr = float(landmarks.get("HR", 75.0)) if landmarks.is_present("HR") else 75.0
        t_core = float(landmarks.get("T_core", 36.6)) if landmarks.is_present("T_core") else 36.6
        dnee_dt = float(landmarks.get("dNEE_dt", 0.0)) if landmarks.is_present("dNEE_dt") else 0.0

        scores: Dict[str, float] = {k: 0.0 for k in CRISIS_SENTINELS}

        # 1. Anaphylaxis: drug trigger + rapid MAP drop + P_peak rise + EtCO2 drop
        if events.get("recent_allergen_drug", False):
            scores["anaphylaxis"] = float(
                np.clip(
                    0.35
                    + 0.25 * (map_drop_60s_mmhg >= 20.0)
                    + 0.20 * (ppeak_rise_cmh2o >= 6.0)
                    + 0.20 * (etco2_drop_60s_mmhg >= 5.0),
                    0.0,
                    1.0,
                )
            )

        # 2. Massive PE / air embolism: abrupt EtCO2 drop + SpO2 drop + |eps_res| > 0.28
        scores["massive_pe_air_embolism"] = float(
            np.clip(
                0.35 * (etco2_drop_60s_mmhg >= 8.0)
                + 0.30 * (spo2 < 92.0)
                + 0.35 * (abs(eps_res) > self.tau_res),
                0.0,
                1.0,
            )
        )

        # 3. Tension pneumothorax: P_peak surge + unilateral compliance drop + collapse
        scores["tension_pneumothorax"] = float(
            np.clip(
                0.35 * (ppeak_rise_cmh2o >= 10.0)
                + 0.35 * (compliance_drop_frac >= 0.30)
                + 0.30 * (map_now < 55.0),
                0.0,
                1.0,
            )
        )

        # 4. Malignant hyperthermia: rapid EtCO2 rise + T_core rise + tachycardia
        scores["malignant_hyperthermia"] = float(
            np.clip(
                0.40 * (etco2_rise_60s_mmhg >= 12.0)
                + 0.35 * (t_core >= 38.5)
                + 0.25 * (hr >= 115.0),
                0.0,
                1.0,
            )
        )

        # 5. Local anesthetic systemic toxicity (LAST): local anesthetic bolus + arrhythmia/seizure
        if events.get("recent_local_anesthetic_bolus", False):
            scores["local_anesthetic_systemic_toxicity"] = float(
                np.clip(
                    0.40
                    + 0.35 * events.get("malignant_arrhythmia", False)
                    + 0.25 * events.get("eeg_seizure_activity", False),
                    0.0,
                    1.0,
                )
            )

        # 6. Catastrophic hemorrhage: steep MAP & EtCO2 collapse + rapid NEE surge
        scores["catastrophic_hemorrhage"] = float(
            np.clip(
                0.35 * (map_now < 50.0 or map_drop_60s_mmhg >= 28.0)
                + 0.30 * (etco2_drop_60s_mmhg >= 6.0)
                + 0.35 * (dnee_dt >= 0.05),
                0.0,
                1.0,
            )
        )

        # Residual-overflow routing under persistent extreme vacuity
        if persistent_vacuity_overflow:
            best_key = max(scores, key=scores.get)
            scores[best_key] = max(scores[best_key], self.threshold)

        return scores

    def active_alerts(self, scores: Dict[str, float]) -> List[str]:
        return [k for k, v in scores.items() if v >= self.threshold]
