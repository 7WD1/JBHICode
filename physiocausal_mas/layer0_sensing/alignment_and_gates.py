"""Layer 0: Cross-device clock alignment, bandpass filtering, and dual fault gates (G_art, G_line).

Implements Sec. IV-A:
- Millisecond intra-monitor ABP--ECG--PPG pulse-arrival-time coherence (PAT_coherence).
- Inter-device clock skew estimation delta_skew via 60 s cross-correlation (±15 s search).
- 125 Hz resampling and zero-phase Butterworth bandpass filtering:
    ABP 0.5-25 Hz, ECG 0.5-40 Hz, PPG 0.5-8 Hz over history window Delta = 120 s.
- Arterial sensing gate G_art(t) in [0, 1] detecting six fault classes:
    1. Electrocautery HF noise
    2. 500 ms fast-flush square waves
    3. Gardner flush-test dynamic-response distortion (zeta > 1.0 overdamped,
       zeta < 0.2 underdamped, or natural frequency f_n < 12 Hz vs. 15-20 Hz)
    4. Passive catheter occlusion / overdamping morphology (lost dicrotic notch,
       blunted dP/dt_max, narrowed pulse pressure, ABP-NIBP/PPG divergence)
    5. Transducer height slip
    6. Clock drift (>5 s)
  Threshold G_art(t) >= theta_art = 0.70 suppresses etiology alerts and shows L2 catheter prompt.
- Infusion-delivery gate G_line(t) in [0, 1] firing on zero pump pressure or occlusion
  alarms with abrupt MAP drop while G_art < theta_art; G_line >= 0.70 preserves true MAP
  and raises an L1/L2 infusion-line alert.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

try:
    from scipy import signal as _sp_signal
    _HAS_SCIPY = True
except ImportError:
    _sp_signal = None
    _HAS_SCIPY = False


@dataclass
class FaultGateOutput:
    g_art: float
    g_line: float
    suppress_etiology_alerts: bool
    raise_catheter_prompt: bool
    raise_line_alert: bool
    preserve_true_map: bool
    clock_skew_sec: float
    pat_coherence: float
    component_scores: Dict[str, float] = field(default_factory=dict)


class SignalAlignerAndFaultGates:
    """Signal preprocessing, cross-device alignment, and decoupled G_art / G_line gates."""

    def __init__(
        self,
        target_hz: float = 125.0,
        theta_art: float = 0.70,
        theta_line: float = 0.70,
        max_skew_sec: float = 15.0,
        gardner_zeta_over: float = 1.0,
        gardner_zeta_under: float = 0.2,
        gardner_fn_min_hz: float = 12.0,
    ) -> None:
        self.target_hz = target_hz
        self.theta_art = theta_art
        self.theta_line = theta_line
        self.max_skew_sec = max_skew_sec
        self.gardner_zeta_over = gardner_zeta_over
        self.gardner_zeta_under = gardner_zeta_under
        self.gardner_fn_min_hz = gardner_fn_min_hz

    def resample_and_bandpass(
        self,
        waveform: np.ndarray,
        orig_hz: float,
        modality: str,
    ) -> np.ndarray:
        """Resample waveform to 125 Hz and apply modality-specific bandpass filter."""
        bands = {
            "abp": (0.5, 25.0),
            "ecg": (0.5, 40.0),
            "ppg": (0.5, 8.0),
        }
        if modality not in bands:
            raise ValueError(f"Unsupported modality '{modality}'; expected one of {list(bands)}")

        x = np.asarray(waveform, dtype=np.float64)
        if x.size < 16:
            return x.copy()

        if abs(orig_hz - self.target_hz) > 1e-3:
            num_samples = max(16, int(round(x.size * self.target_hz / orig_hz)))
            if _HAS_SCIPY:
                x = _sp_signal.resample(x, num_samples)
            else:
                x = np.interp(np.linspace(0.0, 1.0, num_samples), np.linspace(0.0, 1.0, x.size), x)

        low_hz, high_hz = bands[modality]
        nyq = 0.5 * self.target_hz
        dc = float(np.mean(x)) if modality == "abp" else 0.0
        if _HAS_SCIPY:
            sos = _sp_signal.butter(4, [low_hz / nyq, min(high_hz / nyq, 0.99)], btype="bandpass", output="sos")
            filtered = _sp_signal.sosfiltfilt(sos, x - dc) + dc
        else:
            freqs = np.fft.rfftfreq(x.size, d=1.0 / self.target_hz)
            spec = np.fft.rfft(x - dc)
            spec[(freqs < low_hz) | (freqs > high_hz)] = 0.0
            filtered = np.fft.irfft(spec, n=x.size) + dc
        return filtered

    def estimate_clock_skew(
        self,
        ref_trend_1hz: np.ndarray,
        aux_trend_1hz: np.ndarray,
    ) -> float:
        """Estimate inter-device clock skew delta_skew in [-15, +15] s over 60 s window."""
        a = np.asarray(ref_trend_1hz, dtype=np.float64)
        b = np.asarray(aux_trend_1hz, dtype=np.float64)
        n = min(a.size, b.size, 60)
        if n < 10:
            return 0.0
        a = a[-n:] - np.mean(a[-n:])
        b = b[-n:] - np.mean(b[-n:])
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom < 1e-9:
            return 0.0
        corr = np.correlate(a, b, mode="full") / denom
        lags = np.arange(-(n - 1), n)
        mask = np.abs(lags) <= int(self.max_skew_sec)
        best_lag = int(lags[mask][int(np.argmax(corr[mask]))])
        return float(best_lag)

    def compute_pat_coherence(
        self,
        ecg_125hz: np.ndarray,
        abp_125hz: np.ndarray,
        ppg_125hz: Optional[np.ndarray] = None,
    ) -> float:
        """Compute millisecond intra-monitor ABP--ECG--PPG pulse-arrival-time coherence in [0, 1]."""
        if ecg_125hz.size < int(2 * self.target_hz) or abp_125hz.size < int(2 * self.target_hz):
            return 1.0
        if _HAS_SCIPY:
            r_peaks, _ = _sp_signal.find_peaks(
                ecg_125hz,
                distance=int(0.35 * self.target_hz),
                prominence=float(np.std(ecg_125hz) * 0.8 + 1e-6),
            )
        else:
            thr = float(np.mean(ecg_125hz) + 1.2 * np.std(ecg_125hz))
            cand = np.where((ecg_125hz[1:-1] > ecg_125hz[:-2]) & (ecg_125hz[1:-1] >= ecg_125hz[2:]) & (ecg_125hz[1:-1] > thr))[0] + 1
            min_dist = int(0.35 * self.target_hz)
            kept = []
            for c in cand:
                if not kept or (c - kept[-1]) >= min_dist:
                    kept.append(int(c))
            r_peaks = np.asarray(kept, dtype=np.int64)
        if r_peaks.size < 3:
            return 0.5
        pats = []
        win = int(0.40 * self.target_hz)
        for rp in r_peaks:
            seg = abp_125hz[rp : min(abp_125hz.size, rp + win)]
            if seg.size > 5:
                pats.append(int(np.argmax(seg)) / self.target_hz)
        if len(pats) < 3:
            return 0.5
        pat_std_ms = float(np.std(pats) * 1000.0)
        coherence = float(np.exp(-((pat_std_ms / 40.0) ** 2)))
        if ppg_125hz is not None and ppg_125hz.size == abp_125hz.size:
            ppg_std = float(np.std(ppg_125hz))
            if ppg_std < 1e-6:
                coherence *= 0.7
        return float(np.clip(coherence, 0.0, 1.0))

    def score_fault_gates(
        self,
        abp_125hz: np.ndarray,
        ecg_125hz: Optional[np.ndarray] = None,
        ppg_125hz: Optional[np.ndarray] = None,
        nibp_map_mmhg: Optional[float] = None,
        gardner_fn_hz: Optional[float] = None,
        gardner_zeta: Optional[float] = None,
        pump_pressure_mmhg: Optional[float] = None,
        pump_occlusion_alarm: bool = False,
        abrupt_map_drop_mmhg: float = 0.0,
        clock_skew_sec: float = 0.0,
    ) -> FaultGateOutput:
        """Compute decoupled arterial sensing gate G_art(t) and infusion-line gate G_line(t)."""
        abp = np.asarray(abp_125hz, dtype=np.float64)
        scores: Dict[str, float] = {}

        # 1. Electrocautery high-frequency energy spike (>20 Hz ratio)
        if abp.size >= 64:
            if _HAS_SCIPY:
                freqs, psd = _sp_signal.welch(abp - np.mean(abp), fs=self.target_hz, nperseg=min(256, abp.size))
            else:
                win_sig = (abp - np.mean(abp)) * np.hanning(abp.size)
                freqs = np.fft.rfftfreq(abp.size, d=1.0 / self.target_hz)
                psd = np.abs(np.fft.rfft(win_sig)) ** 2
            total_p = float(np.sum(psd) + 1e-9)
            hf_ratio = float(np.sum(psd[freqs > 20.0]) / total_p)
            scores["electrocautery"] = float(np.clip(hf_ratio / 0.35, 0.0, 1.0))
        else:
            scores["electrocautery"] = 0.0

        # 2. 500 ms fast-flush square-wave saturation (>220 mmHg plateau)
        flush_samples = int(0.5 * self.target_hz)
        high_mask = abp > 220.0
        max_run = 0
        run = 0
        for flag in high_mask:
            run = run + 1 if flag else 0
            if run > max_run:
                max_run = run
        scores["fast_flush"] = float(np.clip(max_run / max(1, flush_samples), 0.0, 1.0))

        # 3. Gardner flush-test dynamic-response distortion (f_n < 12 Hz, zeta > 1.0 or < 0.2)
        gardner_score = 0.0
        if gardner_fn_hz is not None and gardner_fn_hz < self.gardner_fn_min_hz:
            gardner_score = max(gardner_score, float(np.clip((self.gardner_fn_min_hz - gardner_fn_hz) / 5.0, 0.0, 1.0)))
        if gardner_zeta is not None:
            if gardner_zeta > self.gardner_zeta_over:
                gardner_score = max(gardner_score, float(np.clip((gardner_zeta - self.gardner_zeta_over) / 0.5, 0.0, 1.0)))
            elif gardner_zeta < self.gardner_zeta_under:
                gardner_score = max(gardner_score, float(np.clip((self.gardner_zeta_under - gardner_zeta) / 0.15, 0.0, 1.0)))
        scores["gardner_distortion"] = gardner_score

        # 4. Passive catheter occlusion / overdamping morphology
        abp_map = float(np.mean(abp)) if abp.size > 0 else 75.0
        pulse_pressure = float(np.percentile(abp, 95) - np.percentile(abp, 5)) if abp.size > 10 else 40.0
        dpdt_max = float(np.max(np.diff(abp)) * self.target_hz) if abp.size > 4 else 600.0
        occ_score = 0.0
        if pulse_pressure < 14.0 or dpdt_max < 150.0:
            occ_score = max(occ_score, float(np.clip((18.0 - pulse_pressure) / 14.0, 0.0, 1.0)))
        if nibp_map_mmhg is not None and abs(abp_map - nibp_map_mmhg) > 15.0:
            div_score = float(np.clip((abs(abp_map - nibp_map_mmhg) - 12.0) / 15.0, 0.0, 1.0))
            occ_score = max(occ_score, div_score)
        scores["catheter_occlusion_damping"] = occ_score

        # 5. Transducer slip (abrupt DC offset with unchanged pulse amplitude)
        scores["transducer_slip"] = (
            float(np.clip((abs(abp_map - nibp_map_mmhg) - 18.0) / 12.0, 0.0, 1.0))
            if (nibp_map_mmhg is not None and pulse_pressure >= 22.0)
            else 0.0
        )

        # 6. Clock drift (>5 s skew)
        scores["clock_drift"] = float(np.clip((abs(clock_skew_sec) - 5.0) / 10.0, 0.0, 1.0))

        # Combine into G_art(t) in [0, 1] (noisy-OR over independent arterial fault detectors)
        g_art = float(1.0 - np.prod([1.0 - s for s in scores.values()]))
        g_art = float(np.clip(g_art, 0.0, 1.0))

        # Infusion-delivery gate G_line(t): fires only when arterial line itself is valid (G_art < theta_art)
        g_line = 0.0
        if g_art < self.theta_art:
            zero_pressure = pump_pressure_mmhg is not None and pump_pressure_mmhg <= 1.0
            if (zero_pressure or pump_occlusion_alarm) and abrupt_map_drop_mmhg >= 8.0:
                g_line = float(np.clip(0.75 + 0.015 * (abrupt_map_drop_mmhg - 8.0), 0.75, 0.99))
            elif zero_pressure or pump_occlusion_alarm:
                g_line = 0.55

        pat_coh = (
            self.compute_pat_coherence(ecg_125hz, abp, ppg_125hz)
            if ecg_125hz is not None
            else 1.0
        )

        return FaultGateOutput(
            g_art=g_art,
            g_line=g_line,
            suppress_etiology_alerts=(g_art >= self.theta_art),
            raise_catheter_prompt=(g_art >= self.theta_art),
            raise_line_alert=(g_line >= self.theta_line),
            preserve_true_map=(g_line >= self.theta_line and g_art < self.theta_art),
            clock_skew_sec=clock_skew_sec,
            pat_coherence=pat_coh,
            component_scores=scores,
        )
