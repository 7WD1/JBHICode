"""Algorithm 1: PhysioCausal-MAS Online 1 Hz Inference and Active Probe Loop.

Implements Main Text Algorithm 1 verbatim, uniting Layers 0-3 into the single-GPU
real-time execution contract D_t = (S^(A)_{alpha_m}, {S^(B)_{alpha,c}}, G^sub_t, CF_t, (R_t, a*_t)).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from physiocausal_mas.layer0_sensing.alignment_and_gates import FaultGateOutput, SignalAlignerAndFaultGates
from physiocausal_mas.layer0_sensing.landmarks_and_sqi import LandmarkExtractor, LandmarkTable, SQIVector
from physiocausal_mas.layer0_sensing.system1_and_sentinels import CrisisSentinelSuite, System1HysteresisHead, System1Output
from physiocausal_mas.layer1_context_agents.context_compiler import CompiledContextGraph, TripleGuardrailContextCompiler
from physiocausal_mas.layer1_context_agents.multi_lora_heads import OpinionTuple
from physiocausal_mas.layer2_causal_physics.lag_and_discounting import (
    DiscountedOpinion,
    PathEvidence,
    asymmetric_discount_opinion,
    compute_dual_branch_lag_gate,
    compute_soft_ppv_gate,
)
from physiocausal_mas.layer2_causal_physics.neff_fusion_and_bounds import (
    EndotypeFusionResult,
    fuse_mechanisms_and_propagate,
)
from physiocausal_mas.layer2_causal_physics.ukf_ode import (
    CounterfactualRollout,
    FourStateUKFODE,
    UKFControls,
    UKFState,
)
from physiocausal_mas.layer3_conformal_probing.dual_track_conformal import (
    TrackABand,
    TrackADelayedACI,
    TrackBLabelFreeWeightedCP,
    TrackBResult,
)
from physiocausal_mas.layer3_conformal_probing.eig_probing import (
    PatientContraindications,
    ProbeDecision,
    ThreeTierSafeEIGProber,
)
from physiocausal_mas.layer3_conformal_probing.safety_card_verifier import (
    BedsideSafetyCard,
    SymbolicSafetyCardVerifier,
)
from physiocausal_mas.ontology import AGENT_IDS, AGENT_VIEWS, LATENT_MECHANISMS


@dataclass
class TickInput:
    timestamp_sec: float
    abp_125hz: np.ndarray
    ecg_125hz: Optional[np.ndarray] = None
    ppg_125hz: Optional[np.ndarray] = None
    trends: Dict[str, float] = field(default_factory=dict)
    abg: Dict[str, float] = field(default_factory=dict)
    sqi: SQIVector = field(default_factory=SQIVector)
    map_base_mmhg: float = 82.0
    map_prev_30s_mmhg: float = 80.0
    map_slope_mmhg_per_min: float = 0.0
    map_drift_30s_mmhg: float = 2.0
    nibp_map_mmhg: Optional[float] = None
    gardner_fn_hz: Optional[float] = None
    gardner_zeta: Optional[float] = None
    pump_pressure_mmhg: Optional[float] = None
    pump_occlusion_alarm: bool = False
    abrupt_map_drop_mmhg: float = 0.0
    clock_skew_sec: float = 0.0
    phase: str = "maintenance"
    clinical_events: Dict[str, bool] = field(default_factory=dict)
    contraindications: PatientContraindications = field(default_factory=PatientContraindications)
    raw_agent_opinions: Optional[Dict[str, Dict[str, OpinionTuple]]] = None
    t_onset_perf_drop_sec: Optional[float] = None
    t_onset_bis_drop_sec: Optional[float] = None
    delta_ce_anes: Optional[float] = 0.0
    delta_etaa: Optional[float] = 0.0
    sustained_deep_sec: float = 0.0


@dataclass
class TickOutput:
    timestamp_sec: float
    status: str                                    # "G_ART_SUPPRESSED" | "G_LINE_ALERT" | "IDLE" | "DIAGNOSED"
    fault_gate: FaultGateOutput
    track_a_band: Optional[TrackABand] = None
    system1: Optional[System1Output] = None
    fusion: Optional[EndotypeFusionResult] = None
    ukf_state: Optional[UKFState] = None
    eps_res: float = 0.0
    track_b: Optional[TrackBResult] = None
    probe: Optional[ProbeDecision] = None
    safety_card: Optional[BedsideSafetyCard] = None
    async_refutation_launched: bool = False


class PhysioCausalMASPipeline:
    """Exact end-to-end execution of Algorithm 1 across Layers 0-3."""

    def __init__(
        self,
        context_graph: Optional[CompiledContextGraph] = None,
        corr_by_mech: Optional[Dict[str, np.ndarray]] = None,
        track_a: Optional[TrackADelayedACI] = None,
        track_b: Optional[TrackBLabelFreeWeightedCP] = None,
        ukf_ode: Optional[FourStateUKFODE] = None,
        tau_res: float = 0.28,
        gamma_conf: float = 0.25,
        lag_mode: str = "dual_branch",
        asymmetric_discounting: bool = True,
        adaptive_neff: bool = True,
    ) -> None:
        self.compiler = TripleGuardrailContextCompiler()
        self.context = context_graph or self.compiler.compile(ehr_spans={}, clinician_signoff_approved=True)
        self.aligner = SignalAlignerAndFaultGates()
        self.landmarks_ext = LandmarkExtractor()
        self.system1 = System1HysteresisHead()
        self.sentinels = CrisisSentinelSuite(tau_res=tau_res)
        self.ukf = ukf_ode or FourStateUKFODE()
        self.track_a = track_a or TrackADelayedACI()
        self.track_b = track_b or TrackBLabelFreeWeightedCP()
        self.prober = ThreeTierSafeEIGProber()
        self.verifier = SymbolicSafetyCardVerifier()
        self.corr_by_mech = corr_by_mech or {}
        self.tau_res = tau_res
        self.gamma_conf = gamma_conf
        self.lag_mode = lag_mode
        self.asymmetric_discounting = asymmetric_discounting
        self.adaptive_neff = adaptive_neff
        self._prev_p_ra = self.ukf.p_ra_0

    def _default_opinions_from_landmarks(self, lm: LandmarkTable) -> Dict[str, Dict[str, OpinionTuple]]:
        """Physics-calibrated fallback opinions when 7B-NF4 GPU weights are not loaded."""
        from physiocausal_mas.layer1_context_agents.multi_lora_heads import bounded_evidence_to_opinion

        map_v = float(lm.get("MAP", 75.0)) if lm.is_present("MAP") else 75.0
        ppv = float(lm.get("PPV", 8.0)) if lm.is_present("PPV") else 8.0
        hr = float(lm.get("HR", 75.0)) if lm.is_present("HR") else 75.0
        bis = float(lm.get("BIS", 48.0)) if lm.is_present("BIS") else 48.0
        etco2 = float(lm.get("EtCO2", 35.0)) if lm.is_present("EtCO2") else 35.0
        p_plat = float(lm.get("P_plat", 16.0)) if lm.is_present("P_plat") else 16.0

        raw_pos = {
            "Preload_down": 0.4 * max(0.0, ppv - 11.0) + 0.25 * max(0.0, 33.0 - etco2),
            "SVR_down": 0.12 * max(0.0, 70.0 - map_v) - 0.15 * max(0.0, ppv - 12.0),
            "AnesDepth_up": 0.18 * max(0.0, 42.0 - bis),
            "Contractility_down": 0.10 * max(0.0, 68.0 - map_v),
            "DiastFill_down": 2.0 if self.context.s_ino == -1 else 0.1,
            "Pit_up": 0.25 * max(0.0, p_plat - 22.0),
            "PVR_RV_up": 0.30 * max(0.0, 31.0 - etco2) if p_plat > 22.0 else 0.1,
            "HR_down": 0.22 * max(0.0, 52.0 - hr),
            "HR_up_Arrhy": 0.18 * max(0.0, hr - 115.0),
        }
        out: Dict[str, Dict[str, OpinionTuple]] = {}
        for aid in AGENT_IDS:
            out[aid] = {}
            for mech in LATENT_MECHANISMS:
                in_view = mech in AGENT_VIEWS[aid]
                pos = raw_pos[mech]
                neg = max(0.0, 1.5 - pos)
                out[aid][mech] = bounded_evidence_to_opinion(pos, neg, e_cap=10.0, active=in_view)
        return out

    def step_1hz(self, tick: TickInput) -> TickOutput:
        """Execute a single 1 Hz tick following Algorithm 1 Lines 2-14."""
        # Line 2: Score G_art(t), G_line(t)
        fg = self.aligner.score_fault_gates(
            abp_125hz=tick.abp_125hz,
            ecg_125hz=tick.ecg_125hz,
            ppg_125hz=tick.ppg_125hz,
            nibp_map_mmhg=tick.nibp_map_mmhg,
            gardner_fn_hz=tick.gardner_fn_hz,
            gardner_zeta=tick.gardner_zeta,
            pump_pressure_mmhg=tick.pump_pressure_mmhg,
            pump_occlusion_alarm=tick.pump_occlusion_alarm,
            abrupt_map_drop_mmhg=tick.abrupt_map_drop_mmhg,
            clock_skew_sec=tick.clock_skew_sec,
        )

        # Line 3: If G_art >= theta_art -> suppress etiology alerts, render L2 catheter prompt
        if fg.suppress_etiology_alerts:
            track_a_band = None
            if int(tick.timestamp_sec) % 60 == 0:
                track_a_band = self.track_a.step_epoch(
                    map_forecast_mmhg=float(np.mean(tick.abp_125hz)), g_art_suppressed=True
                )
            return TickOutput(
                timestamp_sec=tick.timestamp_sec,
                status="G_ART_SUPPRESSED",
                fault_gate=fg,
                track_a_band=track_a_band,
            )

        # Line 6: Extract deterministic landmarks T_t and SQI q_t
        lm = self.landmarks_ext.extract(
            timestamp_sec=tick.timestamp_sec,
            map_base_mmhg=tick.map_base_mmhg,
            abp_125hz=tick.abp_125hz,
            ecg_125hz=tick.ecg_125hz,
            ppg_125hz=tick.ppg_125hz,
            trends=tick.trends,
            abg=tick.abg,
            sqi=tick.sqi,
        )
        map_now = float(lm.get("MAP", 75.0)) if lm.is_present("MAP") else 75.0
        hr_now = float(lm.get("HR", 75.0)) if lm.is_present("HR") else 75.0
        etco2_now = float(lm.get("EtCO2", 35.0)) if lm.is_present("EtCO2") else 35.0
        nee_now = float(lm.get("NEE", 0.0)) if lm.is_present("NEE") else 0.0

        # Line 4: Track A delayed ACI every 60 s valid epoch (independent of System-1)
        sys1 = self.system1.step(lm, map_slope_mmhg_per_min=tick.map_slope_mmhg_per_min)
        track_a_band = None
        if int(tick.timestamp_sec) % 60 == 0:
            track_a_band = self.track_a.step_epoch(
                map_forecast_mmhg=sys1.map_forecasts_mmhg[3],
                realized_map_mmhg=map_now,
                g_art_suppressed=False,
            )

        # Line 5: If G_line >= theta_line -> preserve true MAP, emit L1/L2 line alert
        if fg.raise_line_alert:
            return TickOutput(
                timestamp_sec=tick.timestamp_sec,
                status="G_LINE_ALERT",
                fault_gate=fg,
                track_a_band=track_a_band,
                system1=sys1,
            )

        # Line 6-8: Evaluate crisis sentinels and hysteresis wake gate
        crisis_scores = self.sentinels.evaluate(
            landmarks=lm,
            events=tick.clinical_events,
            map_drop_60s_mmhg=max(0.0, tick.map_prev_30s_mmhg - map_now),
        )
        active_crises = self.sentinels.active_alerts(crisis_scores)
        sys1.crisis_scores = crisis_scores
        sys1.active_crises = active_crises

        if (not sys1.sys1_active) and (not active_crises) and (not sys1.occult_shock_triggered):
            return TickOutput(
                timestamp_sec=tick.timestamp_sec,
                status="IDLE",
                fault_gate=fg,
                track_a_band=track_a_band,
                system1=sys1,
            )

        # Line 9: Batched 7B-NF4 Multi-LoRA zero-decode opinions in Delta_2(u_min)
        raw_ops = tick.raw_agent_opinions or self._default_opinions_from_landmarks(lm)

        # Line 10: Dual-branch phi_lag, soft psi_PPV, asymmetric discounting, Adaptive-N_eff & V_lat -> C
        phi_lag = compute_dual_branch_lag_gate(
            map_mmhg=map_now,
            map_rel_drop=lm.get_float("delta_MAP_rel", 0.0),
            t_onset_perf_drop_sec=tick.t_onset_perf_drop_sec,
            t_onset_bis_drop_sec=tick.t_onset_bis_drop_sec,
            delta_ce_anes=tick.delta_ce_anes,
            delta_etaa=tick.delta_etaa,
            sustained_deep_sec=tick.sustained_deep_sec,
            mac=lm.get_float("MAC", 0.8),
            bis=lm.get_float("BIS", 48.0),
            emg_db=lm.get_float("EMG", 30.0),
            mode=self.lag_mode,
        )
        psi_ppv = compute_soft_ppv_gate(
            is_sinus_rhythm=not tick.clinical_events.get("arrhythmia", False),
            is_mechanical_vent=not tick.contraindications.spontaneous_or_lma,
            vt_ml_per_kg_pbw=lm.get_float("V_T", 7.5),
            c_dyn=lm.get_float("C_dyn", 45.0),
            hr_rr_ratio=lm.get_float("HR_RR_ratio", 5.0),
            is_pneumoperitoneum=lm.get_float("P_insuff", 0.0) > 1.0,
            is_chronic_rv_dysfunction=("PPV_RV" in self.context.gated_sensors),
            is_open_chest=tick.clinical_events.get("open_chest", False),
        )

        sqi_dict = tick.sqi.as_dict()
        disc_by_mech: Dict[str, Dict[str, DiscountedOpinion]] = {m: {} for m in LATENT_MECHANISMS}
        for aid in AGENT_IDS:
            for mech in AGENT_VIEWS[aid]:
                paths = [
                    PathEvidence(
                        path_id=f"{aid}_{mech}",
                        signed_z=1.0,
                        psi=psi_ppv if mech == "Preload_down" else 1.0,
                        phi_lag=phi_lag if mech == "AnesDepth_up" else 1.0,
                    )
                ]
                disc_by_mech[mech][aid] = asymmetric_discount_opinion(
                    opinion=raw_ops[aid][mech],
                    paths=paths,
                    sqi_dict=sqi_dict,
                    agent_id=aid,
                    g_art=fg.g_art,
                    asymmetric_enabled=self.asymmetric_discounting,
                )

        fusion = fuse_mechanisms_and_propagate(
            discounted_by_mech=disc_by_mech,
            corr_by_mech=self.corr_by_mech,
            base_rates=self.context.priors,
            adaptive_neff_enabled=self.adaptive_neff,
        )

        # Line 11: 4-state UKF-ODE update, back-pressure conservation eps_res, and 180 s Pearl do(.)
        p_ra_now = self.ukf.estimate_p_ra(
            cvp_mmhg=lm.get("CVP") if lm.is_present("CVP") else None,
            peep_cmh2o=lm.get_float("PEEP", 5.0),
            p_plat_cmh2o=lm.get_float("P_plat", 16.0),
            p_insuff_mmhg=lm.get_float("P_insuff", 0.0),
        )
        z_obs = np.array(
            [
                float(np.clip(1.0 - 0.02 * max(0.0, lm.get_float("PPV", 8.0) - 8.0), 0.3, 1.4)),
                float(np.clip(lm.get_float("tau_WK", 1.2) / 1.2, 0.3, 1.6)),
                float(np.clip(lm.get_float("dPdt_max", 800.0) / 800.0, 0.3, 1.6)),
                float(np.clip(lm.get_float("P_plat", 16.0) / 32.0, 0.1, 2.0)),
            ],
            dtype=np.float64,
        )
        ukf_state = self.ukf.ukf_update(
            z_obs=z_obs,
            ctrl=UKFControls(),
            hr_bpm=hr_now,
            p_ra_mmhg=p_ra_now,
            s_ino=self.context.s_ino,
            s_after=self.context.s_after,
            g_abg=self.context.abg_vasopressor_gain,
        )
        eps_res = self.ukf.conservation_residual(
            map_now=map_now,
            map_prev_30s=tick.map_prev_30s_mmhg,
            p_ra_now=p_ra_now,
            p_ra_prev_30s=self._prev_p_ra,
            p_endotypes=fusion.p_decision,
            hr_bpm=hr_now,
            s_ino=self.context.s_ino,
            s_after=self.context.s_after,
        )
        self._prev_p_ra = p_ra_now

        cfs: Dict[str, CounterfactualRollout] = {
            "no_action": self.ukf.counterfactual_rollout(
                "no_action", UKFControls(), hr_now, p_ra_now, self.context.s_ino, self.context.s_after, g_abg=self.context.abg_vasopressor_gain
            ),
            "do_fluid": self.ukf.counterfactual_rollout(
                "do_fluid", UKFControls(u_fluid=0.0025), hr_now, p_ra_now, self.context.s_ino, self.context.s_after, g_abg=self.context.abg_vasopressor_gain
            ),
            "do_norepi": self.ukf.counterfactual_rollout(
                "do_norepi", UKFControls(u_nee=0.008), hr_now, p_ra_now, self.context.s_ino, self.context.s_after, g_abg=self.context.abg_vasopressor_gain
            ),
        }

        # Line 12: Online Track B conformal gating + 3-tier EIG active probing
        phase_code = {"induction": 0.0, "maintenance": 1.0, "emergence": 2.0}.get(tick.phase, 1.0)
        u_cov = np.array([map_now, hr_now, etco2_now, nee_now, tick.sqi.mean(), phase_code], dtype=np.float64)
        sqi_bin = "high" if tick.sqi.mean() >= 0.6 else "low"
        track_b_res = self.track_b.predict_sets(
            u_test=u_cov,
            p_end_test=fusion.p_decision,
            u_end_test=fusion.u_end,
            map_drift_30s=tick.map_drift_30s_mmhg,
            phase=tick.phase,
            sqi_bin=sqi_bin,
        )
        probe_dec = self.prober.select_probe(
            unresolved=track_b_res.unresolved_set,
            p_endotypes=fusion.p_decision,
            map_mmhg=map_now,
            active_crises=active_crises,
            contraindications=tick.contraindications,
        )

        # Line 14: Non-blocking asynchronous L3 refutation trigger (leaves p_c invariant!)
        launch_refutation = (abs(eps_res) > self.tau_res) or (fusion.max_polarized_conflict > self.gamma_conf)
        ref_note = (
            f"Async L3 check: |eps_res|={abs(eps_res):.2f}, C_pol={fusion.max_polarized_conflict:.2f}; p_c invariant."
            if launch_refutation
            else None
        )

        # Line 13: Verify V(R_t, T_t) = 1 and deliver 5 s safety card
        card = self.verifier.render_verified_card(
            landmarks=lm,
            p_decision=fusion.p_decision,
            conformal_sets=track_b_res.sets_by_endotype,
            active_crises=active_crises,
            probe_decision=probe_dec,
            forward_subgraph=fusion.forward_subgraph,
            counterfactuals=cfs,
            async_refutation_note=ref_note,
        )

        return TickOutput(
            timestamp_sec=tick.timestamp_sec,
            status="DIAGNOSED",
            fault_gate=fg,
            track_a_band=track_a_band,
            system1=sys1,
            fusion=fusion,
            ukf_state=ukf_state,
            eps_res=eps_res,
            track_b=track_b_res,
            probe=probe_dec,
            safety_card=card,
            async_refutation_launched=launch_refutation,
        )
