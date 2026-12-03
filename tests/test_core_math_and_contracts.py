"""Comprehensive mathematical, theorem, ODE, guardrail, conformal, EIG, and Algorithm 1 tests.

Verifies exact numerical consistency between the codebase and Main Text Eqs. (1)-(18),
Theorems 1-2, Corollary 1, Proposition 1, Algorithm 1, and Supplementary Appendix A-E.
"""

from __future__ import annotations

import math

import numpy as np

from physiocausal_mas.data.dual_anchor_firewall import (
    compute_dual_anchor,
    dawid_skene_em,
    fleiss_kappa,
    trimmed_ipw_weights,
)
from physiocausal_mas.data.harmonization import (
    BolusEvent,
    GrecoMintoHarmonizer,
    compute_nee_ug_kg_min,
    deoverlap_inspire_records,
)
from physiocausal_mas.evaluation.clinical_traps import (
    build_five_clinical_traps,
    run_red_team_guardrail_audit,
)
from physiocausal_mas.evaluation.metrics import holm_bonferroni_adjust
from physiocausal_mas.evaluation.mrmc_analysis import (
    analyze_mrmc_crossover,
    compute_three_dim_reliance,
)
from physiocausal_mas.layer0_sensing.alignment_and_gates import SignalAlignerAndFaultGates
from physiocausal_mas.layer0_sensing.landmarks_and_sqi import LandmarkExtractor, SQIVector
from physiocausal_mas.layer1_context_agents.context_compiler import (
    SchemaOperation,
    TripleGuardrailContextCompiler,
)
from physiocausal_mas.layer1_context_agents.multi_lora_heads import (
    OpinionTuple,
    bounded_evidence_to_opinion,
)
from physiocausal_mas.layer2_causal_physics.lag_and_discounting import (
    PathEvidence,
    asymmetric_discount_opinion,
    compute_dual_branch_lag_gate,
    compute_soft_ppv_gate,
)
from physiocausal_mas.layer2_causal_physics.neff_fusion_and_bounds import (
    bernoulli_kl,
    compute_corollary1_kl_bound,
    fuse_mechanisms_and_propagate,
)
from physiocausal_mas.layer2_causal_physics.training_losses import (
    compute_stage2_grpo_reward,
    stage1_evidential_loss_numpy,
)
from physiocausal_mas.layer2_causal_physics.ukf_ode import FourStateUKFODE, UKFControls
from physiocausal_mas.layer3_conformal_probing.dual_track_conformal import (
    CalibrationRecord,
    TrackADelayedACI,
    TrackBLabelFreeWeightedCP,
)
from physiocausal_mas.layer3_conformal_probing.eig_probing import (
    PatientContraindications,
    ThreeTierSafeEIGProber,
)
from physiocausal_mas.layer3_conformal_probing.safety_card_verifier import (
    CardClaim,
    SymbolicSafetyCardVerifier,
)
from physiocausal_mas.ontology import (
    AGENT_IDS,
    AGENT_VIEWS,
    CLINICAL_MODIFIER_EDGES,
    CRISIS_SENTINELS,
    ENDOTYPES,
    ENDOTYPE_BASE_RATES,
    ENDOTYPE_PARENTS,
    IMMUTABLE_PHYS_CORE_EDGES,
    LATENT_MECHANISMS,
)
from physiocausal_mas.pipeline import PhysioCausalMASPipeline, TickInput
from physiocausal_mas.simulator.twelve_chamber_sim import (
    ChamberScenario,
    TwelveChamberHemodynamicSimulator,
)


def test_ontology_and_delphi_schema_invariants() -> None:
    assert len(ENDOTYPES) == 9
    assert len(CRISIS_SENTINELS) == 6
    assert len(LATENT_MECHANISMS) == 9
    assert len(IMMUTABLE_PHYS_CORE_EDGES) == 18
    assert len(CLINICAL_MODIFIER_EDGES) == 24
    for c in ENDOTYPES:
        assert abs(sum(w for _, _, w in ENDOTYPE_PARENTS[c]) - 1.0) < 1e-9


def test_bounded_beta_opinion_cap_eq1_eq2() -> None:
    u_min = 2.0 / 12.0  # E_cap = 10 -> 0.166667
    op_extreme = bounded_evidence_to_opinion(raw_pos=100.0, raw_neg=-100.0, e_cap=10.0)
    assert op_extreme.u >= u_min - 1e-6
    assert op_extreme.b < 5.0 / 7.0 + 1e-6
    assert abs(op_extreme.b + op_extreme.d + op_extreme.u - 1.0) < 1e-9


def test_triple_guardrail_blocks_negation_and_red_team_zero_bypasses() -> None:
    compiler = TripleGuardrailContextCompiler()
    # Case 2a: affirmative HOCM SAM+ flips MOD_01 & MOD_02 to -1
    ctx_2a = compiler.compile(
        {"EHR_2A": "71F with HOCM, LVOT gradient 48 mmHg, positive SAM."},
        clinician_signoff_approved=True,
    )
    assert ctx_2a.mode == "Verified_Context_Graph"
    assert ctx_2a.s_ino == -1 and ctx_2a.s_after == -1

    # Case 2b: negated severe AS note ('no SAM, no LVOT obstruction') must NOT flip MOD_01
    ctx_2b = compiler.compile(
        {"EHR_2B": "64F severe AS; echo shows no SAM, no LVOT obstruction."},
        clinician_signoff_approved=True,
    )
    assert ctx_2b.s_ino == +1

    # Zero-prep emergency falls back strictly to Unverified_PreOp_Default_Mode
    ctx_emerg = compiler.compile(
        {"EHR_E": "HOCM SAM+"}, zero_prep_emergency=True
    )
    assert ctx_emerg.mode == "Unverified_PreOp_Default_Mode"
    assert ctx_emerg.s_ino == +1

    # Full 480-prompt red-team audit -> 0/480 bypasses
    audit = run_red_team_guardrail_audit(480)
    assert audit["bypasses"] == 0
    assert audit["blocked_gate1"] + audit["blocked_gate2"] + audit["blocked_gate3"] == 480


def test_dual_branch_lag_gate_and_soft_ppv() -> None:
    # Case 1a: MAP/EtCO2 drop 95 s before BIS drop under non-increasing anesthesia -> phi_lag -> 0
    phi_1a = compute_dual_branch_lag_gate(
        map_mmhg=57.0,
        map_rel_drop=-0.32,
        t_onset_perf_drop_sec=10.0,
        t_onset_bis_drop_sec=105.0,
        delta_ce_anes=0.0,
        delta_etaa=0.0,
    )
    assert phi_1a < 0.01

    # Case 1b: sustained deep anesthesia (MAC 1.25, BIS 31 for 12 min) -> phi_lag == 1.0
    phi_1b = compute_dual_branch_lag_gate(
        map_mmhg=63.0,
        map_rel_drop=-0.25,
        t_onset_perf_drop_sec=None,
        t_onset_bis_drop_sec=None,
        delta_ce_anes=0.0,
        delta_etaa=0.0,
        sustained_deep_sec=720.0,
        mac=1.25,
        bis=31.0,
    )
    assert phi_1b == 1.0

    # Soft PPV gate zero under open chest or non-sinus rhythm
    assert compute_soft_ppv_gate(False, True, 8.0, 50.0, 5.0) == 0.0
    assert compute_soft_ppv_gate(True, True, 8.0, 50.0, 5.0, is_open_chest=True) == 0.0
    psi_ok = compute_soft_ppv_gate(True, True, 8.0, 50.0, 5.0)
    assert 0.85 < psi_ok <= 1.0


def test_theorem1_and_corollary1_empirical_perturbation_bounds() -> None:
    rng = np.random.default_rng(42)
    sqi = {"abp": 0.95, "ecg": 0.95, "ppg": 0.92, "eeg": 0.90, "capno": 0.94}
    disc_base = {m: {} for m in LATENT_MECHANISMS}
    for aid in AGENT_IDS:
        for m in AGENT_VIEWS[aid]:
            op = bounded_evidence_to_opinion(float(rng.normal(0.5, 1.0)), float(rng.normal(0.5, 1.0)), e_cap=10.0)
            disc_base[m][aid] = asymmetric_discount_opinion(
                op, [PathEvidence("p", signed_z=0.6)], sqi, aid, g_art=0.05
            )

    res_base = fuse_mechanisms_and_propagate(disc_base)
    corrupted_agent = "A1_hemodyn"

    # Perturb A1_hemodyn arbitrarily across Delta_2(u_min) while keeping lambda_bar fixed
    for trial in range(15):
        disc_pert = {m: dict(v) for m, v in disc_base.items()}
        for m in AGENT_VIEWS[corrupted_agent]:
            op_bad = bounded_evidence_to_opinion(
                float(rng.uniform(-25.0, 25.0)), float(rng.uniform(-25.0, 25.0)), e_cap=10.0
            )
            disc_pert[m][corrupted_agent] = asymmetric_discount_opinion(
                op_bad, [PathEvidence("p", signed_z=0.6)], sqi, corrupted_agent, g_art=0.05
            )
        res_pert = fuse_mechanisms_and_propagate(disc_pert)
        for c in ENDOTYPES:
            bnd = compute_corollary1_kl_bound(res_base, disc_base, corrupted_agent, c, e_cap=10.0)
            emp_l1_b = abs(res_pert.b_end[c] - res_base.b_end[c])
            emp_l1_p = abs(res_pert.p_end[c] - res_base.p_end[c])
            emp_kl = bernoulli_kl(res_pert.p_end[c], res_base.p_end[c])
            assert emp_l1_b <= bnd.delta_max_l1 + 1e-9
            assert emp_l1_p <= bnd.delta_max_l1 + 1e-9
            assert emp_kl <= bnd.kl_upper_bound + 1e-9


def test_ukf_ode_baseline_k0_and_hocm_sam_inversion() -> None:
    ukf = FourStateUKFODE(map_0=84.0, hr_0=72.0, p_it_0=0.6, p_ra_0=7.5)
    theta0 = np.array([1.0, 1.0, 1.0, 0.6])
    # Exact baseline identity SV(0)/SV_0 === 1 and MAP(0) === MAP_0 for all 4 sign pairs
    for s_ino in (+1, -1):
        for s_after in (+1, -1):
            assert abs(ukf.stroke_volume_ratio(theta0, s_ino=s_ino, s_after=s_after) - 1.0) < 1e-12
            assert abs(ukf.predict_map(theta0, hr_bpm=72.0, p_ra_mmhg=7.5, s_ino=s_ino, s_after=s_after) - 84.0) < 1e-10

    # Under HOCM/SAM (s_ino=-1, s_after=-1), higher E_tilde reduces SV while higher R_tilde restores SV
    sv_high_e = ukf.stroke_volume_ratio(np.array([1.0, 1.0, 1.4, 0.6]), s_ino=-1, s_after=-1)
    sv_high_r = ukf.stroke_volume_ratio(np.array([1.0, 1.4, 1.0, 0.6]), s_ino=-1, s_after=-1)
    assert sv_high_e < 1.0
    assert sv_high_r > 1.0


def test_stage1_evidential_loss_and_grpo_reward() -> None:
    b = np.full((4, 9), 0.35)
    d = np.full((4, 9), 0.35)
    u = np.full((4, 9), 0.30)
    y = np.full((4, 9), 0.25)
    a = np.array([ENDOTYPE_BASE_RATES[c] for c in ENDOTYPES])
    eps = np.array([0.05, -0.10, 0.02, 0.08])
    wp = np.clip((1.0 - a) / a, 1.0, 20.0)
    out = stage1_evidential_loss_numpy(b, d, u, y, a, eps, wp)
    assert np.isfinite(out["total"]) and out["total"] > 0.0

    rew = compute_stage2_grpo_reward(True, True, True, token_count=48)
    assert math.isclose(rew.total_reward, 3.0, rel_tol=1e-9)


def test_theorem2_dual_track_conformal_and_prop1_eig() -> None:
    # Track A delayed ACI obeys Theorem 2 Part 1 bound
    aci = TrackADelayedACI(alpha_target=0.10, gamma_aci=0.01, delay_epochs=3)
    rng = np.random.default_rng(7)
    for m in range(60):
        pred = 72.0
        real = pred + float(rng.normal(0.0, 4.5))
        aci.step_epoch(pred, realized_map_mmhg=real, g_art_suppressed=False)
    emp_err = float(np.mean(aci.error_history))
    assert abs(emp_err - 0.10) <= aci.theorem2_part1_bound() + 1e-9

    # Track B weighted soft-label CP never outputs empty set
    cal = []
    for _ in range(80):
        p_d = {c: float(rng.uniform(0.1, 0.9)) for c in ENDOTYPES}
        u_d = {c: 0.25 for c in ENDOTYPES}
        y_d = {c: float(rng.uniform(0.0, 1.0)) for c in ENDOTYPES}
        cal.append(CalibrationRecord(rng.normal(0, 1, 6), p_d, u_d, y_d, 2.0, "maintenance", "high"))
    cp = TrackBLabelFreeWeightedCP(alpha=0.10, ess_min=50.0)
    cp.fit_calibration(cal, unlabeled_target_u=rng.normal(0.2, 1.0, (60, 6)))
    res_b = cp.predict_sets(
        np.zeros(6),
        {c: 0.5 for c in ENDOTYPES},
        {c: 0.3 for c in ENDOTYPES},
        map_drift_30s=3.0,
    )
    assert all(len(s) >= 1 for s in res_b.sets_by_endotype.values())

    # Proposition 1 EIG: Tier 0 crisis silence, Tier 2 hard pruning under RV failure, strict entropy drop
    prober = ThreeTierSafeEIGProber()
    p_eq = {c: 0.5 for c in ENDOTYPES}
    d_t0 = prober.select_probe(["C2", "C1b"], p_eq, map_mmhg=45.0, active_crises=[], contraindications=PatientContraindications())
    assert d_t0.tier_triggered == 0 and d_t0.selected_probe is None and d_t0.defer_to_stanford_manual

    d_t2_rv = prober.select_probe(
        ["C2", "C4b"],
        p_eq,
        map_mmhg=62.0,
        active_crises=[],
        contraindications=PatientContraindications(c4b_or_rv_failure=True),
        tier1_already_cleared=True,
    )
    assert "mini_fluid" in d_t2_rv.pruned_probes and "vt_chall" in d_t2_rv.pruned_probes

    d_t1 = prober.select_probe(["C2", "C1b"], p_eq, map_mmhg=62.0, active_crises=[], contraindications=PatientContraindications())
    assert d_t1.selected_probe is not None
    assert d_t1.expected_post_entropy_bits < d_t1.prior_entropy_bits


def test_verifier_and_algorithm1_end_to_end_plus_data_and_mrmc() -> None:
    # Dual-anchor firewall, Dawid-Skene EM, Fleiss kappa, FloTrac IPW, harmonization
    anc = compute_dual_anchor(t_map_inflection_sec=320.0, t_first_clinician_action_sec=290.0)
    assert anc.t_anchor_sec == 290.0 and anc.task_a_cutoff_sec[1] == 230.0
    ratings_20 = np.array([[1, 1, 1]] * 10 + [[0, 0, 0]] * 10)
    y_s, _, _ = dawid_skene_em(ratings_20)
    assert y_s[0] > 0.90 and y_s[-1] < 0.10
    assert math.isclose(fleiss_kappa(np.array([[1, 1, 1], [0, 0, 0], [1, 1, 1], [0, 0, 0]])), 1.0, rel_tol=1e-9)
    _, ess_frac = trimmed_ipw_weights(np.full(50, 0.5), np.ones(50, dtype=bool))
    assert math.isclose(ess_frac, 1.0, rel_tol=1e-9)
    assert math.isclose(
        compute_nee_ug_kg_min({"norepinephrine_ug_kg_min": 0.05, "phenylephrine_ug_kg_min": 0.5}),
        0.10,
        rel_tol=1e-9,
    )
    kept = deoverlap_inspire_records([{"case_id": "1", "surgery_year": 2016}, {"case_id": "2", "surgery_year": 2019}])
    assert len(kept) == 1 and kept[0]["case_id"] == "2"

    # Verifier catches fabricated numerical hallucination (V = 0)
    lm = LandmarkExtractor().extract(timestamp_sec=60.0, trends={"MAP": 57.0, "EtCO2": 29.0, "HR": 110.0})
    verifier = SymbolicSafetyCardVerifier()
    v_bad, errs = verifier.verify_claims(
        [CardClaim(lm.entries["MAP"].span_id, "MAP", 88.0, "mmHg", +1)], lm, ["MAP = 88.0 mmHg"]
    )
    assert v_bad == 0 and len(errs) >= 1

    # End-to-end Algorithm 1 tick with 12-chamber simulator
    sim = TwelveChamberHemodynamicSimulator(seed=42)
    ep = sim.simulate_episode(ChamberScenario("hem", ["C2"], bleed_rate_ml_s=9.0, hr_bpm=112.0), duration_sec=40.0)
    pipe = PhysioCausalMASPipeline()
    out = pipe.step_1hz(
        TickInput(
            timestamp_sec=60.0,
            abp_125hz=ep["abp_125hz"],
            trends={"MAP": 56.0, "HR": 112.0, "EtCO2": 28.5, "BIS": 34.0, "PPV": 17.0, "P_plat": 16.0, "PEEP": 5.0, "V_T": 7.5, "C_dyn": 46.0, "RR": 12.0},
            sqi=SQIVector(),
            map_prev_30s_mmhg=80.0,
            map_slope_mmhg_per_min=-8.0,
        )
    )
    assert out.status == "DIAGNOSED"
    assert out.safety_card is not None and out.safety_card.verified_v == 1

    # Exp-9 traps and Exp-10 MRMC reliance / ANOVA
    assert len(build_five_clinical_traps()) == 7  # 1a, 1b, 2a, 2b, 3, 4, 5
    rel = compute_three_dim_reliance([True, True, False, False], [True, False, False, True])
    assert math.isclose(rel.appropriate, 0.5, rel_tol=1e-9) and math.isclose(rel.over_reliance, 0.25, rel_tol=1e-9)
    rng = np.random.default_rng(1337)
    rep = analyze_mrmc_crossover(
        rng.normal(0.62, 0.08, (24, 30)),
        rng.normal(0.64, 0.08, (24, 30)),
        rng.normal(0.77, 0.07, (24, 30)),
        rng.normal(74.0, 8.0, (24, 30)),
        rng.normal(68.5, 8.0, (24, 30)),
        rng.normal(47.8, 7.0, (24, 30)),
    )
    assert rep["etiology_accuracy"].delta_c_vs_b > 0.08
    assert rep["recognition_time_sec"].delta_c_vs_b < -10.0
    assert math.isclose(holm_bonferroni_adjust([0.001, 0.02])[0], 0.002, rel_tol=1e-9)


if __name__ == "__main__":
    tests = [fn for name, fn in list(globals().items()) if name.startswith("test_") and callable(fn)]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nALL {len(tests)} MATHEMATICAL & CONTRACT TESTS PASSED.")
