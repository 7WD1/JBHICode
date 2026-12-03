#!/usr/bin/env python3
"""Algorithm 1 Online 1 Hz Inference & Multi-OR Latency Profiler CLI (Exp-3)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from physiocausal_mas.layer0_sensing.landmarks_and_sqi import SQIVector
from physiocausal_mas.layer1_context_agents.context_compiler import TripleGuardrailContextCompiler
from physiocausal_mas.pipeline import PhysioCausalMASPipeline, TickInput
from physiocausal_mas.simulator.twelve_chamber_sim import ChamberScenario, TwelveChamberHemodynamicSimulator


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Algorithm 1 Online Inference Demo / Profiler")
    parser.add_argument("--scenario", choices=["hemorrhage_case1a", "hocm_case2a", "arterial_fault_case5"], default="hemorrhage_case1a")
    parser.add_argument("--ticks", type=int, default=10)
    args = parser.parse_args()

    compiler = TripleGuardrailContextCompiler()
    if args.scenario == "hocm_case2a":
        spans = {"EHR_1": "71F with HOCM, resting LVOT gradient 48 mmHg, positive SAM."}
        ctx = compiler.compile(spans, clinician_signoff_approved=True)
        sim_sc = ChamberScenario("case2a", ["C3b"], svr_scale=0.72, hocm_sam=True, hr_bpm=96.0)
    elif args.scenario == "arterial_fault_case5":
        ctx = compiler.compile({}, clinician_signoff_approved=True)
        sim_sc = ChamberScenario("case5", [], svr_scale=1.0, hr_bpm=78.0)
    else:
        ctx = compiler.compile({"EHR_1": "58M open hepatectomy."}, clinician_signoff_approved=True)
        sim_sc = ChamberScenario("case1a", ["C2"], bleed_rate_ml_s=13.5, hr_bpm=112.0)

    sim = TwelveChamberHemodynamicSimulator(seed=42)
    ep = sim.simulate_episode(sim_sc, duration_sec=max(140, args.ticks + 120))
    pipe = PhysioCausalMASPipeline(context_graph=ctx)

    latencies_ms = []
    last_out = None
    for step in range(args.ticks):
        t0 = time.perf_counter()
        abp = ep["abp_125hz"].copy()
        extra = {}
        if args.scenario == "arterial_fault_case5":
            abp = np.full_like(abp, 52.0) + np.sin(np.linspace(0, 20, abp.size)) * 2.0
            extra = {"nibp_map_mmhg": 78.0, "gardner_fn_hz": 8.0, "gardner_zeta": 1.35}
        tick = TickInput(
            timestamp_sec=float(step + 60),
            abp_125hz=abp,
            trends={
                "MAP": float(ep["MAP"][-1]),
                "HR": float(ep["HR"][-1]),
                "EtCO2": float(ep["EtCO2"][-1]),
                "BIS": float(ep["BIS"][-1]),
                "PPV": float(ep["PPV"][-1]),
                "P_plat": 17.0,
                "PEEP": 5.0,
                "V_T": 7.5,
                "C_dyn": 46.0,
                "RR": 12.0,
                "MAC": 0.9,
            },
            sqi=SQIVector(),
            map_prev_30s_mmhg=82.0,
            map_slope_mmhg_per_min=-6.0,
            t_onset_perf_drop_sec=10.0 if args.scenario == "hemorrhage_case1a" else None,
            t_onset_bis_drop_sec=105.0 if args.scenario == "hemorrhage_case1a" else None,
            **extra,
        )
        last_out = pipe.step_1hz(tick)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    summary = {
        "scenario": args.scenario,
        "context_mode": ctx.mode,
        "s_ino": ctx.s_ino,
        "s_after": ctx.s_after,
        "final_status": last_out.status if last_out else None,
        "g_art": round(last_out.fault_gate.g_art, 3) if last_out else None,
        "verified_v": last_out.safety_card.verified_v if (last_out and last_out.safety_card) else None,
        "l1_causes": last_out.safety_card.l1_cause_set if (last_out and last_out.safety_card) else [],
        "probe": last_out.probe.selected_probe if (last_out and last_out.probe) else None,
        "symbolic_core_p50_ms": round(float(np.median(latencies_ms)), 2),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
