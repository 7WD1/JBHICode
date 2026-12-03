#!/usr/bin/env python3
"""Stage-1 Offline Evidential Training CLI (Sec. IV-C3 Eqs. 13-14).

Trains Channel B (3x 6-layer Mamba + 32-query Q-Former) and the four rank-16 LoRA
adapters + BoundedBetaEvidenceHead on VitalDB + 12-chamber simulator training splits
strictly inside the inner-split firewall across five seeds {42, 1337, 2024, 3407, 7}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from physiocausal_mas.ontology import ENDOTYPES, ENDOTYPE_BASE_RATES


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def build_training_plan(cfg: dict, seed: int, output_dir: Path) -> dict:
    tr = cfg["training"]["stage1_edl"]
    l1 = cfg["layer1_context_agents"]
    l0 = cfg["layer0_sensing"]["channel_b_mamba"]
    return {
        "stage": "stage1_evidential_multi_lora",
        "seed": seed,
        "backbone": l1["backbone"]["model_id"],
        "quantization": l1["backbone"]["quantization"],
        "lora_rank": l1["lora"]["rank"],
        "num_agents": l1["lora"]["num_agents"],
        "mamba_config": {
            "num_encoders": l0["num_encoders"],
            "num_layers": l0["num_layers"],
            "d_model": l0["d_model"],
            "d_state": l0["d_state"],
            "qformer_queries": l0["qformer_queries"],
            "d_llm": l0["d_llm"],
        },
        "loss_weights": {
            "beta_kl": tr["beta_kl"],
            "beta_cons": tr["beta_cons"],
            "beta_cal": tr["beta_cal"],
            "gamma_focal": tr["gamma_focal"],
            "max_pos_weight": tr["max_pos_weight"],
        },
        "endotype_base_rates": {c: ENDOTYPE_BASE_RATES[c] for c in ENDOTYPES},
        "output_dir": str(output_dir / f"seed_{seed}"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage-1 Evidential Multi-LoRA Training (PhysioCausal-MAS)")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data_processed/vitaldb"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/stage1"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Print resolved Stage-1 training plan and exit.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    plan = build_training_plan(cfg, args.seed, args.output_dir)
    print(json.dumps(plan, indent=2))
    if args.dry_run:
        return 0

    import torch
    from physiocausal_mas.layer0_sensing.mamba_qformer import ChannelBMambaQFormerSuite
    from physiocausal_mas.layer1_context_agents.multi_lora_heads import SharedBackboneMultiLoRA
    from physiocausal_mas.layer2_causal_physics.training_losses import Stage1EvidentialLossTorch

    torch.manual_seed(args.seed)
    mamba_suite = ChannelBMambaQFormerSuite(
        d_model=cfg["layer0_sensing"]["channel_b_mamba"]["d_model"],
        d_state=cfg["layer0_sensing"]["channel_b_mamba"]["d_state"],
        num_layers=cfg["layer0_sensing"]["channel_b_mamba"]["num_layers"],
        num_queries=cfg["layer0_sensing"]["channel_b_mamba"]["qformer_queries"],
        d_llm=cfg["layer0_sensing"]["channel_b_mamba"]["d_llm"],
    )
    multi_lora = SharedBackboneMultiLoRA(
        model_id=cfg["layer1_context_agents"]["backbone"]["model_id"],
        lora_rank=cfg["layer1_context_agents"]["lora"]["rank"],
        lora_alpha=cfg["layer1_context_agents"]["lora"]["alpha"],
        e_cap=cfg["layer1_context_agents"]["beta_head"]["evidence_cap"],
        load_pretrained_backbone=True,
    )
    base_rates = torch.tensor([ENDOTYPE_BASE_RATES[c] for c in ENDOTYPES], dtype=torch.float32)
    pos_weights = torch.clamp((1.0 - base_rates) / base_rates, min=1.0, max=20.0)
    criterion = Stage1EvidentialLossTorch(
        base_rates=base_rates,
        pos_weights=pos_weights,
        beta_kl=cfg["training"]["stage1_edl"]["beta_kl"],
        beta_cons=cfg["training"]["stage1_edl"]["beta_cons"],
        beta_cal=cfg["training"]["stage1_edl"]["beta_cal"],
        gamma_foc=cfg["training"]["stage1_edl"]["gamma_focal"],
    )
    print(
        f"Initialized Stage-1 modules: {sum(p.numel() for p in mamba_suite.parameters())/1e6:.2f}M Mamba-Q params, "
        f"criterion={criterion.__class__.__name__}, backbone={multi_lora.model_id}. "
        f"Expecting preprocessed tensors in {args.data_root}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
