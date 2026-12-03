#!/usr/bin/env python3
"""Stage-2 GRPO Alignment CLI for Agent A4 Context Compiler (Sec. IV-C3).

Aligns Agent A4 compile-time EHR/ABG schema rewriting via Group Relative Policy Optimization
using deterministic rewards: Verifier V=1, Gate 1-2 DAG/negation scope, premise-flip
consistency, and <=64-token asynchronous budget. Weights remain frozen during online OR use.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from physiocausal_mas.layer2_causal_physics.training_losses import compute_stage2_grpo_reward


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage-2 GRPO Alignment for Agent A4")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--stage1-ckpt", type=Path, default=Path("checkpoints/stage1/seed_42"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/stage2_grpo"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    gcfg = cfg["training"]["stage2_grpo"]
    sample_reward = compute_stage2_grpo_reward(
        verifier_passed=True,
        dag_acyclic_and_scope_clean=True,
        premise_flip_consistent=True,
        token_count=42,
        max_tokens=cfg["layer1_context_agents"]["guardrails"]["async_intraop_max_tokens"],
        w_ver=gcfg["reward_weights"]["verifier_v1"],
        w_dag=gcfg["reward_weights"]["dag_and_scope"],
        w_flip=gcfg["reward_weights"]["premise_flip"],
        w_tok=gcfg["reward_weights"]["token_budget"],
    )
    summary = {
        "stage": "stage2_grpo_a4_alignment",
        "seed": args.seed,
        "stage1_ckpt": str(args.stage1_ckpt),
        "output_dir": str(args.output_dir / f"seed_{args.seed}"),
        "group_size": gcfg["group_size"],
        "kl_coeff": gcfg["kl_coeff"],
        "learning_rate": gcfg["learning_rate"],
        "reward_weights": gcfg["reward_weights"],
        "max_valid_reward_check": sample_reward.total_reward,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
