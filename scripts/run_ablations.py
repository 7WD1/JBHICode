#!/usr/bin/env python3
"""Exp-7 Systematic Component Ablations & Sub-Ablations Runner (Table VI & Table SVI)."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict

import yaml


def apply_dotted_overrides(base_cfg: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    for dotted_key, val in overrides.items():
        parts = dotted_key.split(".")
        cursor = cfg
        for p in parts[:-1]:
            cursor = cursor.setdefault(p, {})
        cursor[parts[-1]] = val
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PhysioCausal-MAS Exp-7 Ablations (A1-A8, A4a-c, A6a-b, All-off)")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--ablations", type=Path, default=Path("configs/ablations.yaml"))
    parser.add_argument("--variant", type=str, default="all", help="Variant key from configs/ablations.yaml or 'all'")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    base_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    abl_cfg = yaml.safe_load(args.ablations.read_text(encoding="utf-8"))

    keys = list(abl_cfg.keys()) if args.variant == "all" else [args.variant]
    resolved = {}
    for k in keys:
        if k not in abl_cfg:
            raise SystemExit(f"Unknown ablation '{k}'; available: {list(abl_cfg.keys())}")
        entry = abl_cfg[k]
        _ = apply_dotted_overrides(base_cfg, entry.get("overrides", {}))
        resolved[k] = {
            "description": entry["description"],
            "overrides": entry.get("overrides", {}),
        }
    print(json.dumps({"ablation_matrix": resolved, "total_variants": len(resolved)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
