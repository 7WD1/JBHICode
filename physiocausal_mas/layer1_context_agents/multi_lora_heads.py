"""Layer 1: Shared 7B-NF4 Qwen2.5-7B-Instruct + 4x Rank-16 LoRA Zero-Decode Beta Heads.

Implements Sec. IV-B Eqs. (1)-(2):
- Single local GPU hosts 7B-NF4 Qwen2.5-7B-Instruct (5.2 GB weights) + 4x rank-16 LoRA
  adapters (<0.5 GB) + fixed 2.5 GB paged KV cache = 9.4 GB total peak VRAM (<9.5 GB cap).
- Single SGMV batched prefill pass over overlapping mechanism views V_1..V_4 (0 decode tokens;
  180 ms P50, 280 ms P95).
- Each <MECH_v> final-layer hidden state (3584-dim) passes through a shared two-layer MLP
  bottleneck (3584 -> 512 -> 256) yielding h_{k,v} in R^{256}, followed by per-mechanism
  bounded affine evidence heads (Eq. 1):
      (eta^+_{k,v}, eta^-_{k,v}) = (E_cap / 2) * tanh((2 / E_cap) * Softplus(W_{k,v} h_{k,v} + b_{k,v})) * I[v in V_k]
- With E_cap = 10, Josang's bijection (Eq. 2) maps evidence strictly into Delta_2(u_min):
      S_{k,v} = eta^+_{k,v} + eta^-_{k,v} + 2
      b_{k,v} = eta^+_{k,v} / S_{k,v},   d_{k,v} = eta^-_{k,v} / S_{k,v},   u_{k,v} = 2 / S_{k,v}
  guaranteeing u_{k,v} >= u_min = 2 / (E_cap + 2) = 1/6 = 0.166667 (unilateral belief < 5/7).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from physiocausal_mas.ontology import AGENT_IDS, AGENT_VIEWS, LATENT_MECHANISMS, MECHANISM_TO_IDX

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


@dataclass(frozen=True)
class OpinionTuple:
    """Subjective-logic opinion omega = (b, d, u) in Delta_2(u_min)."""

    b: float
    d: float
    u: float

    def __post_init__(self) -> None:
        total = self.b + self.d + self.u
        if abs(total - 1.0) > 1e-5:
            raise ValueError(f"Opinion must sum to 1.0; got b+d+u={total:.6f}")


def bounded_evidence_to_opinion(
    raw_pos: float,
    raw_neg: float,
    e_cap: float = 10.0,
    active: bool = True,
) -> OpinionTuple:
    """NumPy/scalar exact implementation of Eqs. (1)-(2) with E_cap = 10 -> u_min = 0.1667."""
    if not active:
        return OpinionTuple(b=0.0, d=0.0, u=1.0)
    sp_pos = float(np.log1p(np.exp(np.clip(raw_pos, -40.0, 40.0))))
    sp_neg = float(np.log1p(np.exp(np.clip(raw_neg, -40.0, 40.0))))
    eta_pos = 0.5 * e_cap * float(np.tanh((2.0 / e_cap) * sp_pos))
    eta_neg = 0.5 * e_cap * float(np.tanh((2.0 / e_cap) * sp_neg))
    strength = eta_pos + eta_neg + 2.0
    return OpinionTuple(
        b=eta_pos / strength,
        d=eta_neg / strength,
        u=2.0 / strength,
    )


if _HAS_TORCH:

    class BoundedBetaEvidenceHead(nn.Module):
        """Shared MLP bottleneck (3584 -> 512 -> 256) + per-mechanism bounded Beta heads Eq. (1)-(2)."""

        def __init__(
            self,
            d_llm: int = 3584,
            hidden_dim: int = 512,
            bottleneck_dim: int = 256,
            num_mechanisms: int = 9,
            e_cap: float = 10.0,
            mutually_exclusive_dirichlet: bool = False,
        ) -> None:
            super().__init__()
            self.e_cap = float(e_cap)
            self.u_min = 2.0 / (self.e_cap + 2.0)  # 0.166667 for E_cap = 10
            self.num_mechanisms = num_mechanisms
            self.mutually_exclusive_dirichlet = mutually_exclusive_dirichlet

            self.bottleneck = nn.Sequential(
                nn.LayerNorm(d_llm),
                nn.Linear(d_llm, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, bottleneck_dim),
                nn.GELU(),
            )
            # Per-agent, per-mechanism affine head W_{k,v} in R^{2 x 256}, b_{k,v} in R^2
            self.agent_heads = nn.ModuleDict(
                {
                    agent_id: nn.Linear(bottleneck_dim, num_mechanisms * 2)
                    for agent_id in AGENT_IDS
                }
            )
            # Register static view masks I[v in V_k]
            for agent_id in AGENT_IDS:
                mask = torch.zeros(num_mechanisms, dtype=torch.float32)
                for mech in AGENT_VIEWS[agent_id]:
                    mask[MECHANISM_TO_IDX[mech]] = 1.0
                self.register_buffer(f"view_mask_{agent_id}", mask)

        def forward(
            self,
            mech_hidden_states: Dict[str, torch.Tensor],
        ) -> Dict[str, Dict[str, torch.Tensor]]:
            """Compute bounded subjective-logic opinions (b, d, u) for every agent k and mechanism v.

            Args:
                mech_hidden_states: dict mapping agent_id -> tensor [B, 9, d_llm] extracted at
                    the nine <MECH_v> token positions during the single zero-decode prefill pass.

            Returns:
                dict mapping agent_id -> {"b": [B,9], "d": [B,9], "u": [B,9], "eta_pos": [B,9], "eta_neg": [B,9]}
            """
            outputs: Dict[str, Dict[str, torch.Tensor]] = {}
            for agent_id, h_llm in mech_hidden_states.items():
                h_kv = self.bottleneck(h_llm)  # [B, 9, 256]
                # Apply per-mechanism linear weights cleanly via reshaped grouped projection
                head = self.agent_heads[agent_id]
                B = h_kv.size(0)
                w = head.weight.view(self.num_mechanisms, 2, -1)       # [9, 2, 256]
                bias = head.bias.view(self.num_mechanisms, 2)          # [9, 2]
                logits = torch.einsum("bvd,vcd->bvc", h_kv, w) + bias  # [B, 9, 2]

                # Eq. (1): bounded smooth evidence with E_cap = 10
                sp = F.softplus(logits)
                eta = (0.5 * self.e_cap) * torch.tanh((2.0 / self.e_cap) * sp)
                mask = getattr(self, f"view_mask_{agent_id}").view(1, self.num_mechanisms, 1)
                eta = eta * mask

                if self.mutually_exclusive_dirichlet:
                    # Sub-ablation A4c: mutually exclusive Dirichlet projection across mechanisms
                    alpha_dir = eta[..., 0] + 1.0
                    s_dir = alpha_dir.sum(dim=-1, keepdim=True)
                    b = eta[..., 0] / s_dir
                    u = self.num_mechanisms / s_dir
                    d = torch.clamp(1.0 - b - u, min=0.0)
                    eta_pos, eta_neg = eta[..., 0], eta[..., 1]
                else:
                    # Eq. (2): Independent Beta Josang bijection into Delta_2(u_min)
                    eta_pos = eta[..., 0]
                    eta_neg = eta[..., 1]
                    strength = eta_pos + eta_neg + 2.0
                    b = eta_pos / strength
                    d = eta_neg / strength
                    u = 2.0 / strength

                outputs[agent_id] = {
                    "b": b,
                    "d": d,
                    "u": u,
                    "eta_pos": eta_pos,
                    "eta_neg": eta_neg,
                }
            return outputs


    class SharedBackboneMultiLoRA(nn.Module):
        """Shared 7B-NF4 Qwen2.5-7B-Instruct backbone hosting 4 rank-16 LoRA adapters.

        Designed for single-GPU deployment (9.4 GB total peak VRAM < 9.5 GB cap):
          - 7B-NF4 base weights: 5.2 GB
          - 4x rank-16 LoRA adapters: <0.5 GB
          - Fixed paged KV cache: 2.5 GB
          - Runtime / Mamba / UKF overhead: 1.2 GB
        """

        MECH_SPECIAL_TOKENS = tuple(f"<MECH_{m}>" for m in LATENT_MECHANISMS)

        def __init__(
            self,
            model_id: str = "Qwen/Qwen2.5-7B-Instruct",
            lora_rank: int = 16,
            lora_alpha: int = 32,
            lora_dropout: float = 0.05,
            d_llm: int = 3584,
            e_cap: float = 10.0,
            load_pretrained_backbone: bool = False,
        ) -> None:
            super().__init__()
            self.model_id = model_id
            self.lora_rank = lora_rank
            self.lora_alpha = lora_alpha
            self.lora_dropout = lora_dropout
            self.d_llm = d_llm
            self.beta_head = BoundedBetaEvidenceHead(d_llm=d_llm, e_cap=e_cap)
            self.backbone = None
            self.tokenizer = None

            if load_pretrained_backbone:
                self._init_nf4_peft_backbone()

        def _init_nf4_peft_backbone(self) -> None:
            """Load Qwen2.5-7B-Instruct in 4-bit NF4 and attach 4 rank-16 LoRA adapters."""
            from peft import LoraConfig, get_peft_model  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self.tokenizer.add_special_tokens({"additional_special_tokens": list(self.MECH_SPECIAL_TOKENS)})
            base = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                quantization_config=bnb_cfg,
                device_map="auto",
            )
            base.resize_token_embeddings(len(self.tokenizer))

            lora_cfg = LoraConfig(
                r=self.lora_rank,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base, lora_cfg, adapter_name=AGENT_IDS[0])
            for adapter_id in AGENT_IDS[1:]:
                model.add_adapter(adapter_id, lora_cfg)
            self.backbone = model

        @torch.no_grad()
        def zero_decode_prefill(
            self,
            input_embeds_by_agent: Dict[str, torch.Tensor],
            mech_token_indices: Dict[str, torch.Tensor],
        ) -> Dict[str, Dict[str, torch.Tensor]]:
            """Execute zero-decode batched prefill across all 4 LoRA adapters (0 decode tokens)."""
            if self.backbone is None:
                raise RuntimeError(
                    "Backbone weights are not loaded; instantiate with load_pretrained_backbone=True "
                    "on a CUDA GPU (9.4 GB VRAM) or call beta_head(mech_hidden_states) directly."
                )
            mech_hidden: Dict[str, torch.Tensor] = {}
            for agent_id in AGENT_IDS:
                self.backbone.set_adapter(agent_id)
                out = self.backbone(
                    inputs_embeds=input_embeds_by_agent[agent_id],
                    output_hidden_states=True,
                    use_cache=False,
                )
                last_h = out.hidden_states[-1]  # [B, L, d_llm]
                idx = mech_token_indices[agent_id].unsqueeze(-1).expand(-1, -1, self.d_llm)
                mech_hidden[agent_id] = torch.gather(last_h, dim=1, index=idx)
            return self.beta_head(mech_hidden)
