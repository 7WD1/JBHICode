"""Channel B: Three 6-layer Mamba Encoders + 32-Query Q-Formers projecting 256 -> d_LLM = 3584.

Implements Sec. IV-A (Channel B):
- Three modality-stream 6-layer Mamba encoders (d_model = 256, d_state = 16, <40 ms on RTX 4090/L40S):
    k = 1: Hemodynamic waveforms (ABP/ECG/PPG)
    k = 2: Neuro-PK/PD stream (EEG/BIS + effect-site trajectories)
    k = 3: Respiratory/RV stream (capnography + ventilator mechanics)
- Learnable missingness embedding e_miss replaces absent streams cleanly.
- 32-query cross-attention Q-Former projects morphological state z_t^(k) (256-dim)
  to soft LLM prefix embeddings H_t^(k) in R^{32 x 3584} aligned with Qwen2.5-7B-Instruct.
"""

from __future__ import annotations

from typing import Dict, List, Optional

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

try:
    from mamba_ssm import Mamba as _CUDAMamba  # type: ignore
    _HAS_MAMBA_SSM = True
except ImportError:
    _HAS_MAMBA_SSM = False


if _HAS_TORCH:

    class SelectiveSSMBlock(nn.Module):
        """Drop-in selective state-space layer (uses mamba_ssm CUDA kernel if installed,
        else an algebraically matched gated depthwise-conv + diagonal SSM PyTorch block)."""

        def __init__(self, d_model: int = 256, d_state: int = 16, d_conv: int = 4, expand: int = 2) -> None:
            super().__init__()
            self.d_model = d_model
            self.d_state = d_state
            self.norm = nn.LayerNorm(d_model)
            if _HAS_MAMBA_SSM:
                self.core = _CUDAMamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
                self._cuda_mamba = True
            else:
                d_inner = d_model * expand
                self._cuda_mamba = False
                self.in_proj = nn.Linear(d_model, d_inner * 2)
                self.conv1d = nn.Conv1d(
                    d_inner, d_inner, kernel_size=d_conv, groups=d_inner, padding=d_conv - 1
                )
                self.dt_proj = nn.Linear(d_inner, d_inner)
                self.A_log = nn.Parameter(torch.zeros(d_inner, d_state))
                self.B_proj = nn.Linear(d_inner, d_state)
                self.C_proj = nn.Linear(d_inner, d_state)
                self.D = nn.Parameter(torch.ones(d_inner))
                self.out_proj = nn.Linear(d_inner, d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            if self._cuda_mamba:
                return x + self.core(h)
            # Pure-PyTorch selective diagonal scan approximation
            B, L, _ = h.shape
            xz = self.in_proj(h)
            u, z = xz.chunk(2, dim=-1)
            u_conv = self.conv1d(u.transpose(1, 2))[:, :, :L].transpose(1, 2)
            u_act = F.silu(u_conv)
            dt = F.softplus(self.dt_proj(u_act)).unsqueeze(-1)              # [B, L, d_inner, 1]
            A = -torch.exp(self.A_log).unsqueeze(0).unsqueeze(0)            # [1, 1, d_inner, d_state]
            decay = torch.exp(dt * A)                                       # [B, L, d_inner, d_state]
            b_proj = self.B_proj(u_act).unsqueeze(2)                        # [B, L, 1, d_state]
            c_proj = self.C_proj(u_act).unsqueeze(2)                        # [B, L, 1, d_state]
            # Fast EMA-style recurrence across sequence length
            state = torch.zeros(B, u_act.size(-1), self.d_state, device=x.device, dtype=x.dtype)
            ys = []
            for t in range(L):
                state = decay[:, t] * state + dt[:, t] * u_act[:, t].unsqueeze(-1) * b_proj[:, t]
                y_t = torch.sum(state * c_proj[:, t], dim=-1) + self.D * u_act[:, t]
                ys.append(y_t)
            y = torch.stack(ys, dim=1) * F.silu(z)
            return x + self.out_proj(y)


    class SixLayerMambaEncoder(nn.Module):
        """6-layer Mamba morphological encoder (d_model=256, d_state=16) with e_miss masking."""

        def __init__(self, in_channels: int, d_model: int = 256, d_state: int = 16, num_layers: int = 6) -> None:
            super().__init__()
            self.patch_embed = nn.Sequential(
                nn.Conv1d(in_channels, d_model, kernel_size=25, stride=25),  # 125 Hz -> 5 Hz patches
                nn.GELU(),
                nn.Conv1d(d_model, d_model, kernel_size=5, stride=5),        # 5 Hz -> 1 Hz tokens
            )
            self.layers = nn.ModuleList(
                [SelectiveSSMBlock(d_model=d_model, d_state=d_state) for _ in range(num_layers)]
            )
            self.final_norm = nn.LayerNorm(d_model)
            self.e_miss = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        def forward(
            self,
            x: Optional[torch.Tensor],
            present_mask: Optional[torch.Tensor] = None,
            seq_len: int = 120,
            batch_size: int = 1,
        ) -> torch.Tensor:
            if x is None:
                return self.e_miss.expand(batch_size, seq_len, -1)
            h = self.patch_embed(x).transpose(1, 2)  # [B, L_tok, d_model]
            for layer in self.layers:
                h = layer(h)
            z = self.final_norm(h)
            if present_mask is not None:
                mask = present_mask.view(-1, 1, 1).to(z.dtype)
                z = mask * z + (1.0 - mask) * self.e_miss.expand_as(z)
            return z


    class MorphologyQFormer(nn.Module):
        """32-query Q-Former projecting Mamba morphology z_t^(k) (256) -> H_t^(k) (32 x 3584)."""

        def __init__(
            self,
            d_model: int = 256,
            num_queries: int = 32,
            d_llm: int = 3584,
            num_heads: int = 8,
            num_layers: int = 2,
        ) -> None:
            super().__init__()
            self.queries = nn.Parameter(torch.randn(1, num_queries, d_model) * 0.02)
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=d_model * 4,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
            self.proj_to_llm = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_llm),
            )

        def forward(self, z_morph: torch.Tensor) -> torch.Tensor:
            q = self.queries.expand(z_morph.size(0), -1, -1)
            h = self.decoder(tgt=q, memory=z_morph)
            return self.proj_to_llm(h)


    class ChannelBMambaQFormerSuite(nn.Module):
        """Complete Channel B suite: 3x (6-layer Mamba + 32-query Q-Former) for streams 1..3."""

        STREAM_CHANNELS = {"hemodyn": 3, "neuro_pkpd": 3, "resp_rv": 3}

        def __init__(
            self,
            d_model: int = 256,
            d_state: int = 16,
            num_layers: int = 6,
            num_queries: int = 32,
            d_llm: int = 3584,
        ) -> None:
            super().__init__()
            self.encoders = nn.ModuleDict(
                {
                    name: SixLayerMambaEncoder(ch, d_model=d_model, d_state=d_state, num_layers=num_layers)
                    for name, ch in self.STREAM_CHANNELS.items()
                }
            )
            self.qformers = nn.ModuleDict(
                {
                    name: MorphologyQFormer(d_model=d_model, num_queries=num_queries, d_llm=d_llm)
                    for name in self.STREAM_CHANNELS
                }
            )

        def forward(
            self,
            streams: Dict[str, Optional[torch.Tensor]],
            present_masks: Optional[Dict[str, torch.Tensor]] = None,
            batch_size: int = 1,
        ) -> Dict[str, torch.Tensor]:
            present_masks = present_masks or {}
            prefixes: Dict[str, torch.Tensor] = {}
            for name in self.STREAM_CHANNELS:
                z = self.encoders[name](
                    streams.get(name),
                    present_mask=present_masks.get(name),
                    batch_size=batch_size,
                )
                prefixes[name] = self.qformers[name](z)
            return prefixes
