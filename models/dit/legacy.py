"""Backwards-Compatible Standalone DiT Component Aliases."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from groot2.models.dit.attention import CosmosAttention
from groot2.models.dit.layers import GPT2FeedForward, Timesteps

# ---------------------------------------------------------------------------
# Backwards-Compatible Standalone Components (Preserved for Existing Imports/Tests)
# ---------------------------------------------------------------------------


class TimestepEmbedder(nn.Module):
    """Standalone sinusoidal + MLP timestep embedder (backwards-compatible utility)."""

    def __init__(self, hidden_dim: int, frequency_embedding_size: Optional[int] = None) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.freq_dim = frequency_embedding_size or hidden_dim
        self.timesteps = Timesteps(self.freq_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.freq_dim, hidden_dim, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
        )

    def embed_single(
        self,
        tau: Union[float, torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if not isinstance(tau, torch.Tensor):
            t_in = torch.full((batch_size, 1), float(tau), device=device, dtype=torch.float32)
        else:
            t_in = tau.to(device=device, dtype=torch.float32).reshape(-1)
            if t_in.numel() == 1 and batch_size > 1:
                t_in = t_in.expand(batch_size)
            t_in = t_in.unsqueeze(1)
        return self.mlp(self.timesteps(t_in).squeeze(1).to(dtype=dtype))

    def forward(
        self,
        tau: Union[float, torch.Tensor],
        tau_action: Optional[Union[float, torch.Tensor]] = None,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        param = next(self.parameters())
        dev = device or param.device
        dt = dtype or param.dtype
        hv = self.embed_single(tau, batch_size, dev, dt)
        if tau_action is None:
            return hv
        return hv, self.embed_single(tau_action, batch_size, dev, dt)


class AdaLNZeroModulator(nn.Module):
    """Low-rank AdaLN-LoRA 9-vector zero-initialized modulator (backwards-compatible utility)."""

    def __init__(self, hidden_dim: int, adaln_lora_dim: int = 256) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        rank = min(adaln_lora_dim, hidden_dim)
        self.act = nn.SiLU()
        self.proj_down = nn.Linear(hidden_dim, rank, bias=False)
        self.proj_up = nn.Linear(rank, 9 * hidden_dim, bias=False)
        nn.init.zeros_(self.proj_up.weight)

    @staticmethod
    def modulate(x_norm: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        if gamma.dim() == 2:
            gamma = gamma.unsqueeze(1)
        if beta.dim() == 2:
            beta = beta.unsqueeze(1)
        return (1.0 + gamma) * x_norm + beta

    def forward(self, h_time: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        mod = self.proj_up(self.proj_down(self.act(h_time)))
        return mod.chunk(9, dim=-1)


class DualPathJointAttention(CosmosAttention):
    """Backwards-compatible wrapper around `CosmosAttention` exposing the `(x_mod, n_video_tokens, mode, cached_kv_v)` API."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__(
            query_dim=hidden_dim,
            context_dim=None,
            n_heads=num_heads,
            head_dim=hidden_dim // num_heads,
            dropout=dropout,
            use_qk_norm=True,
            use_wan_fp32_strategy=False,
        )

    def forward(  # type: ignore[override]
        self,
        x_mod: torch.Tensor,
        n_video_tokens: int,
        mode: str = "joint",
        cached_kv_v: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rope_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        total_len = x_mod.shape[1]
        if mode == "action_only_cached":
            if cached_kv_v is None:
                raise ValueError("mode='action_only_cached' requires cached_kv_v")
            x_a = x_mod[:, n_video_tokens:, :] if total_len > n_video_tokens else x_mod
            y_a, kv_out = self.forward_self_attn_action_only_cached(
                x_a, cached_kv_vs=cached_kv_v, attention_mask=attention_mask
            )
            if total_len > n_video_tokens:
                zero_v = torch.zeros(
                    (x_mod.shape[0], n_video_tokens, self.query_dim),
                    device=x_mod.device,
                    dtype=x_mod.dtype,
                )
                return torch.cat([zero_v, y_a], dim=1), kv_out
            return y_a, kv_out

        return self.forward_self_attn_joint(
            x_mod,
            n_video_tokens=n_video_tokens,
            n_vs_tokens=n_video_tokens,
            rope_emb=rope_emb,
            attention_mask=attention_mask,
        )


class LanguageCrossAttention(CosmosAttention):
    """Backwards-compatible wrapper around `CosmosAttention` for cross-attention."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        context_dim: Optional[int] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(
            query_dim=hidden_dim,
            context_dim=context_dim or hidden_dim,
            n_heads=num_heads,
            head_dim=hidden_dim // num_heads,
            dropout=dropout,
            use_qk_norm=True,
            use_wan_fp32_strategy=False,
        )

    def forward(  # type: ignore[override]
        self,
        x_mod: torch.Tensor,
        h_text: torch.Tensor,
        text_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward_cross_attn(x_mod, h_text, context_mask=text_attention_mask)


class SwiGLUFFN(GPT2FeedForward):
    """Backwards-compatible alias referencing Cosmos-Predict2.5 `GPT2FeedForward`."""

    def __init__(self, hidden_dim: int, ffn_dim: Optional[int] = None, dropout: float = 0.0) -> None:
        super().__init__(d_model=hidden_dim, d_ff=ffn_dim or (hidden_dim * 4), dropout=dropout)
