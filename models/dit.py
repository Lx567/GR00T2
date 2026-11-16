"""2B Diffusion Transformer (DiT) Backbone with AdaLN-Zero, Dual-Path Attention, and K/V Caching."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from groot2.configs.model_config import GR00T2Config
from groot2.models.encoders import SequenceLayout


class TimestepEmbedder(nn.Module):
    """Sinusoidal Positional Embedding + 2-layer SiLU MLP for Flow Matching timestep tau in [0, 1].

    Supports both shared timestep `tau` and decoupled timesteps `(tau_video, tau_action)`.
    """

    def __init__(self, hidden_dim: int, frequency_embedding_size: Optional[int] = None) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.freq_dim = frequency_embedding_size or hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(self.freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    @staticmethod
    def sinusoidal_embedding(
        timesteps: torch.Tensor, dim: int, max_period: float = 10000.0
    ) -> torch.Tensor:
        """Create sinusoidal timestep embeddings from 1D tensor of (possibly fractional) timesteps."""
        if timesteps.dim() == 0:
            timesteps = timesteps.unsqueeze(0)
        elif timesteps.dim() > 1:
            timesteps = timesteps.view(-1)
        # Scale [0, 1] flow matching time to [0, 1000] for rich frequency resolution
        t_scaled = timesteps.float() * 1000.0
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device)
            / max(half, 1)
        )
        args = t_scaled[:, None] * freqs[None, :]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2 == 1:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def embed_single(self, tau: Union[float, torch.Tensor], batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if not isinstance(tau, torch.Tensor):
            tau_tensor = torch.full((batch_size,), float(tau), device=device, dtype=torch.float32)
        else:
            tau_tensor = tau.to(device=device, dtype=torch.float32)
            if tau_tensor.numel() == 1 and batch_size > 1:
                tau_tensor = tau_tensor.expand(batch_size)
        sin_emb = self.sinusoidal_embedding(tau_tensor, self.freq_dim).to(dtype=dtype)
        return self.mlp(sin_emb)

    def forward(
        self,
        tau: Union[float, torch.Tensor],
        tau_action: Optional[Union[float, torch.Tensor]] = None,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Embed shared timestep `tau` -> [B, D] or decoupled `(tau_video, tau_action)` -> ([B, D], [B, D])."""
        param = next(self.parameters())
        dev = device or param.device
        dt = dtype or param.dtype
        h_video = self.embed_single(tau, batch_size=batch_size, device=dev, dtype=dt)
        if tau_action is None:
            return h_video
        h_action = self.embed_single(tau_action, batch_size=batch_size, device=dev, dtype=dt)
        return h_video, h_action


class AdaLNZeroModulator(nn.Module):
    """Block-specific AdaLN-Zero Linear Projector W_ada in R^{D x 9D}.

    Produces 9 modulation vectors per block:
        (gamma_1, beta_1, alpha_1, gamma_2, beta_2, alpha_2, gamma_3, beta_3, alpha_3)
    with zero-initialized gates alpha_1, alpha_2, alpha_3 so each DiT block acts as an
    identity mapping at initialization.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.act = nn.SiLU()
        self.proj = nn.Linear(hidden_dim, 9 * hidden_dim, bias=True)
        # Zero-initialize projection so gamma=0, beta=0, alpha=0 at training start
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    @staticmethod
    def modulate(x_norm: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        """Apply affine scale and shift: (1 + gamma) * x_norm + beta."""
        if gamma.dim() == 2:
            gamma = gamma.unsqueeze(1)
        if beta.dim() == 2:
            beta = beta.unsqueeze(1)
        return (1.0 + gamma) * x_norm + beta

    def forward(
        self, h_time: torch.Tensor
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Project h_time [B, D] or [B, N, D] into 9 modulation tensors."""
        mod = self.proj(self.act(h_time))
        chunks = mod.chunk(9, dim=-1)
        return (
            chunks[0],
            chunks[1],
            chunks[2],
            chunks[3],
            chunks[4],
            chunks[5],
            chunks[6],
            chunks[7],
            chunks[8],
        )


class DualPathJointAttention(nn.Module):
    """Sub-layer 1: Dual-Path Spatiotemporal Video Self-Attention + Action-to-Video Global Attention.

    - Video tokens X_v ([Z_hist | Z_future^(k)]) perform bidirectional cross-camera self-attention:
        Q_v = X_v W_Q^v, K_v = X_v W_K^v, V_v = X_v W_V^v
        Y_v = Attention(Q_v, K_v, V_v)
    - Action/State tokens X_a ([E_state | E_action^(k)]) attend to ALL video tokens AND action/state tokens:
        Q_a = X_a W_Q^a, K_a = X_a W_K^a, V_a = X_a W_V^a
        K_all = [K_v, K_a], V_all = [V_v, V_a]
        Y_a = Attention(Q_a, K_all, V_all)
    - K/V Cache Reuse for Decoupled Schedules ("2v4a" and "1v2a"):
        * In mode="joint" (k in {0, 2} for 2v4a): computes & caches (K_v, V_v) and updates both X_v and X_a.
        * In mode="action_only_cached" (k in {1, 3} for 2v4a): skips X_v computation entirely and
          updates only X_a by reusing cached (K_v, V_v) from the preceding joint pass.
    """

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Video stream projections
        self.W_q_v = nn.Linear(hidden_dim, hidden_dim)
        self.W_k_v = nn.Linear(hidden_dim, hidden_dim)
        self.W_v_v = nn.Linear(hidden_dim, hidden_dim)

        # Action/State stream projections
        self.W_q_a = nn.Linear(hidden_dim, hidden_dim)
        self.W_k_a = nn.Linear(hidden_dim, hidden_dim)
        self.W_v_a = nn.Linear(hidden_dim, hidden_dim)

        # Unified output projection W_O
        self.W_o = nn.Linear(hidden_dim, hidden_dim)
        self.attn_dropout = dropout

        # Telemetry counters for verification tests
        self.joint_pass_count: int = 0
        self.cached_pass_count: int = 0

    def _reshape_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_dim)

    def forward(
        self,
        x_mod: torch.Tensor,
        n_video_tokens: int,
        mode: str = "joint",
        cached_kv_v: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Execute dual-path joint or cached action-only attention.

        Args:
            x_mod: Affine-modulated token sequence [B, N_total, D] (or [B, N_action_state, D] if pre-sliced).
            n_video_tokens: Number of video tokens N_v = N_hist + N_future.
            mode: "joint" or "action_only_cached".
            cached_kv_v: Previously cached (K_v, V_v) of shape [B, H, N_v, head_dim].
            attention_mask: Optional block-diagonal or padding mask.

        Returns:
            attn_out: [B, N_total, D]
            kv_v: (K_v, V_v) tuple for caching.
        """
        total_len = x_mod.shape[1]
        has_action = total_len > n_video_tokens

        if mode == "action_only_cached":
            if cached_kv_v is None:
                raise ValueError(
                    "mode='action_only_cached' requires cached_kv_v=(K_v, V_v) from a preceding 'joint' pass"
                )
            self.cached_pass_count += 1
            k_v, v_v = cached_kv_v
            x_a = x_mod[:, n_video_tokens:, :] if total_len > n_video_tokens else x_mod

            q_a = self._reshape_heads(self.W_q_a(x_a))
            k_a = self._reshape_heads(self.W_k_a(x_a))
            v_a = self._reshape_heads(self.W_v_a(x_a))

            k_all = torch.cat([k_v, k_a], dim=2)
            v_all = torch.cat([v_v, v_a], dim=2)

            y_a_heads = F.scaled_dot_product_attention(
                q_a,
                k_all,
                v_all,
                dropout_p=self.attn_dropout if self.training else 0.0,
            )
            y_a = self.W_o(self._merge_heads(y_a_heads))

            if total_len > n_video_tokens:
                # Zero update for video tokens so residual leaves X_v unchanged
                zero_v = torch.zeros(
                    x_mod.shape[0],
                    n_video_tokens,
                    self.hidden_dim,
                    device=x_mod.device,
                    dtype=x_mod.dtype,
                )
                return torch.cat([zero_v, y_a], dim=1), (k_v, v_v)
            return y_a, (k_v, v_v)

        # Standard "joint" mode: compute video self-attention and cache (K_v, V_v)
        self.joint_pass_count += 1
        x_v = x_mod[:, :n_video_tokens, :]
        q_v = self._reshape_heads(self.W_q_v(x_v))
        k_v = self._reshape_heads(self.W_k_v(x_v))
        v_v = self._reshape_heads(self.W_v_v(x_v))

        v_mask = None
        if attention_mask is not None and attention_mask.shape[-1] >= n_video_tokens:
            v_mask = attention_mask[..., :n_video_tokens, :n_video_tokens]

        y_v_heads = F.scaled_dot_product_attention(
            q_v,
            k_v,
            v_v,
            attn_mask=v_mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        y_v = self._merge_heads(y_v_heads)

        if not has_action:
            return self.W_o(y_v), (k_v, v_v)

        x_a = x_mod[:, n_video_tokens:, :]
        q_a = self._reshape_heads(self.W_q_a(x_a))
        k_a = self._reshape_heads(self.W_k_a(x_a))
        v_a = self._reshape_heads(self.W_v_a(x_a))

        k_all = torch.cat([k_v, k_a], dim=2)
        v_all = torch.cat([v_v, v_a], dim=2)

        a_mask = None
        if attention_mask is not None and attention_mask.shape[-1] == total_len:
            a_mask = attention_mask[..., n_video_tokens:, :]

        y_a_heads = F.scaled_dot_product_attention(
            q_a,
            k_all,
            v_all,
            attn_mask=a_mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        y_a = self._merge_heads(y_a_heads)

        combined = torch.cat([y_v, y_a], dim=1)
        return self.W_o(combined), (k_v, v_v)


class LanguageCrossAttention(nn.Module):
    """Sub-layer 2: Multi-Head Cross-Attention aligning robot tokens X with Cosmos-Reason1 H_text."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.W_o = nn.Linear(hidden_dim, hidden_dim)
        self.attn_dropout = dropout

    def _reshape_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_dim)

    def forward(self, x_mod: torch.Tensor, h_text: torch.Tensor) -> torch.Tensor:
        q = self._reshape_heads(self.W_q(x_mod))
        k = self._reshape_heads(self.W_k(h_text))
        v = self._reshape_heads(self.W_v(h_text))

        out_heads = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        return self.W_o(self._merge_heads(out_heads))


class SwiGLUFFN(nn.Module):
    """Sub-layer 3: SwiGLU Feed-Forward Network with 4x channel expansion.

    Formula: SwiGLU(x) = (Swish(x W_gate) * (x W_up)) W_down
    """

    def __init__(self, hidden_dim: int, ffn_dim: Optional[int] = None, dropout: float = 0.0) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim or (hidden_dim * 4)
        self.W_gate = nn.Linear(hidden_dim, self.ffn_dim)
        self.W_up = nn.Linear(hidden_dim, self.ffn_dim)
        self.W_down = nn.Linear(self.ffn_dim, hidden_dim)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x_mod: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.W_gate(x_mod)) * self.W_up(x_mod)
        return self.W_down(self.drop(gated))


class GR00T2DiTBlock(nn.Module):
    """Single Diffusion Transformer Block of GR00T 2 (Cosmos-Predict2.5-2B architecture).

    Contains:
      0. AdaLNZeroModulator (W_ada in R^{D x 9D})
      1. LN1 -> Affine1 -> DualPathJointAttention -> Gate1 -> Residual1
      2. LN2 -> Affine2 -> LanguageCrossAttention -> Gate2 -> Residual2
      3. LN3 -> Affine3 -> SwiGLUFFN              -> Gate3 -> Residual3
    """

    def __init__(self, config: GR00T2Config) -> None:
        super().__init__()
        d = config.hidden_dim
        eps = config.layer_norm_eps

        self.adaln = AdaLNZeroModulator(hidden_dim=d)
        
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=eps)
        self.joint_attn = DualPathJointAttention(
            hidden_dim=d, num_heads=config.num_heads, dropout=config.dropout
        )

        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=eps)
        self.cross_attn = LanguageCrossAttention(
            hidden_dim=d, num_heads=config.num_heads, dropout=config.dropout
        )

        self.norm3 = nn.LayerNorm(d, elementwise_affine=False, eps=eps)
        self.ffn = SwiGLUFFN(
            hidden_dim=d, ffn_dim=config.ffn_hidden_dim, dropout=config.dropout
        )

    @staticmethod
    def _gate_scale(out: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        if alpha.dim() == 2:
            alpha = alpha.unsqueeze(1)
        return alpha * out

    def forward(
        self,
        x: torch.Tensor,
        h_time: torch.Tensor,
        h_text: torch.Tensor,
        n_video_tokens: int,
        mode: str = "joint",
        cached_kv_v: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        gamma1, beta1, alpha1, gamma2, beta2, alpha2, gamma3, beta3, alpha3 = self.adaln(h_time)

        # Sub-layer 1: Dual-Path Self-Attention
        x_mod1 = AdaLNZeroModulator.modulate(self.norm1(x), gamma1, beta1)
        attn_out, new_kv_v = self.joint_attn(
            x_mod1,
            n_video_tokens=n_video_tokens,
            mode=mode,
            cached_kv_v=cached_kv_v,
            attention_mask=attention_mask,
        )
        x = x + self._gate_scale(attn_out, alpha1)

        if mode == "action_only_cached" and x.shape[1] > n_video_tokens:
            # In cached action-only pass, update only the state+action slice in Sub-layers 2 & 3
            x_v = x[:, :n_video_tokens, :]
            x_a = x[:, n_video_tokens:, :]
            g2 = gamma2[:, n_video_tokens:, :] if gamma2.dim() == 3 else gamma2
            b2 = beta2[:, n_video_tokens:, :] if beta2.dim() == 3 else beta2
            a2 = alpha2[:, n_video_tokens:, :] if alpha2.dim() == 3 else alpha2
            g3 = gamma3[:, n_video_tokens:, :] if gamma3.dim() == 3 else gamma3
            b3 = beta3[:, n_video_tokens:, :] if beta3.dim() == 3 else beta3
            a3 = alpha3[:, n_video_tokens:, :] if alpha3.dim() == 3 else alpha3

            x_a_mod2 = AdaLNZeroModulator.modulate(self.norm2(x_a), g2, b2)
            x_a = x_a + self._gate_scale(self.cross_attn(x_a_mod2, h_text), a2)

            x_a_mod3 = AdaLNZeroModulator.modulate(self.norm3(x_a), g3, b3)
            x_a = x_a + self._gate_scale(self.ffn(x_a_mod3), a3)
            return torch.cat([x_v, x_a], dim=1), new_kv_v

        # Sub-layer 2: Language Cross-Attention
        x_mod2 = AdaLNZeroModulator.modulate(self.norm2(x), gamma2, beta2)
        cross_out = self.cross_attn(x_mod2, h_text)
        x = x + self._gate_scale(cross_out, alpha2)

        # Sub-layer 3: SwiGLU FFN
        x_mod3 = AdaLNZeroModulator.modulate(self.norm3(x), gamma3, beta3)
        ffn_out = self.ffn(x_mod3)
        x = x + self._gate_scale(ffn_out, alpha3)

        return x, new_kv_v


class GR00T2DiTBackbone(nn.Module):
    """Stack of L GR00T2DiTBlocks with TimestepEmbedder, Final AdaLN, and K/V Cache Management."""

    def __init__(self, config: GR00T2Config) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = config.hidden_dim
        self.num_layers = config.num_layers

        self.timestep_embedder = TimestepEmbedder(hidden_dim=config.hidden_dim)
        self.blocks = nn.ModuleList([GR00T2DiTBlock(config) for _ in range(config.num_layers)])

        self.final_norm = nn.LayerNorm(
            config.hidden_dim, elementwise_affine=False, eps=config.layer_norm_eps
        )
        self.final_adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(config.hidden_dim, 2 * config.hidden_dim, bias=True),
        )
        nn.init.zeros_(self.final_adaln[1].weight)
        nn.init.zeros_(self.final_adaln[1].bias)

    def reset_telemetry(self) -> None:
        for block in self.blocks:
            block.joint_attn.joint_pass_count = 0
            block.joint_attn.cached_pass_count = 0

    @property
    def telemetry(self) -> Dict[str, int]:
        if not self.blocks:
            return {"joint_passes": 0, "cached_passes": 0}
        return {
            "joint_passes": self.blocks[0].joint_attn.joint_pass_count,
            "cached_passes": self.blocks[0].joint_attn.cached_pass_count,
        }

    def _build_token_time_embedding(
        self,
        tau: Union[float, torch.Tensor],
        tau_action: Optional[Union[float, torch.Tensor]],
        batch_size: int,
        n_video_tokens: int,
        n_total_tokens: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if tau_action is None:
            return self.timestep_embedder(
                tau=tau, batch_size=batch_size, device=device, dtype=dtype
            )
        h_v, h_a = self.timestep_embedder(
            tau=tau, tau_action=tau_action, batch_size=batch_size, device=device, dtype=dtype
        )
        n_a = n_total_tokens - n_video_tokens
        if n_a <= 0:
            return h_v
        h_v_seq = h_v.unsqueeze(1).expand(batch_size, n_video_tokens, self.hidden_dim)
        h_a_seq = h_a.unsqueeze(1).expand(batch_size, n_a, self.hidden_dim)
        return torch.cat([h_v_seq, h_a_seq], dim=1)

    def forward(
        self,
        unified_x: torch.Tensor,
        tau: Union[float, torch.Tensor],
        h_text: torch.Tensor,
        layout: SequenceLayout,
        tau_action: Optional[Union[float, torch.Tensor]] = None,
        mode: str = "joint",
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Run unified token sequence X through all L DiT blocks.

        Args:
            unified_x: [B, N_total, D]
            tau: Flow matching timestep in [0, 1] (for video or shared).
            h_text: Language cross-attention features [B, L_text, D].
            layout: SequenceLayout describing token boundaries.
            tau_action: Optional decoupled action timestep in [0, 1].
            mode: "joint" or "action_only_cached".
            kv_cache: Optional list of per-layer (K_v, V_v) caches from previous joint pass.
            attention_mask: Optional attention mask.

        Returns:
            out_x: [B, N_total, D]
            new_kv_cache: List of per-layer (K_v, V_v) tensors.
        """
        bsz, n_total, _ = unified_x.shape
        n_video = layout.n_video_total

        h_time = self._build_token_time_embedding(
            tau=tau,
            tau_action=tau_action,
            batch_size=bsz,
            n_video_tokens=n_video,
            n_total_tokens=n_total,
            device=unified_x.device,
            dtype=unified_x.dtype,
        )

        x = unified_x
        new_kv_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.blocks):
            layer_kv = kv_cache[idx] if (kv_cache is not None and idx < len(kv_cache)) else None
            x, updated_kv = block(
                x=x,
                h_time=h_time,
                h_text=h_text,
                n_video_tokens=n_video,
                mode=mode,
                cached_kv_v=layer_kv,
                attention_mask=attention_mask,
            )
            new_kv_cache.append(updated_kv)

        final_mod = self.final_adaln(h_time)
        gamma_f, beta_f = final_mod.chunk(2, dim=-1)
        x = AdaLNZeroModulator.modulate(self.final_norm(x), gamma_f, beta_f)
        return x, new_kv_cache
