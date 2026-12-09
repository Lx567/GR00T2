"""Cosmos-Predict2.5-2B DiT Block with AdaLN-LoRA (r=256), QK-RMSNorm, and K/V Caching."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.amp as amp
import torch.nn as nn

from groot2.configs.model_config import GR00T2Config
from groot2.models.dit.attention import (
    CosmosAttention,
    _apply_grouped_gate_residual,
    _apply_grouped_modulate,
)
from groot2.models.dit.kv_cache import KVCacheConfig
from groot2.models.dit.layers import GPT2FeedForward
from groot2.models.encoders import SequenceLayout

# ---------------------------------------------------------------------------
# GR00T 2 DiT Block & Backbone (100% Cosmos-Predict2.5-2B State-Dict Compatible)
# ---------------------------------------------------------------------------


class GR00T2DiTBlock(nn.Module):
    """Cosmos-Predict2.5-2B DiT Block with low-rank AdaLN-LoRA, QK-RMSNorm, 3D RoPE, and TRUE K/V cache.

    Parameter names match `cosmos_predict2._src.predict2.networks.minimal_v4_dit.Block` 1-to-1:
      - `layer_norm_self_attn`, `self_attn` (`q_proj, k_proj, v_proj, output_proj, q_norm, k_norm`)
      - `layer_norm_cross_attn`, `cross_attn` (`context_dim=1024`)
      - `layer_norm_mlp`, `mlp` (`GPT2FeedForward`: `layer1`, `layer2`)
      - `adaln_modulation_self_attn`, `adaln_modulation_cross_attn`, `adaln_modulation_mlp`
    """

    def __init__(self, config: GR00T2Config, layer_id: Optional[int] = None) -> None:
        super().__init__()
        d = config.hidden_dim
        eps = config.layer_norm_eps
        self.x_dim = d
        self.use_adaln_lora = config.use_adaln_lora
        self.adaln_lora_dim = config.adaln_lora_dim
        self.use_wan_fp32_strategy = config.use_wan_fp32_strategy

        self.layer_norm_self_attn = nn.LayerNorm(d, elementwise_affine=False, eps=eps)
        self.self_attn = CosmosAttention(
            query_dim=d,
            context_dim=None,
            n_heads=config.num_heads,
            head_dim=config.head_dim,
            dropout=config.dropout,
            use_qk_norm=config.use_qk_norm,
            use_wan_fp32_strategy=config.use_wan_fp32_strategy,
        )

        self.layer_norm_cross_attn = nn.LayerNorm(d, elementwise_affine=False, eps=eps)
        self.cross_attn = CosmosAttention(
            query_dim=d,
            context_dim=config.crossattn_emb_channels,
            n_heads=config.num_heads,
            head_dim=config.head_dim,
            dropout=config.dropout,
            use_qk_norm=config.use_qk_norm,
            use_wan_fp32_strategy=False,
        )

        self.layer_norm_mlp = nn.LayerNorm(d, elementwise_affine=False, eps=eps)
        self.mlp = GPT2FeedForward(d, config.ffn_hidden_dim, dropout=config.dropout)
        self.mlp._layer_id = layer_id

        if self.use_adaln_lora:
            self.adaln_modulation_self_attn = nn.Sequential(
                nn.SiLU(),
                nn.Linear(d, self.adaln_lora_dim, bias=False),
                nn.Linear(self.adaln_lora_dim, 3 * d, bias=False),
            )
            self.adaln_modulation_cross_attn = nn.Sequential(
                nn.SiLU(),
                nn.Linear(d, self.adaln_lora_dim, bias=False),
                nn.Linear(self.adaln_lora_dim, 3 * d, bias=False),
            )
            self.adaln_modulation_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(d, self.adaln_lora_dim, bias=False),
                nn.Linear(self.adaln_lora_dim, 3 * d, bias=False),
            )
        else:
            self.adaln_modulation_self_attn = nn.Sequential(nn.SiLU(), nn.Linear(d, 3 * d, bias=False))
            self.adaln_modulation_cross_attn = nn.Sequential(nn.SiLU(), nn.Linear(d, 3 * d, bias=False))
            self.adaln_modulation_mlp = nn.Sequential(nn.SiLU(), nn.Linear(d, 3 * d, bias=False))

        self.init_weights()

    @property
    def joint_attn(self) -> CosmosAttention:
        """Backwards-compatible alias for `self.self_attn`."""
        return self.self_attn

    def reset_parameters(self) -> None:
        self.layer_norm_self_attn.reset_parameters()
        self.layer_norm_cross_attn.reset_parameters()
        self.layer_norm_mlp.reset_parameters()
        if self.use_adaln_lora:
            std = 1.0 / math.sqrt(self.x_dim)
            for mod in (
                self.adaln_modulation_self_attn,
                self.adaln_modulation_cross_attn,
                self.adaln_modulation_mlp,
            ):
                nn.init.trunc_normal_(mod[1].weight, std=std, a=-3 * std, b=3 * std)
                nn.init.zeros_(mod[2].weight)
        else:
            for mod in (
                self.adaln_modulation_self_attn,
                self.adaln_modulation_cross_attn,
                self.adaln_modulation_mlp,
            ):
                nn.init.zeros_(mod[1].weight)

    def init_weights(self) -> None:
        self.reset_parameters()
        self.self_attn.init_weights()
        self.cross_attn.init_weights()
        self.mlp.init_weights()

    def _compute_modulations(
        self,
        emb_B_G_D: torch.Tensor,
        adaln_lora_B_G_3D: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        use_fp32 = self.use_wan_fp32_strategy and emb_B_G_D.is_cuda
        with amp.autocast("cuda", enabled=use_fp32, dtype=torch.float32):
            if self.use_adaln_lora:
                assert adaln_lora_B_G_3D is not None
                s1, sc1, g1 = (self.adaln_modulation_self_attn(emb_B_G_D) + adaln_lora_B_G_3D).chunk(3, dim=-1)
                s2, sc2, g2 = (self.adaln_modulation_cross_attn(emb_B_G_D) + adaln_lora_B_G_3D).chunk(3, dim=-1)
                s3, sc3, g3 = (self.adaln_modulation_mlp(emb_B_G_D) + adaln_lora_B_G_3D).chunk(3, dim=-1)
            else:
                s1, sc1, g1 = self.adaln_modulation_self_attn(emb_B_G_D).chunk(3, dim=-1)
                s2, sc2, g2 = self.adaln_modulation_cross_attn(emb_B_G_D).chunk(3, dim=-1)
                s3, sc3, g3 = self.adaln_modulation_mlp(emb_B_G_D).chunk(3, dim=-1)
        return s1, sc1, g1, s2, sc2, g2, s3, sc3, g3

    def forward_action_only_cached(
        self,
        x_a: torch.Tensor,
        emb_a_B_G_D: torch.Tensor,
        adaln_lora_a_B_G_3D: Optional[torch.Tensor],
        crossattn_emb: torch.Tensor,
        cached_kv_vs: Tuple[torch.Tensor, torch.Tensor],
        action_group_spans: Optional[Sequence[Tuple[int, int, int]]] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """TRUE action-only cached block pass: touches ZERO video/state tokens."""
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self._compute_modulations(
            emb_a_B_G_D, adaln_lora_a_B_G_3D
        )

        # 1. Self-Attention (action queries attending to [cached_K_vs, K_a])
        x_a_mod1 = _apply_grouped_modulate(
            x_a, self.layer_norm_self_attn, s1, sc1, action_group_spans
        )
        attn_out, kv_out = self.self_attn.forward_self_attn_action_only_cached(
            x_a_mod1, cached_kv_vs=cached_kv_vs, attention_mask=attention_mask
        )
        x_a = _apply_grouped_gate_residual(x_a, attn_out, g1, action_group_spans)

        # 2. Cross-Attention to cached Cosmos-Reason1 text features
        x_a_mod2 = _apply_grouped_modulate(
            x_a, self.layer_norm_cross_attn, s2, sc2, action_group_spans
        )
        cross_out = self.cross_attn.forward_cross_attn(
            x_a_mod2, crossattn_emb, context_mask=text_attention_mask
        )
        x_a = _apply_grouped_gate_residual(x_a, cross_out, g2, action_group_spans)

        # 3. GPT2FeedForward MLP
        x_a_mod3 = _apply_grouped_modulate(
            x_a, self.layer_norm_mlp, s3, sc3, action_group_spans
        )
        mlp_out = self.mlp(x_a_mod3)
        x_a = _apply_grouped_gate_residual(x_a, mlp_out, g3, action_group_spans)

        return x_a, kv_out

    def forward(
        self,
        x: torch.Tensor,
        emb_B_G_D: torch.Tensor,
        crossattn_emb: torch.Tensor,
        n_video_tokens: int,
        n_vs_tokens: Optional[int] = None,
        adaln_lora_B_G_3D: Optional[torch.Tensor] = None,
        rope_emb_L_1_1_D: Optional[torch.Tensor] = None,
        group_spans: Optional[Sequence[Tuple[int, int, int]]] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        packed_mode: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Joint multimodal block pass over `[Z_hist | Z_future | E_state | E_action]`."""
        n_vs = n_video_tokens if n_vs_tokens is None else n_vs_tokens
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self._compute_modulations(
            emb_B_G_D, adaln_lora_B_G_3D
        )

        # 1. Self-Attention with 3D RoPE & asymmetric video+state vs action mask
        x_mod1 = _apply_grouped_modulate(
            x, self.layer_norm_self_attn, s1, sc1, group_spans
        )
        attn_out, new_kv_vs = self.self_attn.forward_self_attn_joint(
            x_mod1,
            n_video_tokens=n_video_tokens,
            n_vs_tokens=n_vs,
            rope_emb=rope_emb_L_1_1_D,
            attention_mask=attention_mask,
            packed_mode=packed_mode,
        )
        x = _apply_grouped_gate_residual(x, attn_out, g1, group_spans)

        # 2. Language Cross-Attention (respecting text_attention_mask)
        x_mod2 = _apply_grouped_modulate(
            x, self.layer_norm_cross_attn, s2, sc2, group_spans
        )
        cross_out = self.cross_attn.forward_cross_attn(
            x_mod2, crossattn_emb, context_mask=text_attention_mask
        )
        x = _apply_grouped_gate_residual(x, cross_out, g2, group_spans)

        # 3. GPT2FeedForward MLP
        x_mod3 = _apply_grouped_modulate(
            x, self.layer_norm_mlp, s3, sc3, group_spans
        )
        mlp_out = self.mlp(x_mod3)
        x = _apply_grouped_gate_residual(x, mlp_out, g3, group_spans)

        return x, new_kv_vs
