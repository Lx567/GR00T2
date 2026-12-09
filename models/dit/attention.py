"""Cosmos-Predict2.5 Asymmetric Shared Attention, Grouped AdaLN Modulators, and 32k Packed Masks."""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F

from groot2.configs.model_config import GR00T2Config
from groot2.models.dit.kv_cache import AttentionOpWithKVCache, KVCacheConfig
from groot2.models.dit.layers import (
    RMSNorm,
    _apply_grouped_gate_residual,
    _apply_grouped_modulate,
    apply_rotary_pos_emb,
)
from groot2.models.encoders import SequenceLayout

# ---------------------------------------------------------------------------
# Packed-Sequence Asymmetric Mask Helpers
# ---------------------------------------------------------------------------


def build_packed_asymmetric_mask(
    sample_ids: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    is_action_mask: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build block-diagonal boolean attention mask `[B, 1, N, N]` for 32k packed sequences.

    Enforces BOTH:
      1. Cross-sample isolation (`sample_ids[i] == sample_ids[j]` and valid `>= 0`).
      2. GR00T 2 asymmetric masking rule (`video+state` tokens NEVER attend to `action` tokens;
         `action` tokens attend to all `video+state+action` tokens within their own sample).
    """
    if sample_ids is None:
        if cu_seqlens is None:
            raise ValueError("Provide either `sample_ids` or `cu_seqlens`")
        cu = cu_seqlens.to(dtype=torch.long)
        total_len = int(seq_len) if seq_len is not None else int(cu[-1].item())
        dev = device or cu.device
        sid = torch.full((1, total_len), -1, dtype=torch.long, device=dev)
        for s_idx in range(cu.numel() - 1):
            start = int(cu[s_idx].item())
            end = min(int(cu[s_idx + 1].item()), total_len)
            if end > start:
                sid[0, start:end] = s_idx
        sample_ids = sid
    elif sample_ids.dim() == 1:
        sample_ids = sample_ids.unsqueeze(0)

    # Same-sample & non-padding mask: [B, N, N]
    valid_k = sample_ids >= 0
    same_sample = (sample_ids.unsqueeze(2) == sample_ids.unsqueeze(1)) & valid_k.unsqueeze(1)

    if is_action_mask is not None:
        act = is_action_mask.to(device=sample_ids.device, dtype=torch.bool)
        if act.dim() == 1:
            act = act.unsqueeze(0).expand_as(sample_ids)
        # Video/state query (act == False) cannot attend to action key (act == True)
        allowed_modality = act.unsqueeze(2) | (~act.unsqueeze(1))
        mask = same_sample & allowed_modality
    else:
        mask = same_sample

    # Ensure padded query rows have diagonal unmasked to prevent NaN in softmax
    empty_rows = ~mask.any(dim=-1, keepdim=True)
    if empty_rows.any():
        eye = torch.eye(mask.shape[-1], dtype=torch.bool, device=mask.device).unsqueeze(0)
        mask = mask | (empty_rows & eye)

    return mask.unsqueeze(1)


# ---------------------------------------------------------------------------
# Exact Cosmos-Predict2.5 Attention (Shared Self-Attn + K/V Cache + Cross-Attn)
# ---------------------------------------------------------------------------


class CosmosAttention(nn.Module):
    """Exact Cosmos-Predict2.5 Attention (`q_proj, k_proj, v_proj, output_proj`, `bias=False`, QK-RMSNorm).

    Supports:
    - Self-attention with 3D RoPE on video tokens and GR00T 2 asymmetric video+state vs action masking.
    - Exact video+state K/V caching (`mode="joint"` caches `(K_vs, V_vs)`; `mode="action_only_cached"`
      runs ONLY action tokens attending to `[cached_K_vs, K_a]` and `[cached_V_vs, V_a]`).
    - Cross-attention with `context_dim=1024` (Cosmos-Predict2.5) and exact boolean `context_mask`
      (zero cross-attention to text PAD tokens!).
    - Packed variable-length block-diagonal attention masks (`attention_mask`).
    """

    def __init__(
        self,
        query_dim: int,
        context_dim: Optional[int] = None,
        n_heads: int = 16,
        head_dim: int = 128,
        dropout: float = 0.0,
        use_qk_norm: bool = True,
        use_wan_fp32_strategy: bool = True,
    ) -> None:
        super().__init__()
        self.is_selfattn = context_dim is None
        self.query_dim = query_dim
        self.context_dim = query_dim if context_dim is None else context_dim
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.inner_dim = n_heads * head_dim
        self.attn_dropout = dropout
        self.use_qk_norm = use_qk_norm
        self.use_wan_fp32_strategy = use_wan_fp32_strategy

        self.q_proj = nn.Linear(query_dim, self.inner_dim, bias=False)
        self.q_norm: nn.Module = RMSNorm(head_dim, eps=1e-6) if use_qk_norm else nn.Identity()

        self.k_proj = nn.Linear(self.context_dim, self.inner_dim, bias=False)
        self.k_norm: nn.Module = RMSNorm(head_dim, eps=1e-6) if use_qk_norm else nn.Identity()

        self.v_proj = nn.Linear(self.context_dim, self.inner_dim, bias=False)
        self.v_norm: nn.Module = nn.Identity()

        self.output_proj = nn.Linear(self.inner_dim, query_dim, bias=False)
        self.output_dropout = nn.Dropout(dropout) if dropout > 1e-4 else nn.Identity()

        # Telemetry counters for verifying 4v4a / 2v4a / 2v2a / 1v2a schedules
        self.joint_pass_count: int = 0
        self.cached_pass_count: int = 0

        self.init_weights()

    def init_weights(self) -> None:
        std_q = 1.0 / math.sqrt(self.query_dim)
        nn.init.trunc_normal_(self.q_proj.weight, std=std_q, a=-3 * std_q, b=3 * std_q)
        std_c = 1.0 / math.sqrt(self.context_dim)
        nn.init.trunc_normal_(self.k_proj.weight, std=std_c, a=-3 * std_c, b=3 * std_c)
        nn.init.trunc_normal_(self.v_proj.weight, std=std_c, a=-3 * std_c, b=3 * std_c)
        std_o = 1.0 / math.sqrt(self.inner_dim)
        nn.init.trunc_normal_(self.output_proj.weight, std=std_o, a=-3 * std_o, b=3 * std_o)
        for layer in (self.q_norm, self.k_norm):
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()

    def _proj_bshd(
        self,
        x_q: torch.Tensor,
        x_kv: torch.Tensor,
        rope_emb: Optional[torch.Tensor] = None,
        rope_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, sq, _ = x_q.shape
        sk = x_kv.shape[1]
        q = self.q_proj(x_q).view(bsz, sq, self.n_heads, self.head_dim)
        k = self.k_proj(x_kv).view(bsz, sk, self.n_heads, self.head_dim)
        v = self.v_proj(x_kv).view(bsz, sk, self.n_heads, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)
        v = self.v_norm(v)

        if self.is_selfattn and rope_emb is not None and rope_emb.shape[0] > 0:
            n_rot = min(
                rope_emb.shape[0],
                rope_len if rope_len is not None else min(sq, sk),
            )
            if n_rot > 0:
                freqs = rope_emb[:n_rot]
                if n_rot == sq:
                    q = apply_rotary_pos_emb(q, freqs, tensor_format="bshd", use_fp32=self.use_wan_fp32_strategy)
                else:
                    q_rot = apply_rotary_pos_emb(
                        q[:, :n_rot], freqs, tensor_format="bshd", use_fp32=self.use_wan_fp32_strategy
                    )
                    q = torch.cat([q_rot, q[:, n_rot:]], dim=1)

                if n_rot == sk:
                    k = apply_rotary_pos_emb(k, freqs, tensor_format="bshd", use_fp32=self.use_wan_fp32_strategy)
                else:
                    k_rot = apply_rotary_pos_emb(
                        k[:, :n_rot], freqs, tensor_format="bshd", use_fp32=self.use_wan_fp32_strategy
                    )
                    k = torch.cat([k_rot, k[:, n_rot:]], dim=1)

        return q, k, v

    def _sdpa_bshd(
        self,
        q_bshd: torch.Tensor,
        k_bshd: torch.Tensor,
        v_bshd: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_bhsd = q_bshd.transpose(1, 2)
        k_bhsd = k_bshd.transpose(1, 2)
        v_bhsd = v_bshd.transpose(1, 2)
        out_bhsd = F.scaled_dot_product_attention(
            q_bhsd,
            k_bhsd,
            v_bhsd,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        return out_bhsd.transpose(1, 2).contiguous().view(q_bshd.shape[0], q_bshd.shape[1], self.inner_dim)

    def forward_cross_attn(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Cross-attention with optional boolean `context_mask` (`[B, L_ctx]`, True=valid, False=PAD)."""
        q, k, v = self._proj_bshd(x, context, rope_emb=None)
        sdpa_mask: Optional[torch.Tensor] = None
        if context_mask is not None:
            cm = context_mask.to(device=x.device, dtype=torch.bool)
            if cm.dim() == 2:
                # Guard against all-False rows to avoid NaN softmax
                all_false = ~cm.any(dim=-1, keepdim=True)
                if all_false.any():
                    cm = cm.clone()
                    cm[all_false.squeeze(-1), 0] = True
                sdpa_mask = cm[:, None, None, :]  # [B, 1, 1, L_ctx]
            elif cm.dim() == 4:
                sdpa_mask = cm
        out = self._sdpa_bshd(q, k, v, attn_mask=sdpa_mask)
        return self.output_dropout(self.output_proj(out))

    def forward_self_attn_joint(
        self,
        x: torch.Tensor,
        n_video_tokens: int,
        n_vs_tokens: int,
        rope_emb: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        packed_mode: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Joint self-attention enforcing GR00T 2 asymmetric masking and caching `(K_vs, V_vs)`.

        - Video + State (`0 : n_vs`) attend ONLY to Video + State (`0 : n_vs`).
        - Action (`n_vs : N`) attends to ALL tokens (`0 : N`).
        - In `packed_mode=True` (32k variable-length packed batch), uses `attention_mask`
          directly over the interleaved sequence!
        """
        self.joint_pass_count += 1
        total_len = x.shape[1]

        if packed_mode:
            q, k, v = self._proj_bshd(x, x, rope_emb=rope_emb, rope_len=n_video_tokens)
            out = self._sdpa_bshd(q, k, v, attn_mask=attention_mask)
            k_vs = k[:, :n_vs_tokens].transpose(1, 2).contiguous()
            v_vs = v[:, :n_vs_tokens].transpose(1, 2).contiguous()
            return self.output_dropout(self.output_proj(out)), (k_vs, v_vs)

        has_action = total_len > n_vs_tokens
        x_vs = x[:, :n_vs_tokens, :]
        q_vs, k_vs_bshd, v_vs_bshd = self._proj_bshd(
            x_vs, x_vs, rope_emb=rope_emb, rope_len=n_video_tokens
        )

        vs_mask = None
        if attention_mask is not None and attention_mask.shape[-1] >= n_vs_tokens:
            vs_mask = attention_mask[..., :n_vs_tokens, :n_vs_tokens]

        y_vs = self._sdpa_bshd(q_vs, k_vs_bshd, v_vs_bshd, attn_mask=vs_mask)
        # Store K/V cache in [B, H, N_vs, head_dim] layout (detached during inference, graph kept if needed)
        k_vs_cache = k_vs_bshd.transpose(1, 2).contiguous()
        v_vs_cache = v_vs_bshd.transpose(1, 2).contiguous()

        if not has_action:
            return self.output_dropout(self.output_proj(y_vs)), (k_vs_cache, v_vs_cache)

        x_a = x[:, n_vs_tokens:, :]
        q_a, k_a_bshd, v_a_bshd = self._proj_bshd(x_a, x_a, rope_emb=None)

        k_all = torch.cat([k_vs_bshd, k_a_bshd], dim=1)
        v_all = torch.cat([v_vs_bshd, v_a_bshd], dim=1)

        a_mask = None
        if attention_mask is not None and attention_mask.shape[-1] == total_len:
            a_mask = attention_mask[..., n_vs_tokens:, :]

        y_a = self._sdpa_bshd(q_a, k_all, v_all, attn_mask=a_mask)
        combined = torch.cat([y_vs, y_a], dim=1)
        return self.output_dropout(self.output_proj(combined)), (k_vs_cache, v_vs_cache)

    def forward_self_attn_action_only_cached(
        self,
        x_a: torch.Tensor,
        cached_kv_vs: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """TRUE action-only cached self-attention: ZERO video/state compute!

        Runs projections, QK-norm, SDPA, and output_proj STRICTLY on action tokens `x_a`,
        attending to `[cached_K_vs, K_a]` and `[cached_V_vs, V_a]`.
        """
        self.cached_pass_count += 1
        k_vs_bhsd, v_vs_bhsd = cached_kv_vs
        # Convert cached [B, H, N_vs, head_dim] -> [B, N_vs, H, head_dim]
        k_vs_bshd = k_vs_bhsd.transpose(1, 2)
        v_vs_bshd = v_vs_bhsd.transpose(1, 2)

        q_a, k_a_bshd, v_a_bshd = self._proj_bshd(x_a, x_a, rope_emb=None)
        k_all = torch.cat([k_vs_bshd, k_a_bshd], dim=1)
        v_all = torch.cat([v_vs_bshd, v_a_bshd], dim=1)

        a_mask = None
        if attention_mask is not None:
            n_vs = k_vs_bshd.shape[1]
            n_a = x_a.shape[1]
            if attention_mask.shape[-2] == n_a and attention_mask.shape[-1] == n_vs + n_a:
                a_mask = attention_mask
            elif attention_mask.shape[-2] == n_vs + n_a and attention_mask.shape[-1] == n_vs + n_a:
                a_mask = attention_mask[..., n_vs:, :]

        y_a = self._sdpa_bshd(q_a, k_all, v_all, attn_mask=a_mask)
        return self.output_dropout(self.output_proj(y_a)), cached_kv_vs

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        rope_emb: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Standard Cosmos-Predict2.5 self- or cross-attention forward pass."""
        if not self.is_selfattn:
            assert context is not None
            return self.forward_cross_attn(x, context, context_mask=context_mask)
        q, k, v = self._proj_bshd(x, x, rope_emb=rope_emb)
        out = self._sdpa_bshd(q, k, v, attn_mask=None)
        return self.output_dropout(self.output_proj(out))
