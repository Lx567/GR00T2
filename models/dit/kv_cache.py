"""Pure-PyTorch Rolling KV Cache & Global 3D VideoSeqPos Tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Pure-PyTorch Rolling KV Cache & VideoSeqPos (from cosmos-predict2.5/kv_cache.py)
# ---------------------------------------------------------------------------


@dataclass
class KVCacheConfig:
    run_with_kv: bool = False
    store_kv: bool = False
    current_idx: int = 0
    recompute_cross_attn_kv: bool = False


class AttentionOpWithKVCache(nn.Module):
    """Rolling per-frame KV cache wrapper around any `(q, k, v, attn_mask=None)` attention op."""

    def __init__(self, attn_op: Any, max_cache_size: Optional[int] = None) -> None:
        super().__init__()
        self.attn_op = attn_op
        self.reset_kv_cache(max_cache_size=max_cache_size)

    def reset_kv_cache(self, max_cache_size: Optional[int] = None) -> None:
        self.start_idx = 0
        cap = max_cache_size if max_cache_size is not None else 4096
        self.k_cache: List[Optional[torch.Tensor]] = [None] * cap
        self.v_cache: List[Optional[torch.Tensor]] = [None] * cap
        self.max_cache_size = max_cache_size

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        kv_cache_cfg: KVCacheConfig,
        **kwargs: Any,
    ) -> torch.Tensor:
        idx = int(kv_cache_cfg.current_idx)
        if idx >= len(self.k_cache):
            extend = idx - len(self.k_cache) + 64
            self.k_cache.extend([None] * extend)
            self.v_cache.extend([None] * extend)

        if kv_cache_cfg.store_kv:
            self.k_cache[idx] = k.detach()
            self.v_cache[idx] = v.detach()

        if kv_cache_cfg.run_with_kv and idx > 0:
            hist_k = self.k_cache[self.start_idx : idx]
            hist_v = self.v_cache[self.start_idx : idx]
            assert not any(t is None for t in hist_k), "Missing cached K frames"
            assert not any(t is None for t in hist_v), "Missing cached V frames"
            k_out = torch.cat([*hist_k, k], dim=1)  # type: ignore[list-item]
            v_out = torch.cat([*hist_v, v], dim=1)  # type: ignore[list-item]
        else:
            k_out, v_out = k, v

        if kv_cache_cfg.run_with_kv and self.max_cache_size is not None:
            self.start_idx = max(0, idx - self.max_cache_size)

        return self.attn_op(q, k_out, v_out, **kwargs)


class VideoSeqPos:
    """Flattened 3D grid positions `(pos_t, pos_h, pos_w)` for globally aligned streaming RoPE."""

    def __init__(
        self,
        T: int,
        H: int,
        W: int,
        pos_h: Optional[torch.Tensor] = None,
        pos_w: Optional[torch.Tensor] = None,
        pos_t: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.T = T
        self.H = H
        self.W = W
        if pos_h is not None and pos_w is not None and pos_t is not None:
            self.pos_h = pos_h.to(dtype=torch.long)
            self.pos_w = pos_w.to(dtype=torch.long)
            self.pos_t = pos_t.to(dtype=torch.long)
            return
        dev = device or torch.device("cpu")
        t = torch.arange(self.T, device=dev, dtype=torch.long)
        h = torch.arange(self.H, device=dev, dtype=torch.long)
        w = torch.arange(self.W, device=dev, dtype=torch.long)
        pt, ph, pw = torch.meshgrid(t, h, w, indexing="ij")
        self.pos_t = pt.reshape(-1)
        self.pos_h = ph.reshape(-1)
        self.pos_w = pw.reshape(-1)

    def size(self) -> int:
        return int(self.pos_h.numel())

    def frame(self, t_idx: int) -> "VideoSeqPos":
        t_idx = int(t_idx)
        if t_idx < 0 or t_idx >= self.T:
            raise IndexError(f"t_idx out of range: {t_idx} (valid [0, {self.T}))")
        per_frame = self.H * self.W
        start = t_idx * per_frame
        end = start + per_frame
        return VideoSeqPos(
            T=1,
            H=self.H,
            W=self.W,
            pos_h=self.pos_h[start:end],
            pos_w=self.pos_w[start:end],
            pos_t=self.pos_t[start:end],
        )
