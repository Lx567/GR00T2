# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Wan 2.1 & Wan 2.2 Causal 3D Video VAE architecture portions adapted from:
# Copyright 2024-2025 The Alibaba Wan Team Authors & NVIDIA Cosmos-Predict2.5.
# Pure-PyTorch port with zero megatron / transformer_engine / hydra dependencies.

"""Shared Wan 2.1 / Wan 2.2 Causal 3D VAE Constants, Caching, Normalization, and Patch Helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Temporal frame cache window for causal 3D convolutions (NVIDIA Wan 2.1 & Wan 2.2)
CACHE_T: int = 2

# Official 16-channel Wan 2.1 latent normalization statistics (from Cosmos-Predict2.5 wan2pt1.py)
WAN21_MEAN: Tuple[float, ...] = (
    -0.7571,
    -0.7089,
    -0.9113,
    0.1075,
    -0.1745,
    0.9653,
    -0.1517,
    1.5508,
    0.4134,
    -0.0715,
    0.5517,
    -0.3632,
    -0.1922,
    -0.9497,
    0.2503,
    -0.2921,
)
WAN21_STD: Tuple[float, ...] = (
    2.8184,
    1.4541,
    2.3275,
    2.6558,
    1.2196,
    1.7708,
    2.6052,
    2.0743,
    3.2687,
    2.1526,
    2.8652,
    1.5579,
    1.6382,
    1.1253,
    2.8251,
    1.9160,
)

# Official 48-channel Wan 2.2 latent normalization statistics (from Cosmos-Predict2.5 wan2pt2.py)
WAN22_MEAN: Tuple[float, ...] = (
    -0.2289,
    -0.0052,
    -0.1323,
    -0.2339,
    -0.2799,
    0.0174,
    0.1838,
    0.1557,
    -0.1382,
    0.0542,
    0.2813,
    0.0891,
    0.1570,
    -0.0098,
    0.0375,
    -0.1825,
    -0.2246,
    -0.1207,
    -0.0698,
    0.5109,
    0.2665,
    -0.2108,
    -0.2158,
    0.2502,
    -0.2055,
    -0.0322,
    0.1109,
    0.1567,
    -0.0729,
    0.0899,
    -0.2799,
    -0.1230,
    -0.0313,
    -0.1649,
    0.0117,
    0.0723,
    -0.2839,
    -0.2083,
    -0.0520,
    0.3748,
    0.0152,
    0.1957,
    0.1433,
    -0.2944,
    0.3573,
    -0.0548,
    -0.1681,
    -0.0667,
)
WAN22_STD: Tuple[float, ...] = (
    0.4765,
    1.0364,
    0.4514,
    1.1677,
    0.5313,
    0.4990,
    0.4818,
    0.5013,
    0.8158,
    1.0344,
    0.5894,
    1.0901,
    0.6885,
    0.6165,
    0.8454,
    0.4978,
    0.5759,
    0.3523,
    0.7135,
    0.6804,
    0.5833,
    1.4146,
    0.8986,
    0.5659,
    0.7069,
    0.5338,
    0.4889,
    0.4917,
    0.4069,
    0.4999,
    0.6866,
    0.4093,
    0.5709,
    0.6065,
    0.6415,
    0.4944,
    0.5726,
    1.2042,
    0.5458,
    1.6887,
    0.3971,
    1.0600,
    0.3943,
    0.5537,
    0.5444,
    0.4089,
    0.7468,
    0.7744,
)


def _build_norm_stats(
    default_mean: Sequence[float],
    default_std: Sequence[float],
    z_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return length-`z_dim` mean & std tensors using official stats when matching."""
    n = len(default_mean)
    if z_dim == n:
        return (
            torch.tensor(default_mean, dtype=torch.float32),
            torch.tensor(default_std, dtype=torch.float32),
        )
    if z_dim < n:
        return (
            torch.tensor(default_mean[:z_dim], dtype=torch.float32),
            torch.tensor(default_std[:z_dim], dtype=torch.float32),
        )
    mean = torch.zeros(z_dim, dtype=torch.float32)
    std = torch.ones(z_dim, dtype=torch.float32)
    mean[:n] = torch.tensor(default_mean, dtype=torch.float32)
    std[:n] = torch.tensor(default_std, dtype=torch.float32)
    return mean, std


def _load_state_dict_from_file(path: str) -> Dict[str, torch.Tensor]:
    """Load a PyTorch or Safetensors checkpoint file onto CPU."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"VAE checkpoint not found: {path}")

    if path.endswith(".safetensors"):
        try:
            from safetensors.torch import load_file as safetensors_load_file
        except ImportError as exc:
            raise ImportError(
                "safetensors is required to load .safetensors VAE checkpoints"
            ) from exc
        raw = safetensors_load_file(path, device="cpu")
    else:
        try:
            raw = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            raw = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(raw, dict):
        for container_key in ("state_dict", "model", "vae"):
            if container_key in raw and isinstance(raw[container_key], dict):
                raw = raw[container_key]
                break
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported checkpoint object type: {type(raw)}")
    return raw


def _normalize_vae_state_dict_keys(
    state_dict: Dict[str, torch.Tensor],
    target_keys: set[str],
) -> Dict[str, torch.Tensor]:
    """Strip common wrapper prefixes (`model.`, `vae.`) when they align with target keys."""
    if not state_dict:
        return state_dict
    raw_keys = set(state_dict.keys())
    if raw_keys & target_keys:
        return state_dict
    for prefix in ("model.", "vae.", "module."):
        if all(k.startswith(prefix) for k in state_dict):
            stripped = {k[len(prefix) :]: v for k, v in state_dict.items()}
            if set(stripped.keys()) & target_keys:
                return stripped
    return state_dict


# =============================================================================
# Streaming Cache & Core Causal 3D Primitives (Shared by Wan 2.1 & Wan 2.2)
# =============================================================================


@dataclass
class VAEStreamingCache:
    """Stateful CACHE_T=2 causal feature cache for streaming video encode/decode."""

    feat_map: List[Optional[Any]] = field(default_factory=list)
    step: int = 0
    mode: str = "encode"

    def __len__(self) -> int:
        return len(self.feat_map)

    def reset(self) -> None:
        self.feat_map = [None] * len(self.feat_map)
        self.step = 0


class Wan21CausalConv3d(nn.Conv3d):
    """Causal 3D convolution with left-only temporal padding and CACHE_T=2 streaming.

    Exact port of `CausalConv3d` from NVIDIA Cosmos-Predict2.5 (`wan2pt1.py` / `wan2pt2.py`).
    Preserves `nn.Conv3d` parameter names (`weight`, `bias`) for exact checkpoint compatibility.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._padding: Tuple[int, int, int, int, int, int] = (
            self.padding[2],
            self.padding[2],
            self.padding[1],
            self.padding[1],
            2 * self.padding[0],
            0,
        )
        self.padding = (0, 0, 0)

    def forward(
        self,
        x: torch.Tensor,
        cache_x: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(device=x.device, dtype=x.dtype)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        x = F.pad(x, padding)
        return super().forward(x)


# Backwards-compatible public alias expected by groot2.models.__init__ and downstream callers
CausalConv3d = Wan21CausalConv3d


class WanRMSNorm(nn.Module):
    """Channel-first RMS normalization matching `RMS_norm` in NVIDIA Wan 2.1 / Wan 2.2."""

    def __init__(
        self,
        dim: int,
        channel_first: bool = True,
        images: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias: Union[nn.Parameter, float] = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=(1 if self.channel_first else -1)) * self.scale * self.gamma + self.bias


RMS_norm = WanRMSNorm


class WanUpsample(nn.Upsample):
    """Nearest-neighbor upsample with FP32 cast for BF16 compatibility (exact Wan port)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type_as(x)


def count_conv3d(model: nn.Module) -> int:
    """Count `Wan21CausalConv3d` modules to size a streaming `feat_cache` buffer."""
    count = 0
    for module in model.modules():
        if isinstance(module, Wan21CausalConv3d):
            count += 1
    return count


def _causal_cache_conv(
    layer: Wan21CausalConv3d,
    x: torch.Tensor,
    feat_cache: Optional[List[Optional[Any]]],
    feat_idx: List[int],
) -> torch.Tensor:
    """Apply a causal 3D convolution while maintaining a rolling CACHE_T=2 history."""
    if feat_cache is None:
        return layer(x)
    idx = feat_idx[0]
    cache_x = x[:, :, -CACHE_T:, :, :].clone()
    if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
        prev = feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(device=cache_x.device, dtype=cache_x.dtype)
        cache_x = torch.cat([prev, cache_x], dim=2)
    x = layer(x, feat_cache[idx])
    feat_cache[idx] = cache_x
    feat_idx[0] += 1
    return x


def _pad_temporal_causal(
    x: torch.Tensor,
    temporal_window: int,
    has_first_frame: bool,
    pad_temporal: bool,
) -> torch.Tensor:
    """Validate or causally pad temporal length to a valid Wan temporal chunk size."""
    t = x.shape[2]
    if has_first_frame:
        rem = (t - 1) % temporal_window
    else:
        rem = t % temporal_window
    if rem == 0:
        return x
    if not pad_temporal:
        expected = f"1 + k*{temporal_window}" if has_first_frame else f"k*{temporal_window}"
        raise ValueError(
            f"Wan VAE expects temporal length {expected}, got T={t}. "
            f"Pass pad_temporal=True to enable causal last-frame padding."
        )
    pad_len = temporal_window - rem
    last_frame = x[:, :, -1:, :, :].expand(-1, -1, pad_len, -1, -1)
    return torch.cat([x, last_frame], dim=2)


# =============================================================================
# Wan 2.2 Spatial 2x2 Patchify / Unpatchify & Pure-Tensor DiT Latent Helpers
# =============================================================================


def patchify_spatial_2d(x: torch.Tensor, patch_size: int = 2) -> torch.Tensor:
    """Exact Wan 2.2 spatial patchify: `b c f (h q) (w r) -> b (c r q) f h w`.

    Matches `wan2pt2.py::patchify` bit-for-bit (note `r` precedes `q` in channel order).
    """
    if patch_size == 1:
        return x
    q = r = patch_size
    if x.dim() == 4:
        b, c, h_full, w_full = x.shape
        if h_full % q != 0 or w_full % r != 0:
            raise ValueError(f"Spatial dims ({h_full}, {w_full}) must be divisible by {patch_size}")
        h, w = h_full // q, w_full // r
        return x.view(b, c, h, q, w, r).permute(0, 1, 5, 3, 2, 4).contiguous().view(b, c * r * q, h, w)
    if x.dim() == 5:
        b, c, f, h_full, w_full = x.shape
        if h_full % q != 0 or w_full % r != 0:
            raise ValueError(f"Spatial dims ({h_full}, {w_full}) must be divisible by {patch_size}")
        h, w = h_full // q, w_full // r
        return (
            x.view(b, c, f, h, q, w, r)
            .permute(0, 1, 6, 4, 2, 3, 5)
            .contiguous()
            .view(b, c * r * q, f, h, w)
        )
    raise ValueError(f"Expected 4D or 5D tensor, got shape {tuple(x.shape)}")


def unpatchify_spatial_2d(x: torch.Tensor, patch_size: int = 2) -> torch.Tensor:
    """Exact Wan 2.2 spatial unpatchify: `b (c r q) f h w -> b c f (h q) (w r)`."""
    if patch_size == 1:
        return x
    q = r = patch_size
    if x.dim() == 4:
        b, c_all, h, w = x.shape
        c = c_all // (r * q)
        return x.view(b, c, r, q, h, w).permute(0, 1, 4, 3, 5, 2).contiguous().view(b, c, h * q, w * r)
    if x.dim() == 5:
        b, c_all, f, h, w = x.shape
        c = c_all // (r * q)
        return (
            x.view(b, c, r, q, f, h, w)
            .permute(0, 1, 4, 5, 3, 6, 2)
            .contiguous()
            .view(b, c, f, h * q, w * r)
        )
    raise ValueError(f"Expected 4D or 5D tensor, got shape {tuple(x.shape)}")


def patchify_latents(
    z_latents: torch.Tensor,
    patch_spatial: int = 2,
    patch_temporal: int = 1,
) -> torch.Tensor:
    """Pure-tensor spatial/temporal patchification of VAE latents (zero trainable weights).

    Supports:
    - 6D `[B, V, T_lat, C_lat, H_lat, W_lat]` -> `[B, V, (T_lat/pt)*(H_lat/ps)*(W_lat/ps), C_lat*pt*ps*ps]`
    - 5D `[B, C_lat, T_lat, H_lat, W_lat]` -> `[B, (T_lat/pt)*(H_lat/ps)*(W_lat/ps), C_lat*pt*ps*ps]`
    """
    ps = patch_spatial
    pt = patch_temporal
    if z_latents.dim() == 6:
        b, v, t_lat, c_lat, h_lat, w_lat = z_latents.shape
        if t_lat % pt != 0 or h_lat % ps != 0 or w_lat % ps != 0:
            raise ValueError(
                f"Latent dims (T={t_lat}, H={h_lat}, W={w_lat}) not divisible by (pt={pt}, ps={ps})"
            )
        gt, gh, gw = t_lat // pt, h_lat // ps, w_lat // ps
        x = z_latents.view(b, v, gt, pt, c_lat, gh, ps, gw, ps)
        x = x.permute(0, 1, 2, 5, 7, 4, 3, 6, 8).contiguous()
        return x.view(b, v, gt * gh * gw, c_lat * pt * ps * ps)
    if z_latents.dim() == 5:
        b, c_lat, t_lat, h_lat, w_lat = z_latents.shape
        if t_lat % pt != 0 or h_lat % ps != 0 or w_lat % ps != 0:
            raise ValueError(
                f"Latent dims (T={t_lat}, H={h_lat}, W={w_lat}) not divisible by (pt={pt}, ps={ps})"
            )
        gt, gh, gw = t_lat // pt, h_lat // ps, w_lat // ps
        x = z_latents.view(b, c_lat, gt, pt, gh, ps, gw, ps)
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous()
        return x.view(b, gt * gh * gw, c_lat * pt * ps * ps)
    raise ValueError(f"Expected 5D or 6D latent tensor, got shape {tuple(z_latents.shape)}")


def unpatchify_latents(
    patches: torch.Tensor,
    grid_t: int,
    grid_h: int,
    grid_w: int,
    channels: int,
    patch_spatial: int = 2,
    patch_temporal: int = 1,
    num_cameras: Optional[int] = None,
) -> torch.Tensor:
    """Exact pure-tensor inverse of `patchify_latents`."""
    ps = patch_spatial
    pt = patch_temporal
    if patches.dim() == 4:
        b, v, _, _ = patches.shape
        x = patches.view(b, v, grid_t, grid_h, grid_w, channels, pt, ps, ps)
        x = x.permute(0, 1, 2, 6, 5, 3, 7, 4, 8).contiguous()
        return x.view(b, v, grid_t * pt, channels, grid_h * ps, grid_w * ps)
    if patches.dim() == 3:
        b = patches.shape[0]
        if num_cameras is not None:
            x = patches.view(b, num_cameras, grid_t, grid_h, grid_w, channels, pt, ps, ps)
            x = x.permute(0, 1, 2, 6, 5, 3, 7, 4, 8).contiguous()
            return x.view(b, num_cameras, grid_t * pt, channels, grid_h * ps, grid_w * ps)
        x = patches.view(b, grid_t, grid_h, grid_w, channels, pt, ps, ps)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return x.view(b, channels, grid_t * pt, grid_h * ps, grid_w * ps)
    raise ValueError(f"Expected 3D or 4D patch tensor, got shape {tuple(patches.shape)}")
