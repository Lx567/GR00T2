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

"""Pure-PyTorch NVIDIA Wan 2.2 Turbo Causal 3D Video VAE (4x Temporal, 16x16 Spatial, z_dim=48)."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from groot2.models.vae.common import (
    CACHE_T,
    WAN22_MEAN,
    WAN22_STD,
    VAEStreamingCache,
    Wan21CausalConv3d,
    WanRMSNorm,
    WanUpsample,
    _build_norm_stats,
    _causal_cache_conv,
    _load_state_dict_from_file,
    _normalize_vae_state_dict_keys,
    _pad_temporal_causal,
    count_conv3d,
    patchify_spatial_2d,
    unpatchify_spatial_2d,
)
from groot2.models.vae.wan21 import Wan21AttentionBlock, Wan21ResidualBlock

# =============================================================================
# Real NVIDIA Wan 2.2 Turbo Causal 3D Video VAE (4x Temporal, 16x16 Spatial, z_dim=48)
# Exact state_dict parity with Cosmos-Predict2.5 `wan2pt2.py::WanVAE_`
# =============================================================================


class AvgDown3D(nn.Module):
    """Channel-grouped spatiotemporal average-pooling shortcut matching `wan2pt2.py::AvgDown3D`."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        factor_t: int,
        factor_s: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        if (in_channels * self.factor) % out_channels != 0:
            raise ValueError(
                f"AvgDown3D requires (in_channels * factor) % out_channels == 0, "
                f"got ({in_channels} * {self.factor}) % {out_channels}"
            )
        self.group_size = (in_channels * self.factor) // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        b, c, t, h, w = x.shape
        x = x.view(
            b,
            c,
            t // self.factor_t,
            self.factor_t,
            h // self.factor_s,
            self.factor_s,
            w // self.factor_s,
            self.factor_s,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(
            b,
            c * self.factor,
            t // self.factor_t,
            h // self.factor_s,
            w // self.factor_s,
        )
        x = x.view(
            b,
            self.out_channels,
            self.group_size,
            t // self.factor_t,
            h // self.factor_s,
            w // self.factor_s,
        )
        return x.mean(dim=2)


class DupUp3D(nn.Module):
    """Channel-duplicating spatiotemporal upsample shortcut matching `wan2pt2.py::DupUp3D`."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        factor_t: int,
        factor_s: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        if (out_channels * self.factor) % in_channels != 0:
            raise ValueError(
                f"DupUp3D requires (out_channels * factor) % in_channels == 0, "
                f"got ({out_channels} * {self.factor}) % {in_channels}"
            )
        self.repeats = (out_channels * self.factor) // in_channels

    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(
            x.size(0),
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            x.size(2),
            x.size(3),
            x.size(4),
        )
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(
            x.size(0),
            self.out_channels,
            x.size(2) * self.factor_t,
            x.size(4) * self.factor_s,
            x.size(6) * self.factor_s,
        )
        if first_chunk:
            x = x[:, :, self.factor_t - 1 :, :, :]
        return x


class Wan22Resample(nn.Module):
    """Spatiotemporal 2D/3D resample block matching `wan2pt2.py::Resample` (keeps `dim` channels on upsample)."""

    def __init__(self, dim: int, mode: str) -> None:
        if mode not in ("none", "upsample2d", "upsample3d", "downsample2d", "downsample3d"):
            raise ValueError(f"Unsupported Wan22Resample mode: {mode}")
        super().__init__()
        self.dim = dim
        self.mode = mode

        if mode == "upsample2d":
            self.resample: nn.Module = nn.Sequential(
                WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
            self.time_conv = Wan21CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2)),
            )
        elif mode == "downsample3d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2)),
            )
            self.time_conv = Wan21CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: Optional[List[Optional[Any]]] = None,
        feat_idx: Optional[List[int]] = None,
    ) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        b, c, t, h, w = x.size()
        if self.mode == "upsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = "Rep"
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -CACHE_T:, :, :].clone()
                    if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx] != "Rep":
                        prev = (
                            feat_cache[idx][:, :, -1, :, :]
                            .unsqueeze(2)
                            .to(device=cache_x.device, dtype=cache_x.dtype)
                        )
                        cache_x = torch.cat([prev, cache_x], dim=2)
                    if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx] == "Rep":
                        cache_x = torch.cat([torch.zeros_like(cache_x), cache_x], dim=2)
                    if feat_cache[idx] == "Rep":
                        x = self.time_conv(x)
                    else:
                        x = self.time_conv(x, feat_cache[idx])
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1

                    x = x.reshape(b, 2, c, t, h, w)
                    x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)
                    x = x.reshape(b, c, t * 2, h, w)

        t = x.shape[2]
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, h, w)
        x = self.resample(x)
        c_out, h_out, w_out = x.shape[1], x.shape[2], x.shape[3]
        x = x.view(b, t, c_out, h_out, w_out).permute(0, 2, 1, 3, 4).contiguous()

        if self.mode == "downsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x.clone()
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -1:, :, :].clone()
                    prev = feat_cache[idx][:, :, -1:, :, :].to(device=x.device, dtype=x.dtype)
                    x = self.time_conv(torch.cat([prev, x], dim=2))
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
        return x


class Wan22DownResidualBlock(nn.Module):
    """Encoder stage block with `AvgDown3D` residual shortcut matching `wan2pt2.py::Down_ResidualBlock`."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float,
        mult: int,
        temperal_downsample: bool = False,
        down_flag: bool = False,
    ) -> None:
        super().__init__()
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )

        downsamples: List[nn.Module] = []
        for _ in range(mult):
            downsamples.append(Wan21ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim

        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            downsamples.append(Wan22Resample(out_dim, mode=mode))

        self.downsamples = nn.Sequential(*downsamples)

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: Optional[List[Optional[Any]]] = None,
        feat_idx: Optional[List[int]] = None,
    ) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        x_copy = x.clone()
        for module in self.downsamples:
            x = module(x, feat_cache, feat_idx)
        return x + self.avg_shortcut(x_copy)


class Wan22UpResidualBlock(nn.Module):
    """Decoder stage block with `DupUp3D` residual shortcut matching `wan2pt2.py::Up_ResidualBlock`."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float,
        mult: int,
        temperal_upsample: bool = False,
        up_flag: bool = False,
    ) -> None:
        super().__init__()
        if up_flag:
            self.avg_shortcut: Optional[DupUp3D] = DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2 if up_flag else 1,
            )
        else:
            self.avg_shortcut = None

        upsamples: List[nn.Module] = []
        for _ in range(mult):
            upsamples.append(Wan21ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim

        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            upsamples.append(Wan22Resample(out_dim, mode=mode))

        self.upsamples = nn.Sequential(*upsamples)

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: Optional[List[Optional[Any]]] = None,
        feat_idx: Optional[List[int]] = None,
        first_chunk: bool = False,
    ) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        x_main = x.clone()
        for module in self.upsamples:
            x_main = module(x_main, feat_cache, feat_idx)
        if self.avg_shortcut is not None:
            x_shortcut = self.avg_shortcut(x, first_chunk)
            return x_main + x_shortcut
        return x_main


class Wan22Encoder3d(nn.Module):
    """Wan 2.2 Causal 3D Encoder (12-ch 2x2-patchified input) matching `wan2pt2.py::Encoder3d`."""

    def __init__(
        self,
        dim: int = 160,
        z_dim: int = 96,
        dim_mult: Sequence[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        attn_scales: Sequence[float] = (),
        temperal_downsample: Sequence[bool] = (False, True, True),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if len(temperal_downsample) != len(dim_mult) - 1:
            raise ValueError(
                f"Expected len(temperal_downsample) == len(dim_mult) - 1, got "
                f"{len(temperal_downsample)} vs {len(dim_mult) - 1}"
            )
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = list(dim_mult)
        self.num_res_blocks = num_res_blocks
        self.attn_scales = list(attn_scales)
        self.temperal_downsample = list(temperal_downsample)

        dims = [dim * u for u in [1] + list(dim_mult)]

        self.conv1 = Wan21CausalConv3d(12, dims[0], 3, padding=1)

        downsamples: List[nn.Module] = []
        out_dim = dims[0]
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_down_flag = temperal_downsample[i] if i < len(temperal_downsample) else False
            downsamples.append(
                Wan22DownResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks,
                    temperal_downsample=t_down_flag,
                    down_flag=i != len(dim_mult) - 1,
                )
            )
        self.downsamples = nn.Sequential(*downsamples)

        self.middle = nn.Sequential(
            Wan21ResidualBlock(out_dim, out_dim, dropout),
            Wan21AttentionBlock(out_dim),
            Wan21ResidualBlock(out_dim, out_dim, dropout),
        )

        self.head = nn.Sequential(
            WanRMSNorm(out_dim, images=False),
            nn.SiLU(),
            Wan21CausalConv3d(out_dim, z_dim, 3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: Optional[List[Optional[Any]]] = None,
        feat_idx: Optional[List[int]] = None,
    ) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        x = _causal_cache_conv(self.conv1, x, feat_cache, feat_idx)

        for layer in self.downsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.middle:
            if isinstance(layer, Wan21ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.head:
            if isinstance(layer, Wan21CausalConv3d) and feat_cache is not None:
                x = _causal_cache_conv(layer, x, feat_cache, feat_idx)
            else:
                x = layer(x)
        return x


class Wan22Decoder3d(nn.Module):
    """Wan 2.2 Causal 3D Decoder (outputs 12-ch 2x2-patchified RGB) matching `wan2pt2.py::Decoder3d`."""

    def __init__(
        self,
        dim: int = 256,
        z_dim: int = 48,
        dim_mult: Sequence[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        attn_scales: Sequence[float] = (),
        temperal_upsample: Sequence[bool] = (True, True, False),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if len(temperal_upsample) != len(dim_mult) - 1:
            raise ValueError(
                f"Expected len(temperal_upsample) == len(dim_mult) - 1, got "
                f"{len(temperal_upsample)} vs {len(dim_mult) - 1}"
            )
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = list(dim_mult)
        self.num_res_blocks = num_res_blocks
        self.attn_scales = list(attn_scales)
        self.temperal_upsample = list(temperal_upsample)

        dims = [dim * u for u in [dim_mult[-1]] + list(dim_mult)[::-1]]

        self.conv1 = Wan21CausalConv3d(z_dim, dims[0], 3, padding=1)

        self.middle = nn.Sequential(
            Wan21ResidualBlock(dims[0], dims[0], dropout),
            Wan21AttentionBlock(dims[0]),
            Wan21ResidualBlock(dims[0], dims[0], dropout),
        )

        upsamples: List[nn.Module] = []
        out_dim = dims[0]
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_up_flag = temperal_upsample[i] if i < len(temperal_upsample) else False
            upsamples.append(
                Wan22UpResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks + 1,
                    temperal_upsample=t_up_flag,
                    up_flag=i != len(dim_mult) - 1,
                )
            )
        self.upsamples = nn.Sequential(*upsamples)

        self.head = nn.Sequential(
            WanRMSNorm(out_dim, images=False),
            nn.SiLU(),
            Wan21CausalConv3d(out_dim, 12, 3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: Optional[List[Optional[Any]]] = None,
        feat_idx: Optional[List[int]] = None,
        first_chunk: bool = False,
    ) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        x = _causal_cache_conv(self.conv1, x, feat_cache, feat_idx)

        for layer in self.middle:
            if isinstance(layer, Wan21ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.upsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx, first_chunk)
            else:
                x = layer(x)

        for layer in self.head:
            if isinstance(layer, Wan21CausalConv3d) and feat_cache is not None:
                x = _causal_cache_conv(layer, x, feat_cache, feat_idx)
            else:
                x = layer(x)
        return x


class Wan22VAEModel(nn.Module):
    """Pure-PyTorch NVIDIA Wan 2.2 Turbo Causal 3D Video VAE (`4x` temporal, `16x16` spatial, `z_dim=48`).

    Preserves exact `state_dict` keys (`encoder.*`, `conv1.*`, `conv2.*`, `decoder.*`) of
    official `Wan2.2_VAE.pth` so official weights load with `strict=True` at full `dim=160, dec_dim=256, z_dim=48`.
    """

    def __init__(
        self,
        dim: int = 160,
        dec_dim: int = 256,
        z_dim: int = 48,
        dim_mult: Sequence[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        attn_scales: Sequence[float] = (),
        temperal_downsample: Sequence[bool] = (False, True, True),
        dropout: float = 0.0,
        temporal_window: int = 4,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.dec_dim = dec_dim
        self.z_dim = z_dim
        self.dim_mult = list(dim_mult)
        self.num_res_blocks = num_res_blocks
        self.attn_scales = list(attn_scales)
        self.temperal_downsample = list(temperal_downsample)
        self.temperal_upsample = list(temperal_downsample)[::-1]
        self.temporal_window = temporal_window

        self.encoder = Wan22Encoder3d(
            dim=dim,
            z_dim=z_dim * 2,
            dim_mult=self.dim_mult,
            num_res_blocks=num_res_blocks,
            attn_scales=self.attn_scales,
            temperal_downsample=self.temperal_downsample,
            dropout=dropout,
        )
        self.conv1 = Wan21CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = Wan21CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Wan22Decoder3d(
            dim=dec_dim,
            z_dim=z_dim,
            dim_mult=self.dim_mult,
            num_res_blocks=num_res_blocks,
            attn_scales=self.attn_scales,
            temperal_upsample=self.temperal_upsample,
            dropout=dropout,
        )

        # Register official Wan 2.2 48-D mean/std as non-persistent buffers so state_dict()
        # matches official Wan2.2_VAE.pth keys 100% strictly.
        mean, std = _build_norm_stats(WAN22_MEAN, WAN22_STD, z_dim)
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

        self._conv_num = count_conv3d(self.decoder)
        self._enc_conv_num = count_conv3d(self.encoder)
        self._conv_idx: List[int] = [0]
        self._enc_conv_idx: List[int] = [0]
        self._feat_map: List[Optional[Any]] = [None] * self._conv_num
        self._enc_feat_map: List[Optional[Any]] = [None] * self._enc_conv_num

    @property
    def spatial_compression_factor(self) -> int:
        # 2x upfront patchify * 2^(len(dim_mult) - 1) encoder spatial downsamples = 16x
        return 2 * (2 ** (len(self.dim_mult) - 1))

    @property
    def temporal_compression_factor(self) -> int:
        return 2 ** sum(1 for flag in self.temperal_downsample if flag)

    def clear_cache(self) -> None:
        self._conv_num = count_conv3d(self.decoder)
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num
        self._enc_conv_num = count_conv3d(self.encoder)
        self._enc_conv_idx = [0]
        self._enc_feat_map = [None] * self._enc_conv_num

    def init_encoder_cache(self) -> VAEStreamingCache:
        return VAEStreamingCache(feat_map=[None] * count_conv3d(self.encoder), step=0, mode="encode")

    def init_decoder_cache(self) -> VAEStreamingCache:
        return VAEStreamingCache(feat_map=[None] * count_conv3d(self.decoder), step=0, mode="decode")

    def _normalize_latents(
        self,
        mu: torch.Tensor,
        scale: Optional[Sequence[Union[torch.Tensor, float]]] = None,
    ) -> torch.Tensor:
        if scale is not None:
            mean_v, inv_std_v = scale[0], scale[1]
            if isinstance(mean_v, torch.Tensor):
                mean_t = mean_v.to(device=mu.device, dtype=mu.dtype).view(1, self.z_dim, 1, 1, 1)
                inv_std_t = inv_std_v.to(device=mu.device, dtype=mu.dtype).view(1, self.z_dim, 1, 1, 1)
                return (mu - mean_t) * inv_std_t
            return (mu - mean_v) * inv_std_v
        mean_t = self.mean.to(device=mu.device, dtype=mu.dtype).view(1, self.z_dim, 1, 1, 1)
        inv_std_t = (1.0 / self.std.to(device=mu.device, dtype=mu.dtype)).view(1, self.z_dim, 1, 1, 1)
        return (mu - mean_t) * inv_std_t

    def _denormalize_latents(
        self,
        z: torch.Tensor,
        scale: Optional[Sequence[Union[torch.Tensor, float]]] = None,
    ) -> torch.Tensor:
        if scale is not None:
            mean_v, inv_std_v = scale[0], scale[1]
            if isinstance(mean_v, torch.Tensor):
                mean_t = mean_v.to(device=z.device, dtype=z.dtype).view(1, self.z_dim, 1, 1, 1)
                inv_std_t = inv_std_v.to(device=z.device, dtype=z.dtype).view(1, self.z_dim, 1, 1, 1)
                return z / inv_std_t + mean_t
            return z / inv_std_v + mean_v
        mean_t = self.mean.to(device=z.device, dtype=z.dtype).view(1, self.z_dim, 1, 1, 1)
        inv_std_t = (1.0 / self.std.to(device=z.device, dtype=z.dtype)).view(1, self.z_dim, 1, 1, 1)
        return z / inv_std_t + mean_t

    def encode(
        self,
        x: torch.Tensor,
        scale: Optional[Sequence[Union[torch.Tensor, float]]] = None,
        clear_encoder_cache: bool = True,
        pad_temporal: bool = True,
    ) -> torch.Tensor:
        """Encode `[B, 3, T, H, W]` video in `[-1, 1]` -> normalized `[B, z_dim, T_lat, H/16, W/16]`."""
        if clear_encoder_cache:
            self.clear_cache()

        x = _pad_temporal_causal(x, self.temporal_window, has_first_frame=True, pad_temporal=pad_temporal)
        x = patchify_spatial_2d(x, patch_size=2)
        t = x.shape[2]
        iter_ = 1 + (t - 1) // self.temporal_window
        out: Optional[torch.Tensor] = None
        for i in range(iter_):
            self._enc_conv_idx = [0]
            if i == 0:
                out = self.encoder(
                    x[:, :, :1, :, :],
                    feat_cache=self._enc_feat_map,
                    feat_idx=self._enc_conv_idx,
                )
            else:
                chunk = x[:, :, 1 + self.temporal_window * (i - 1) : 1 + self.temporal_window * i, :, :]
                out_ = self.encoder(
                    chunk,
                    feat_cache=self._enc_feat_map,
                    feat_idx=self._enc_conv_idx,
                )
                assert out is not None
                out = torch.cat([out, out_], dim=2)
        assert out is not None
        mu, _ = self.conv1(out).chunk(2, dim=1)
        mu = self._normalize_latents(mu, scale=scale)
        if clear_encoder_cache:
            self.clear_cache()
        return mu

    def decode(
        self,
        z: torch.Tensor,
        scale: Optional[Sequence[Union[torch.Tensor, float]]] = None,
        clear_decoder_cache: bool = True,
    ) -> torch.Tensor:
        """Decode normalized `[B, z_dim, T_lat, H/16, W/16]` -> `[B, 3, 1 + (T_lat - 1)*4, H, W]`."""
        if clear_decoder_cache:
            self.clear_cache()

        z_denorm = self._denormalize_latents(z, scale=scale)
        x = self.conv2(z_denorm)
        iter_ = x.shape[2]
        out: Optional[torch.Tensor] = None
        for i in range(iter_):
            self._conv_idx = [0]
            out_ = self.decoder(
                x[:, :, i : i + 1, :, :],
                feat_cache=self._feat_map,
                feat_idx=self._conv_idx,
                first_chunk=(i == 0),
            )
            out = out_ if out is None else torch.cat([out, out_], dim=2)
        assert out is not None
        out = unpatchify_spatial_2d(out, patch_size=2)
        if clear_decoder_cache:
            self.clear_cache()
        return out

    def encode_streaming_step(
        self,
        x: torch.Tensor,
        feat_cache: Optional[Union[VAEStreamingCache, List[Optional[Any]]]] = None,
        scale: Optional[Sequence[Union[torch.Tensor, float]]] = None,
        pad_temporal: bool = True,
    ) -> Tuple[torch.Tensor, VAEStreamingCache]:
        """Causally encode a streaming frame/chunk (`T=1` on step 0, `T=4*k` thereafter, or `1+4*k` on step 0)."""
        if feat_cache is None:
            cache = self.init_encoder_cache()
        elif isinstance(feat_cache, VAEStreamingCache):
            cache = feat_cache
        else:
            step_inferred = 0 if all(item is None for item in feat_cache) else 1
            cache = VAEStreamingCache(feat_map=feat_cache, step=step_inferred, mode="encode")

        is_first = cache.step == 0
        x = _pad_temporal_causal(x, self.temporal_window, has_first_frame=is_first, pad_temporal=pad_temporal)
        x = patchify_spatial_2d(x, patch_size=2)
        t = x.shape[2]
        outputs: List[torch.Tensor] = []
        cursor = 0
        if is_first:
            out0 = self.encoder(x[:, :, :1, :, :], feat_cache=cache.feat_map, feat_idx=[0])
            outputs.append(out0)
            cache.step += 1
            cursor = 1
        while cursor < t:
            chunk = x[:, :, cursor : cursor + self.temporal_window, :, :]
            out_i = self.encoder(chunk, feat_cache=cache.feat_map, feat_idx=[0])
            outputs.append(out_i)
            cache.step += 1
            cursor += self.temporal_window

        out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)
        mu, _ = self.conv1(out).chunk(2, dim=1)
        mu = self._normalize_latents(mu, scale=scale)
        return mu, cache

    def decode_streaming_step(
        self,
        z: torch.Tensor,
        feat_cache: Optional[Union[VAEStreamingCache, List[Optional[Any]]]] = None,
        scale: Optional[Sequence[Union[torch.Tensor, float]]] = None,
    ) -> Tuple[torch.Tensor, VAEStreamingCache]:
        """Causally decode 1 (or more) streaming latent frames using persistent CACHE_T=2 state."""
        if feat_cache is None:
            cache = self.init_decoder_cache()
        elif isinstance(feat_cache, VAEStreamingCache):
            cache = feat_cache
        else:
            step_inferred = 0 if all(item is None for item in feat_cache) else 1
            cache = VAEStreamingCache(feat_map=feat_cache, step=step_inferred, mode="decode")

        z_denorm = self._denormalize_latents(z, scale=scale)
        x = self.conv2(z_denorm)
        outputs: List[torch.Tensor] = []
        for i in range(x.shape[2]):
            is_first = cache.step == 0
            out_i = self.decoder(
                x[:, :, i : i + 1, :, :],
                feat_cache=cache.feat_map,
                feat_idx=[0],
                first_chunk=is_first,
            )
            outputs.append(out_i)
            cache.step += 1
        out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)
        out = unpatchify_spatial_2d(out, patch_size=2)
        return out, cache

    def forward(
        self,
        x: torch.Tensor,
        scale: Optional[Sequence[Union[torch.Tensor, float]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x, scale=scale)
        x_recon = self.decode(z, scale=scale)
        return x_recon, z

    def load_pretrained_checkpoint(
        self,
        path: str,
        strict: bool = True,
    ) -> torch.nn.modules.module._IncompatibleKeys:
        """Load official Wan 2.2 `.pth` / `.safetensors` weights."""
        state_dict = _load_state_dict_from_file(path)
        state_dict = _normalize_vae_state_dict_keys(state_dict, set(self.state_dict().keys()))
        return self.load_state_dict(state_dict, strict=strict)
