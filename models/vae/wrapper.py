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

"""FrozenVideoVAE Public Wrapper for GR00T 2 Standard (Wan 2.1), Turbo (Wan 2.2), and Cosmos-Tokenizer."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from groot2.models.vae.common import (
    VAEStreamingCache,
    patchify_latents,
    unpatchify_latents,
)
from groot2.models.vae.cosmos_adapter import CosmosTokenizerAdapter
from groot2.models.vae.wan21 import Wan21VAEModel
from groot2.models.vae.wan22 import Wan22VAEModel

if TYPE_CHECKING:
    from groot2.configs.model_config import GR00T2Config

# =============================================================================
# FrozenVideoVAE Public Wrapper (GR00T 2 Standard Wan 2.1 & Turbo Wan 2.2)
# =============================================================================


class FrozenVideoVAE(nn.Module):
    """Frozen Causal 3D Video VAE wrapper for GR00T 2 Standard (Wan 2.1) & Turbo (Wan 2.2).

    - **GR00T 2 Standard (`vae_type="wan2.1"`)**:
      `4x` temporal (`T_lat = 1 + (T - 1) // 4`), `8x8` spatial, `16` normalized latent channels.
      For `224x320` input -> `28x40` latents -> `14x20 = 280` tokens/latent-frame/cam after DiT 2x2 patchify.
    - **GR00T 2 Turbo (`vae_type="wan2.2"`)**:
      `4x` temporal (`T_lat = 1 + (T - 1) // 4`), `16x16` spatial, `48` normalized latent channels.
      For `224x320` input -> `14x20` latents -> `7x10 = 70` tokens/latent-frame/cam after DiT 2x2 patchify.
    - **Optional Cosmos-Tokenizer (`vae_type="cosmos_tokenizer"`)**:
      Wraps NVIDIA `Cosmos-Tokenizer` continuous/discrete tokenizers via `CosmosTokenizerAdapter`.

    All VAE parameters are strictly frozen (`requires_grad=False`, `eval()`). DiT latent
    patchification (`PatchEmbed`) and unpatchification (`FinalLayer`) live in `GR00T2DiTBackbone`.
    """

    def __init__(
        self,
        config: GR00T2Config,
        vae_model: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.variant = str(getattr(config, "variant", "standard")).lower().strip()
        default_vae_type = "wan2.2" if self.variant == "turbo" else "wan2.1"
        raw_vae_type = str(getattr(config, "vae_type", default_vae_type)).lower().strip()

        if raw_vae_type in ("wan2.1", "wan2pt1", "wan21", "standard"):
            self.vae_type = "wan2.1"
        elif raw_vae_type in ("wan2.2", "wan2pt2", "wan22", "turbo"):
            self.vae_type = "wan2.2"
        elif raw_vae_type in ("cosmos", "cosmos_tokenizer", "cosmos-tokenizer"):
            self.vae_type = "cosmos_tokenizer"
        else:
            raise ValueError(
                f"Unsupported vae_type={raw_vae_type!r}. Expected 'wan2.1', 'wan2.2', or 'cosmos_tokenizer'."
            )

        self.patch_h, self.patch_w = getattr(config, "patch_size", (2, 2))
        self.image_channels = int(getattr(config, "image_channels", 3))
        self.temporal_window = int(getattr(config, "vae_temporal_window", 4))

        default_z_dim = 48 if self.vae_type == "wan2.2" else 16
        z_dim = int(getattr(config, "vae_latent_channels", default_z_dim))
        dim_mult = tuple(getattr(config, "vae_dim_mult", (1, 2, 4, 4)))
        num_res_blocks = int(getattr(config, "vae_num_res_blocks", 2))
        temperal_downsample = tuple(getattr(config, "vae_temporal_downsample", (False, True, True)))

        if vae_model is not None:
            self.vae: nn.Module = vae_model
        elif self.vae_type == "wan2.1":
            dim = getattr(config, "vae_base_channels", None)
            dim = 96 if dim is None else int(dim)
            self.vae = Wan21VAEModel(
                dim=dim,
                z_dim=z_dim,
                dim_mult=dim_mult,
                num_res_blocks=num_res_blocks,
                temperal_downsample=temperal_downsample,
                temporal_window=self.temporal_window,
            )
        elif self.vae_type == "wan2.2":
            dim = getattr(config, "vae_base_channels", None)
            dim = 160 if dim is None else int(dim)
            dec_dim = getattr(config, "vae_dec_channels", None)
            if dec_dim is None:
                dec_dim = 256 if dim == 160 else dim
            else:
                dec_dim = int(dec_dim)
            self.vae = Wan22VAEModel(
                dim=dim,
                dec_dim=dec_dim,
                z_dim=z_dim,
                dim_mult=dim_mult,
                num_res_blocks=num_res_blocks,
                temperal_downsample=temperal_downsample,
                temporal_window=self.temporal_window,
            )
        else:
            self.vae = CosmosTokenizerAdapter(
                mode=str(getattr(config, "cosmos_tokenizer_mode", "continuous")),
                z_dim=z_dim,
                temporal_compression=int(getattr(config, "vae_temporal_compression", 4)),
                spatial_compression=int(getattr(config, "vae_spatial_compression", 8)),
                checkpoint=getattr(config, "vae_checkpoint_path", None),
            )

        self.latent_channels: int = int(getattr(self.vae, "z_dim", z_dim))
        self.spatial_compression: int = int(
            getattr(self.vae, "spatial_compression_factor", 16 if self.vae_type == "wan2.2" else 8)
        )
        self.temporal_compression: int = int(getattr(self.vae, "temporal_compression_factor", 4))

        # Persistent streaming caches for stateful `decode_latents(..., use_cache=True)`
        self._stateful_enc_cache: Optional[VAEStreamingCache] = None
        self._stateful_dec_cache: Optional[VAEStreamingCache] = None

        # Optionally load pretrained weights if configured and present on disk
        ckpt_path = getattr(config, "vae_checkpoint_path", None)
        if ckpt_path and os.path.exists(ckpt_path) and self.vae_type in ("wan2.1", "wan2.2"):
            self.load_pretrained_checkpoint(ckpt_path, strict=True)

        # Freeze all VAE weights and enforce eval() mode
        self.freeze_vae_backbone()

    def freeze_vae_backbone(self) -> None:
        """Freeze every parameter in the video VAE and lock it in `eval()` mode."""
        for param in self.parameters():
            param.requires_grad = False
        super().train(False)

    def train(self, mode: bool = True) -> "FrozenVideoVAE":
        """Keep the frozen VAE in `eval()` mode even when the parent WAM enters `train()`."""
        del mode
        return super().train(False)

    @property
    def tokens_per_frame(self) -> int:
        """DiT visual tokens per latent frame per camera (280 for Wan 2.1, 70 for Wan 2.2 at 224x320)."""
        h = int(getattr(self.config, "image_height", 224))
        w = int(getattr(self.config, "image_width", 320))
        h_lat = h // self.spatial_compression
        w_lat = w // self.spatial_compression
        return (h_lat // self.patch_h) * (w_lat // self.patch_w)

    def compute_latent_frames(self, num_raw_frames: int) -> int:
        """Exact Wan causal temporal compression: `T_lat = 1 + (T_pix - 1) // 4`."""
        if num_raw_frames <= 0:
            raise ValueError(f"num_raw_frames must be >= 1, got {num_raw_frames}")
        if num_raw_frames == 1:
            return 1
        return 1 + (num_raw_frames - 1) // self.temporal_compression

    def compute_pixel_frames(self, num_latent_frames: int) -> int:
        """Exact Wan causal temporal expansion: `T_pix = 1 + (T_lat - 1) * 4`."""
        if num_latent_frames <= 0:
            raise ValueError(f"num_latent_frames must be >= 1, got {num_latent_frames}")
        return 1 + (num_latent_frames - 1) * self.temporal_compression

    def reset_cache(self) -> None:
        """Clear all internal streaming encoder/decoder caches (between rollouts or episodes)."""
        self._stateful_enc_cache = None
        self._stateful_dec_cache = None
        if hasattr(self.vae, "clear_cache"):
            self.vae.clear_cache()

    def clear_cache(self) -> None:
        """Alias for `reset_cache()`."""
        self.reset_cache()

    def init_encoder_cache(self) -> VAEStreamingCache:
        """Allocate a fresh `CACHE_T=2` encoder streaming cache."""
        return self.vae.init_encoder_cache()

    def init_decoder_cache(self) -> VAEStreamingCache:
        """Allocate a fresh `CACHE_T=2` decoder streaming cache."""
        return self.vae.init_decoder_cache()

    def _model_dtype(self, fallback: torch.dtype) -> torch.dtype:
        for param in self.vae.parameters():
            return param.dtype
        return fallback

    def _to_5d_video(self, video: torch.Tensor) -> Tuple[torch.Tensor, bool, Tuple[int, int]]:
        """Convert 6D `[B, V, T, C, H, W]` or 5D `[B, C, T, H, W]` to 5D `[N, C, T, H, W]`."""
        if video.dim() == 6:
            bsz, n_cam, num_frames, channels, height, width = video.shape
            flat = (
                video.reshape(bsz * n_cam, num_frames, channels, height, width)
                .permute(0, 2, 1, 3, 4)
                .contiguous()
            )
            return flat, True, (bsz, n_cam)
        if video.dim() == 5:
            return video, False, (video.shape[0], 1)
        raise ValueError(
            f"Expected video of shape [B, V, T, C, H, W] or [B, C, T, H, W], got {tuple(video.shape)}"
        )

    def _from_5d_latents(
        self,
        z_5d: torch.Tensor,
        was_6d: bool,
        bv: Tuple[int, int],
    ) -> torch.Tensor:
        """Restore `[B, V, T_lat, C_lat, H_lat, W_lat]` if input was 6D, else `[B, C_lat, T_lat, H_lat, W_lat]`."""
        if not was_6d:
            return z_5d
        bsz, n_cam = bv
        _, c_lat, t_lat, h_lat, w_lat = z_5d.shape
        return z_5d.permute(0, 2, 1, 3, 4).contiguous().view(bsz, n_cam, t_lat, c_lat, h_lat, w_lat)

    def _to_5d_latents(self, latents: torch.Tensor) -> Tuple[torch.Tensor, bool, Tuple[int, int]]:
        """Convert 6D `[B, V, T_lat, C_lat, H_lat, W_lat]` or 5D `[B, C_lat, T_lat, H_lat, W_lat]` to `[N, C, T, H, W]`."""
        if latents.dim() == 6:
            bsz, n_cam, t_lat, c_lat, h_lat, w_lat = latents.shape
            flat = (
                latents.reshape(bsz * n_cam, t_lat, c_lat, h_lat, w_lat)
                .permute(0, 2, 1, 3, 4)
                .contiguous()
            )
            return flat, True, (bsz, n_cam)
        if latents.dim() == 5:
            return latents, False, (latents.shape[0], 1)
        raise ValueError(
            f"Expected latents of shape [B, V, T_lat, C_lat, H_lat, W_lat] or "
            f"[B, C_lat, T_lat, H_lat, W_lat], got {tuple(latents.shape)}"
        )

    def _from_5d_video(
        self,
        video_5d: torch.Tensor,
        was_6d: bool,
        bv: Tuple[int, int],
    ) -> torch.Tensor:
        """Restore `[B, V, T, C, H, W]` if input was 6D, else `[B, C, T, H, W]`."""
        if not was_6d:
            return video_5d
        bsz, n_cam = bv
        _, c_img, t_out, h_out, w_out = video_5d.shape
        return video_5d.permute(0, 2, 1, 3, 4).contiguous().view(bsz, n_cam, t_out, c_img, h_out, w_out)

    @torch.no_grad()
    def encode_video(
        self,
        video: torch.Tensor,
        camera_names: Optional[Sequence[str]] = None,
        pad_temporal: bool = True,
    ) -> torch.Tensor:
        """Encode RGB video in `[-1, 1]` to normalized Wan latents.

        Args:
            video: `[B, V, T, C, H, W]` (multi-view) or `[B, C, T, H, W]` (single-view) in `[-1, 1]`.
            camera_names: Optional camera metadata (unused here; camera view embeddings live in DiT/CameraViewEmbedding).
            pad_temporal: When True, causally repeat-pads trailing frames if `(T - 1) % 4 != 0`.

        Returns:
            Normalized latents `[B, V, T_lat, C_lat, H_lat, W_lat]` for 6D input, or
            `[B, C_lat, T_lat, H_lat, W_lat]` for 5D input, with `T_lat = 1 + (T - 1) // 4`.
        """
        del camera_names
        in_dtype = video.dtype
        vae_dtype = self._model_dtype(in_dtype)
        video_5d, was_6d, bv = self._to_5d_video(video)
        z_5d = self.vae.encode(
            video_5d.to(dtype=vae_dtype),
            clear_encoder_cache=True,
            pad_temporal=pad_temporal,
        )
        z_5d = z_5d.to(dtype=in_dtype)
        return self._from_5d_latents(z_5d, was_6d=was_6d, bv=bv)

    @torch.no_grad()
    def decode_latents(
        self,
        latents: torch.Tensor,
        bypass: bool = False,
        use_cache: bool = False,
        clamp: bool = True,
    ) -> Optional[torch.Tensor]:
        """Decode normalized Wan latents back to RGB video in `[-1, 1]`.

        Returns exact `T_pix = 1 + (T_lat - 1) * 4` pixel frames (NO trilinear interpolation hack).

        Args:
            latents: `[B, V, T_lat, C_lat, H_lat, W_lat]` or `[B, C_lat, T_lat, H_lat, W_lat]`.
            bypass: Real-time control bypass flag (Fig. 60). Returns `None` immediately when True.
            use_cache: When True, preserves causal `CACHE_T=2` decoder feature cache across calls
                (DreamDojo YAM streaming causal decoder mode). Call `reset_cache()` between rollouts.
            clamp: Clamp reconstructed pixel values to `[-1.0, 1.0]`.
        """
        if bypass:
            return None

        in_dtype = latents.dtype
        vae_dtype = self._model_dtype(in_dtype)
        z_5d, was_6d, bv = self._to_5d_latents(latents)

        if use_cache:
            recon_5d, self._stateful_dec_cache = self.vae.decode_streaming_step(
                z_5d.to(dtype=vae_dtype),
                feat_cache=self._stateful_dec_cache,
            )
        else:
            recon_5d = self.vae.decode(
                z_5d.to(dtype=vae_dtype),
                clear_decoder_cache=True,
            )

        if clamp:
            recon_5d = recon_5d.clamp(-1.0, 1.0)
        recon_5d = recon_5d.to(dtype=in_dtype)
        return self._from_5d_video(recon_5d, was_6d=was_6d, bv=bv)

    @torch.no_grad()
    def encode_streaming_step(
        self,
        frame_or_chunk: torch.Tensor,
        feat_cache: Optional[Union[VAEStreamingCache, List[Optional[Any]]]] = None,
        pad_temporal: bool = True,
    ) -> Tuple[torch.Tensor, VAEStreamingCache]:
        """Causally encode a streaming frame/chunk using persistent `CACHE_T=2` state.

        Step 0 accepts 1 frame (or `1 + 4*k` frames); subsequent steps accept 4-frame chunks (`4*k`).
        Supports both 6D `[B, V, T_chunk, C, H, W]` and 5D `[B, C, T_chunk, H, W]`.
        """
        in_dtype = frame_or_chunk.dtype
        vae_dtype = self._model_dtype(in_dtype)
        x_5d, was_6d, bv = self._to_5d_video(frame_or_chunk)
        z_5d, updated_cache = self.vae.encode_streaming_step(
            x_5d.to(dtype=vae_dtype),
            feat_cache=feat_cache,
            pad_temporal=pad_temporal,
        )
        z_5d = z_5d.to(dtype=in_dtype)
        return self._from_5d_latents(z_5d, was_6d=was_6d, bv=bv), updated_cache

    @torch.no_grad()
    def decode_streaming_step(
        self,
        latent_frame: torch.Tensor,
        feat_cache: Optional[Union[VAEStreamingCache, List[Optional[Any]]]] = None,
        clamp: bool = True,
    ) -> Tuple[torch.Tensor, VAEStreamingCache]:
        """Causally decode a streaming latent frame/chunk using persistent `CACHE_T=2` state.

        Step 0 (`first_chunk=True`) outputs 1 pixel frame per latent frame; subsequent steps output
        4 pixel frames per latent frame, matching full-clip `decode_latents` identically.
        Supports both 6D `[B, V, T_lat_chunk, C_lat, H_lat, W_lat]` and 5D `[B, C_lat, T_lat_chunk, H_lat, W_lat]`.
        """
        in_dtype = latent_frame.dtype
        vae_dtype = self._model_dtype(in_dtype)
        z_5d, was_6d, bv = self._to_5d_latents(latent_frame)
        recon_5d, updated_cache = self.vae.decode_streaming_step(
            z_5d.to(dtype=vae_dtype),
            feat_cache=feat_cache,
        )
        if clamp:
            recon_5d = recon_5d.clamp(-1.0, 1.0)
        recon_5d = recon_5d.to(dtype=in_dtype)
        return self._from_5d_video(recon_5d, was_6d=was_6d, bv=bv), updated_cache

    def patchify_latents(
        self,
        z_latents: torch.Tensor,
        patch_spatial: Optional[int] = None,
        patch_temporal: int = 1,
    ) -> torch.Tensor:
        """Pure-tensor spatial/temporal patchify helper (DiT `PatchEmbed` owns linear projection)."""
        ps = self.patch_h if patch_spatial is None else patch_spatial
        return patchify_latents(z_latents, patch_spatial=ps, patch_temporal=patch_temporal)

    def unpatchify_latents(
        self,
        patches: torch.Tensor,
        grid_t: int,
        grid_h: int,
        grid_w: int,
        patch_spatial: Optional[int] = None,
        patch_temporal: int = 1,
        num_cameras: Optional[int] = None,
    ) -> torch.Tensor:
        """Pure-tensor spatial/temporal unpatchify helper (DiT `FinalLayer` owns linear projection)."""
        ps = self.patch_h if patch_spatial is None else patch_spatial
        return unpatchify_latents(
            patches,
            grid_t=grid_t,
            grid_h=grid_h,
            grid_w=grid_w,
            channels=self.latent_channels,
            patch_spatial=ps,
            patch_temporal=patch_temporal,
            num_cameras=num_cameras,
        )

    def load_pretrained_checkpoint(
        self,
        path: str,
        strict: bool = True,
    ) -> torch.nn.modules.module._IncompatibleKeys:
        """Load pretrained `.pth`/`.pt`/`.safetensors` Wan 2.1 or Wan 2.2 VAE weights."""
        if not hasattr(self.vae, "load_pretrained_checkpoint"):
            raise NotImplementedError(
                f"Underlying VAE of type {type(self.vae).__name__} does not support load_pretrained_checkpoint"
            )
        result = self.vae.load_pretrained_checkpoint(path, strict=strict)
        self.freeze_vae_backbone()
        return result
