"""Frozen Video VAE (Wan 2.1 Standard & Wan 2.2 Turbo) and Camera View Embeddings."""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from groot2.configs.model_config import GR00T2Config


class CausalConv3d(nn.Module):
    """3D Convolution with causal temporal padding along the frame dimension."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int, int] = (3, 3, 3),
        stride: Tuple[int, int, int] = (1, 1, 1),
    ) -> None:
        super().__init__()
        self.kt, self.kh, self.kw = kernel_size
        self.st, self.sh, self.sw = stride
        self.pad_h = self.kh // 2
        self.pad_w = self.kw // 2
        self.pad_t = self.kt - 1
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=(0, self.pad_h, self.pad_w),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_t > 0:
            # Replicate first frame for causal temporal context
            first_frame = x[:, :, :1, :, :].expand(-1, -1, self.pad_t, -1, -1)
            x = torch.cat([first_frame, x], dim=2)
        return self.conv(x)


class SpatiotemporalRoPE3D(nn.Module):
    """3D Factorized Spatiotemporal Positional / Rotary Embedding for (T, H_patch, W_patch)."""

    def __init__(
        self,
        hidden_dim: int,
        max_t: int = 32,
        max_h: int = 64,
        max_w: int = 64,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        dim_t = hidden_dim // 4
        dim_h = hidden_dim // 4
        dim_w = hidden_dim - dim_t - dim_h

        self.pos_t = nn.Parameter(torch.zeros(1, max_t, 1, 1, dim_t))
        self.pos_h = nn.Parameter(torch.zeros(1, 1, max_h, 1, dim_h))
        self.pos_w = nn.Parameter(torch.zeros(1, 1, 1, max_w, dim_w))
        nn.init.trunc_normal_(self.pos_t, std=0.02)
        nn.init.trunc_normal_(self.pos_h, std=0.02)
        nn.init.trunc_normal_(self.pos_w, std=0.02)

        # Register sinusoidal frequency buffers for 3D RoPE modulation
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hidden_dim, 2).float() / hidden_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, t_len: int, h_len: int, w_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Returns 3D spatiotemporal positional embedding of shape [1, t_len * h_len * w_len, D]."""
        pt = self.pos_t[:, :t_len, :, :, :].expand(1, t_len, h_len, w_len, -1)
        ph = self.pos_h[:, :, :h_len, :, :].expand(1, t_len, h_len, w_len, -1)
        pw = self.pos_w[:, :, :, :w_len, :].expand(1, t_len, h_len, w_len, -1)
        pos_3d = torch.cat([pt, ph, pw], dim=-1)  # [1, T, H, W, D]
        return pos_3d.reshape(1, t_len * h_len * w_len, self.hidden_dim).to(device=device, dtype=dtype)


class CameraViewEmbedding(nn.Module):
    """Learnable 1D Camera View Embeddings (e_view in R^D) + 3D Spatiotemporal Positional Embeddings."""

    CANONICAL_VIEWS: Tuple[str, ...] = (
        "head",
        "top",
        "left_wrist",
        "right_wrist",
        "bottom",
        "ext1",
        "ext2",
        "wrist",
    )

    def __init__(self, hidden_dim: int, max_cameras: int = 8) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_cameras = max(max_cameras, len(self.CANONICAL_VIEWS))
        self.view_name_to_idx: Dict[str, int] = {
            name: idx for idx, name in enumerate(self.CANONICAL_VIEWS)
        }
        self.view_embeddings = nn.Embedding(self.max_cameras, hidden_dim)
        nn.init.normal_(self.view_embeddings.weight, mean=0.0, std=0.02)
        self.spatiotemporal_pos = SpatiotemporalRoPE3D(hidden_dim=hidden_dim)

    def get_view_vector(
        self,
        camera_name_or_idx: Union[str, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return 1D view embedding [1, 1, D] for a given camera name or index."""
        if isinstance(camera_name_or_idx, int):
            idx = camera_name_or_idx % self.max_cameras
        else:
            norm = str(camera_name_or_idx).strip().lower()
            idx = self.view_name_to_idx.get(norm, hash(norm) % self.max_cameras)
        idx_tensor = torch.tensor([idx], dtype=torch.long, device=device)
        return self.view_embeddings(idx_tensor).unsqueeze(1).to(dtype=dtype)

    def forward(
        self,
        patch_tokens: torch.Tensor,
        num_cameras: int,
        num_latent_frames: int,
        patch_grid_h: int,
        patch_grid_w: int,
        camera_names: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        """Add camera view embeddings and 3D spatiotemporal embeddings to patch tokens.

        Args:
            patch_tokens: [B, N_cam, T_lat * H_p * W_p, D] or [B, N_cam * T_lat * H_p * W_p, D]
        Returns:
            Tokens of the same shape as input with view + 3D positional embeddings added.
        """
        was_flat = patch_tokens.dim() == 3
        bsz = patch_tokens.shape[0]
        tokens_per_cam = num_latent_frames * patch_grid_h * patch_grid_w
        if was_flat:
            x = patch_tokens.view(bsz, num_cameras, tokens_per_cam, self.hidden_dim)
        else:
            x = patch_tokens

        pos_3d = self.spatiotemporal_pos(
            t_len=num_latent_frames,
            h_len=patch_grid_h,
            w_len=patch_grid_w,
            device=x.device,
            dtype=x.dtype,
        )  # [1, T_lat * H_p * W_p, D]

        view_vecs = []
        for cam_i in range(num_cameras):
            cam_key: Union[str, int] = (
                camera_names[cam_i]
                if (camera_names is not None and cam_i < len(camera_names))
                else cam_i
            )
            view_vecs.append(self.get_view_vector(cam_key, device=x.device, dtype=x.dtype))
        view_tensor = torch.cat(view_vecs, dim=0).unsqueeze(0)  # [1, N_cam, 1, D]

        x = x + view_tensor + pos_3d.unsqueeze(1)
        if was_flat:
            return x.reshape(bsz, num_cameras * tokens_per_cam, self.hidden_dim)
        return x


class FrozenVideoVAE(nn.Module):
    """Frozen 3D Causal Video VAE supporting both Wan 2.1 (8x8) and Wan 2.2 Turbo (16x16).

    - GR00T 2 Standard (Wan 2.1):
      4x temporal compression, 8x8 spatial compression -> [B, N_cam, T_lat, 16, 28, 40] for 224x320
      -> 2x2 patchify -> 14 * 20 = 280 tokens per latent frame per camera.
    - GR00T 2 Turbo (Wan 2.2):
      4x temporal compression, 16x16 spatial compression -> [B, N_cam, T_lat, 16, 14, 20] for 224x320
      -> 2x2 patchify -> 7 * 10 = 70 tokens per latent frame per camera (75% token reduction).
    """

    def __init__(self, config: GR00T2Config) -> None:
        super().__init__()
        self.config = config
        self.variant = config.variant
        self.latent_channels = config.vae_latent_channels
        self.temporal_compression = config.vae_temporal_compression
        self.spatial_compression = config.vae_spatial_compression
        self.patch_h, self.patch_w = config.patch_size
        self.hidden_dim = config.hidden_dim
        base_c = config.vae_base_channels

        # 3D Causal Encoder: 4x temporal (2x -> 2x) and 8x8 (Wan 2.1) or 16x16 (Wan 2.2) spatial
        enc_layers: List[nn.Module] = [
            # Stage 1: Temporal 2x, Spatial 2x
            CausalConv3d(config.image_channels, base_c, kernel_size=(3, 3, 3), stride=(2, 2, 2)),
            nn.GroupNorm(num_groups=min(8, base_c), num_channels=base_c),
            nn.SiLU(),
            # Stage 2: Temporal 2x (total 4x), Spatial 2x (total 4x)
            CausalConv3d(base_c, base_c * 2, kernel_size=(3, 3, 3), stride=(2, 2, 2)),
            nn.GroupNorm(num_groups=min(8, base_c * 2), num_channels=base_c * 2),
            nn.SiLU(),
            # Stage 3: Temporal 1x, Spatial 2x (total 8x for Wan 2.1)
            CausalConv3d(base_c * 2, base_c * 2, kernel_size=(3, 3, 3), stride=(1, 2, 2)),
            nn.GroupNorm(num_groups=min(8, base_c * 2), num_channels=base_c * 2),
            nn.SiLU(),
        ]
        if self.spatial_compression == 16:
            # Stage 4 (Wan 2.2 Turbo only): Extra 2x spatial compression -> 16x16 total
            enc_layers.extend(
                [
                    CausalConv3d(base_c * 2, base_c * 2, kernel_size=(3, 3, 3), stride=(1, 2, 2)),
                    nn.GroupNorm(num_groups=min(8, base_c * 2), num_channels=base_c * 2),
                    nn.SiLU(),
                ]
            )
        enc_layers.append(
            nn.Conv3d(base_c * 2, self.latent_channels, kernel_size=1, stride=1, padding=0)
        )
        self.encoder = nn.Sequential(*enc_layers)

        # 3D Decoder: Reconstructs [B, N_cam, T, 3, H, W] from latents [B, N_cam, T_lat, 16, H_lat, W_lat]
        dec_layers: List[nn.Module] = [
            nn.Conv3d(self.latent_channels, base_c * 2, kernel_size=1, stride=1, padding=0),
            nn.SiLU(),
        ]
        if self.spatial_compression == 16:
            dec_layers.extend(
                [
                    nn.ConvTranspose3d(
                        base_c * 2,
                        base_c * 2,
                        kernel_size=(1, 2, 2),
                        stride=(1, 2, 2),
                    ),
                    nn.GroupNorm(num_groups=min(8, base_c * 2), num_channels=base_c * 2),
                    nn.SiLU(),
                ]
            )
        dec_layers.extend(
            [
                nn.ConvTranspose3d(
                    base_c * 2,
                    base_c * 2,
                    kernel_size=(1, 2, 2),
                    stride=(1, 2, 2),
                ),
                nn.GroupNorm(num_groups=min(8, base_c * 2), num_channels=base_c * 2),
                nn.SiLU(),
                nn.ConvTranspose3d(
                    base_c * 2,
                    base_c,
                    kernel_size=(2, 2, 2),
                    stride=(2, 2, 2),
                ),
                nn.GroupNorm(num_groups=min(8, base_c), num_channels=base_c),
                nn.SiLU(),
                nn.ConvTranspose3d(
                    base_c,
                    config.image_channels,
                    kernel_size=(2, 2, 2),
                    stride=(2, 2, 2),
                ),
                nn.Tanh(),
            ]
        )
        self.decoder = nn.Sequential(*dec_layers)

        # Patchification & Unpatchification projections (trainable adapter into DiT space)
        patch_dim = self.latent_channels * self.patch_h * self.patch_w
        self.patch_embed = nn.Linear(patch_dim, self.hidden_dim)
        self.unpatch_head = nn.Linear(self.hidden_dim, patch_dim)
        self.view_embed = CameraViewEmbedding(
            hidden_dim=self.hidden_dim, max_cameras=max(8, config.max_cameras)
        )

        #Optionally load external checkpoint if provided and available
        if config.vae_checkpoint_path and os.path.exists(config.vae_checkpoint_path):
            state = torch.load(config.vae_checkpoint_path, map_location="cpu", weights_only=True)
            self.load_state_dict(state, strict=False)

        # Freeze the VAE encoder and decoder weights as specified by the whitepaper
        self.freeze_vae_backbone()

    def freeze_vae_backbone(self) -> None:
        """Freeze the 3D convolutional encoder and decoder while keeping DiT patch projections active."""
        for param in self.encoder.parameters():
            param.requires_grad = False
        for param in self.decoder.parameters():
            param.requires_grad = False

    @property
    def tokens_per_frame(self) -> int:
        """Returns 280 for Wan 2.1 (Standard) and 70 for Wan 2.2 (Turbo) at 224x320."""
        return self.config.tokens_per_latent_frame_per_camera

    def compute_latent_frames(self, num_raw_frames: int) -> int:
        """Compute compressed temporal frame count T_lat for a given input frame count T."""
        if num_raw_frames <= 1:
            return 1
        # Two stride-2 causal temporal stages => ceil(T / 4) for divisible, or 1 + (T-1)//4 for 5 frames
        t1 = (num_raw_frames + 1) // 2
        t2 = (t1 + 1) // 2
        return max(1, t2)

    def patchify_and_project(
        self,
        z_latents: torch.Tensor,
        camera_names: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        """Patchify [B, N_cam, T_lat, 16, H_lat, W_lat] with 2x2 patches and add view + 3D pos embeddings.

        Returns:
            patch_tokens: [B, N_cam * T_lat * N_patches, D]
        """
        bsz, n_cam, t_lat, c_lat, h_lat, w_lat = z_latents.shape
        ph, pw = self.patch_h, self.patch_w
        if h_lat % ph != 0 or w_lat % pw != 0:
            raise ValueError(
                f"Latent spatial dims ({h_lat}, {w_lat}) must be divisible by patch_size ({ph}, {pw})"
            )
        grid_h = h_lat // ph
        grid_w = w_lat // pw

        # Rearrange [B, N_cam, T_lat, C, grid_h, ph, grid_w, pw] -> [B, N_cam, T_lat * grid_h * grid_w, C * ph * pw]
        patches = z_latents.view(bsz, n_cam, t_lat, c_lat, grid_h, ph, grid_w, pw)
        patches = patches.permute(0, 1, 2, 4, 6, 3, 5, 7).contiguous()
        patches = patches.view(bsz, n_cam, t_lat * grid_h * grid_w, c_lat * ph * pw)

        tokens = self.patch_embed(patches)  # [B, N_cam, T_lat * grid_h * grid_w, D]
        tokens = self.view_embed(
            tokens,
            num_cameras=n_cam,
            num_latent_frames=t_lat,
            patch_grid_h=grid_h,
            patch_grid_w=grid_w,
            camera_names=camera_names,
        )
        return tokens.view(bsz, n_cam * t_lat * grid_h * grid_w, self.hidden_dim)

    def unpatchify_tokens(
        self,
        tokens: torch.Tensor,
        num_cameras: int,
        num_latent_frames: int,
        latent_h: Optional[int] = None,
        latent_w: Optional[int] = None,
    ) -> torch.Tensor:
        """Project DiT visual tokens [B, N_cam * T_lat * N_patches, D] back to latent grid [B, N_cam, T_lat, 16, H_lat, W_lat]."""
        bsz = tokens.shape[0]
        h_lat = latent_h or self.config.latent_height
        w_lat = latent_w or self.config.latent_width
        ph, pw = self.patch_h, self.patch_w
        grid_h = h_lat // ph
        grid_w = w_lat // pw
        c_lat = self.latent_channels

        patches = self.unpatch_head(tokens)  # [B, N_cam * T_lat * grid_h * grid_w, C * ph * pw]
        patches = patches.view(bsz, num_cameras, num_latent_frames, grid_h, grid_w, c_lat, ph, pw)
        patches = patches.permute(0, 1, 2, 5, 3, 6, 4, 7).contiguous()
        return patches.view(bsz, num_cameras, num_latent_frames, c_lat, h_lat, w_lat)

    def encode_video(
        self,
        frames: torch.Tensor,
        camera_names: Optional[Sequence[str]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode multi-view video frames into compressed 3D latents and patchified Transformer tokens.

        Args:
            frames: Multi-view video tensor of shape [B, N_cam, T, 3, H, W] (or [B, T, 3, H, W] for single-camera).
            camera_names: Optional list of camera names for view embedding lookup.

        Returns:
            z_latents: [B, N_cam, T_lat, 16, H_lat, W_lat]
            patch_tokens: [B, N_cam * T_lat * tokens_per_frame, D]
        """
        if frames.dim() == 5:
            frames = frames.unsqueeze(1)
        if frames.dim() != 6:
            raise ValueError(
                f"Expected frames of shape [B, N_cam, T, C, H, W], got {tuple(frames.shape)}"
            )

        bsz, n_cam, num_frames, channels, height, width = frames.shape
        flat_video = frames.reshape(bsz * n_cam, num_frames, channels, height, width)
        # Conv3d expects [B * N_cam, C, T, H, W]
        conv_in = flat_video.permute(0, 2, 1, 3, 4).contiguous()

        with torch.no_grad():
            z_conv = self.encoder(conv_in)  # [B * N_cam, 16, T_lat, H_lat, W_lat]

        _, c_lat, t_lat, h_lat, w_lat = z_conv.shape
        z_latents = z_conv.permute(0, 2, 1, 3, 4).contiguous()
        z_latents = z_latents.view(bsz, n_cam, t_lat, c_lat, h_lat, w_lat)

        patch_tokens = self.patchify_and_project(z_latents, camera_names=camera_names)
        return z_latents, patch_tokens

    def decode_latents(
        self,
        z_latents: torch.Tensor,
        bypass: bool = False,
        target_num_frames: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """Decode video latents [B, N_cam, T_lat, 16, H_lat, W_lat] back to pixel frames [B, N_cam, T, 3, H, W].

        Args:
            z_latents: Video latents [B, N_cam, T_lat, 16, H_lat, W_lat].
            bypass: Real-Time Control Bypass flag (Sec. 9 / Part 4). When True, skips pixel decoding
                    and returns None immediately for millisecond-level closed-loop control.
            target_num_frames: Optional exact output frame count T. Defaults to T_lat * 4.
        """
        if bypass:
            return None

        if z_latents.dim() == 5:
            z_latents = z_latents.unsqueeze(1)
        bsz, n_cam, t_lat, c_lat, h_lat, w_lat = z_latents.shape
        conv_in = (
            z_latents.reshape(bsz * n_cam, t_lat, c_lat, h_lat, w_lat)
            .permute(0, 2, 1, 3, 4)
            .contiguous()
        )
        with torch.no_grad():
            recon = self.decoder(conv_in)  # [B * N_cam, 3, T_out, H, W]

        if target_num_frames is not None and recon.shape[2] != target_num_frames:
            recon = F.interpolate(
                recon,
                size=(target_num_frames, recon.shape[3], recon.shape[4]),
                mode="trilinear",
                align_corners=False,
            )

        t_out = recon.shape[2]
        recon = recon.permute(0, 2, 1, 3, 4).contiguous()
        return recon.view(bsz, n_cam, t_out, self.config.image_channels, recon.shape[3], recon.shape[4])
