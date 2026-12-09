"""Deterministic SHA-256 Camera View Embeddings & Auxiliary 3D Positional Helper."""

from __future__ import annotations

import hashlib
from typing import Dict, Optional, Sequence, Union

import torch
import torch.nn as nn

# =============================================================================
# Deterministic Camera View Embeddings & Backwards-Compatible 3D Position Helper
# =============================================================================


class SpatiotemporalRoPE3D(nn.Module):
    """Factorized 3D Spatiotemporal Positional Embedding (legacy/auxiliary helper).

    Note: The canonical Cosmos-Predict2.5 3D RoPE (`VideoRopePosition3DEmb`) lives inside
    `groot2.models.dit`. This module is preserved for clean import compatibility and optional
    additive 3D embeddings with explicit `t_offset` support so history & future never collide.
    """

    def __init__(
        self,
        hidden_dim: int,
        max_t: int = 32,
        max_h: int = 64,
        max_w: int = 64,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_t = max_t
        self.max_h = max_h
        self.max_w = max_w
        dim_t = hidden_dim // 4
        dim_h = hidden_dim // 4
        dim_w = hidden_dim - dim_t - dim_h

        self.pos_t = nn.Parameter(torch.zeros(1, max_t, 1, 1, dim_t))
        self.pos_h = nn.Parameter(torch.zeros(1, 1, max_h, 1, dim_h))
        self.pos_w = nn.Parameter(torch.zeros(1, 1, 1, max_w, dim_w))
        nn.init.trunc_normal_(self.pos_t, std=0.02)
        nn.init.trunc_normal_(self.pos_h, std=0.02)
        nn.init.trunc_normal_(self.pos_w, std=0.02)

    def forward(
        self,
        t_len: int,
        h_len: int,
        w_len: int,
        device: torch.device,
        dtype: torch.dtype,
        t_offset: int = 0,
    ) -> torch.Tensor:
        """Return factorized 3D positional embedding `[1, t_len * h_len * w_len, D]`."""
        if t_offset + t_len > self.max_t or h_len > self.max_h or w_len > self.max_w:
            raise ValueError(
                f"Grid ({t_offset + t_len}, {h_len}, {w_len}) exceeds max ({self.max_t}, {self.max_h}, {self.max_w})"
            )
        pt = self.pos_t[:, t_offset : t_offset + t_len, :, :, :].expand(1, t_len, h_len, w_len, -1)
        ph = self.pos_h[:, :, :h_len, :, :].expand(1, t_len, h_len, w_len, -1)
        pw = self.pos_w[:, :, :, :w_len, :].expand(1, t_len, h_len, w_len, -1)
        pos_3d = torch.cat([pt, ph, pw], dim=-1)
        return pos_3d.reshape(1, t_len * h_len * w_len, self.hidden_dim).to(device=device, dtype=dtype)


class CameraViewEmbedding(nn.Module):
    """Learnable 1D Camera View Embeddings (`e_view in R^D`) with deterministic SHA-256 fallback.

    Maps canonical robot camera slots (`head`, `top`, `left_wrist`, `right_wrist`, `bottom`,
    `ext1`, `ext2`, `wrist`) to fixed embedding indices, and deterministically hashes unknown
    camera names via `hashlib.sha256` (NEVER Python's process-salted `hash()`).
    """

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

    def __init__(
        self,
        hidden_dim: int,
        max_cameras: int = 8,
        use_3d_pos: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_cameras = max(max_cameras, len(self.CANONICAL_VIEWS))
        self.use_3d_pos = use_3d_pos
        self.view_name_to_idx: Dict[str, int] = {
            name: idx for idx, name in enumerate(self.CANONICAL_VIEWS)
        }
        self.view_embeddings = nn.Embedding(self.max_cameras, hidden_dim)
        nn.init.normal_(self.view_embeddings.weight, mean=0.0, std=0.02)
        self.spatiotemporal_pos: Optional[SpatiotemporalRoPE3D] = (
            SpatiotemporalRoPE3D(hidden_dim=hidden_dim) if use_3d_pos else None
        )

    def get_view_index(self, camera_name_or_idx: Union[str, int]) -> int:
        """Deterministically resolve a camera name or integer index to `[0, max_cameras)`."""
        if isinstance(camera_name_or_idx, int):
            return camera_name_or_idx % self.max_cameras
        norm = str(camera_name_or_idx).strip().lower()
        if norm in self.view_name_to_idx:
            return self.view_name_to_idx[norm]
        digest = hashlib.sha256(norm.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], byteorder="big", signed=False) % self.max_cameras

    def get_view_vector(
        self,
        camera_name_or_idx: Union[str, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return 1D view embedding `[1, 1, D]` for a given camera name or index."""
        idx = self.get_view_index(camera_name_or_idx)
        idx_tensor = torch.tensor([idx], dtype=torch.long, device=device)
        return self.view_embeddings(idx_tensor).unsqueeze(1).to(dtype=dtype)

    def get_camera_embeddings(
        self,
        num_cameras: int,
        device: torch.device,
        dtype: torch.dtype,
        camera_names: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        """Return stacked camera embeddings of shape `[1, N_cam, 1, D]`."""
        indices = [
            self.get_view_index(
                camera_names[cam_i]
                if (camera_names is not None and cam_i < len(camera_names))
                else cam_i
            )
            for cam_i in range(num_cameras)
        ]
        idx_tensor = torch.tensor(indices, dtype=torch.long, device=device)
        return self.view_embeddings(idx_tensor).view(1, num_cameras, 1, self.hidden_dim).to(dtype=dtype)

    def forward(
        self,
        patch_tokens: torch.Tensor,
        num_cameras: int,
        num_latent_frames: int,
        patch_grid_h: int,
        patch_grid_w: int,
        camera_names: Optional[Sequence[str]] = None,
        t_offset: int = 0,
    ) -> torch.Tensor:
        """Add camera view embeddings (and optional 3D pos if `use_3d_pos=True`) to video tokens.

        Args:
            patch_tokens: `[B, N_cam, T_lat * H_p * W_p, D]` or `[B, N_cam * T_lat * H_p * W_p, D]`.
        Returns:
            Tokens of the exact same shape as input.
        """
        was_flat = patch_tokens.dim() == 3
        bsz = patch_tokens.shape[0]
        tokens_per_cam = num_latent_frames * patch_grid_h * patch_grid_w
        if was_flat:
            x = patch_tokens.view(bsz, num_cameras, tokens_per_cam, self.hidden_dim)
        else:
            x = patch_tokens

        view_tensor = self.get_camera_embeddings(
            num_cameras=num_cameras,
            device=x.device,
            dtype=x.dtype,
            camera_names=camera_names,
        )  # [1, N_cam, 1, D]

        x = x + view_tensor
        if self.spatiotemporal_pos is not None:
            pos_3d = self.spatiotemporal_pos(
                t_len=num_latent_frames,
                h_len=patch_grid_h,
                w_len=patch_grid_w,
                device=x.device,
                dtype=x.dtype,
                t_offset=t_offset,
            )  # [1, T_lat * H_p * W_p, D]
            x = x + pos_3d.unsqueeze(1)

        if was_flat:
            return x.reshape(bsz, num_cameras * tokens_per_cam, self.hidden_dim)
        return x
