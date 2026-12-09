"""DreamDojo Action-Conditioned Neural World Simulator (Sec. 4.5.3 & App. F.5, Eqs. 19-20).

Implements:
- `MultiViewCanvasTiler`:
    * `YAM` mode: Tiles 4 camera views into a `2 x 2` canvas at `480 x 640` (`240 x 320` per tile).
    * `DROID` mode: Tiles 3 camera views into a `1 x 3` canvas at `180 x 960` (`180 x 320` per tile),
      zero-padded along height by 12 pixels to `192 x 960` (both dims divisible by 16).
    * Also provides spatial latent-grid tiling/untiling (`tile_latents`, `untile_latents`) so
      GR00T 2 WAM receives true multi-view `[B, V, T_lat, C_lat, H_view, W_view]` latents.
- `DreamDojoEmbodimentAdapter`:
    * Explicit coordinate/normalization mapping `g(A_r)` (policy action -> WM action) and
      `g_inv` (WM state/action -> WAM proprioception of exact `spec.state_dim`), supporting
      YAM (`32-D <-> 14-D` or `32-D`) and DROID (`14-D <-> 8-D` or `14-D`).
- Eq. (19) — Autoregressive Chunk-Level Latent Rollout (`DreamDojoLatentWorldModel`):
    * Real **Action-Chunk-Conditioned Rectified-Flow DiT World Model** built directly on
      `groot2.models.dit.ActionChunkConditionedDiT` (Cosmos-Predict2.5 / DreamDojo).
    * Preserves per-latent-frame temporal action chunks (`4` actions/latent-frame for DROID
      `16 <-> 4 latent / 16 pixel frames`, `4` or `8` actions/latent-frame for YAM
      `12/24 <-> 3 latent / 12 pixel frames`) with ZERO temporal mean-pooling.
    * Runs multi-step Rectified Flow Euler denoising (`x_t = (1-sigma)*x0 + sigma*eps`,
      `v = eps - x0`) conditioned on context latents `C_r` and aligned action chunk `g(A_r)`.
    * Supports rolling `KVCacheConfig` / `AttentionOpWithKVCache` + `VideoSeqPos` AND real
      causal Wan 2.1/2.2 `FrozenVideoVAE` decoder caching (`use_cache=True` for YAM vs
      full-window decode for RoboLab/DROID per App. F.5 p. 93) while maintaining
      `C_{r+1} = Tail_2([C_r, F_r])`.
    * Supports `debug`, `tiny`, `small`, and `2b` presets.
- Eq. (20) — Conditioning Latent Noise Augmentation (`ConditioningLatentNoiseAugmenter`):
    * Perturbs context latents `C` via `C_tilde = (1 - sigma) * C + sigma * eps` with
      discrete `sigma in {0.0, 0.0245, 0.0480, 0.0925}` and probs `{0.2, 0.2, 0.4, 0.2}`.
- `VideoMAERewardDetector`:
    * Spatiotemporal 3D tubelet Transformer with 3D factorized sinusoidal + learnable
      positional embeddings, optional instruction-conditioned multi-head output (e.g.,
      9-instruction hardware sorting per App. F.5), and pretrained VideoMAE loading.
- `DreamDojoEnv`:
    * Closed-loop RL environment outputting BOTH tiled WM canvas latents (`z_hist` /
      `context_latents`) AND untiled multi-view camera latents (`history_video` /
      `multiview_latents`) + proprioception updated by the last executed action target
      (App. F.5 p. 93) with exact embodiment-aligned dimensions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from groot2.configs.model_config import (
    DEFAULT_EMBODIMENT_SPECS,
    EmbodimentTag,
    GR00T2Config,
)
from groot2.models.dit import (
    ActionChunkConditionedDiT,
    AttentionOpWithKVCache,
    KVCacheConfig,
    VideoSeqPos,
    apply_rotary_pos_emb,
    _apply_grouped_gate_residual,
    _apply_grouped_modulate,
)
from groot2.models.vae import FrozenVideoVAE
from groot2.models.wam import RectifiedFlowSchedule


# =============================================================================
# Multi-View Tiled Video Canvas (YAM 2x2 @ 480x640, DROID 1x3 @ 180x960 -> 192x960)
# =============================================================================


class MultiViewCanvasTiler:
    """Multi-camera spatial canvas tiler and untiler for DreamDojo (App. F.5, p. 92-93).

    - `YAM`: 4 camera views tiled into a `2 x 2` grid of `240 x 320` tiles -> `480 x 640` canvas.
    - `DROID`: 3 camera views tiled into a `1 x 3` row of `180 x 320` tiles -> `180 x 960`,
      zero-padded along height by 12 pixels to `192 x 960` so both spatial dimensions are
      divisible by 16 (`192 = 12 * 16`, `960 = 60 * 16`).
    """

    YAM_TILE_SIZE: Tuple[int, int] = (240, 320)
    YAM_CANVAS_SIZE: Tuple[int, int] = (480, 640)

    DROID_TILE_SIZE: Tuple[int, int] = (180, 320)
    DROID_UNPADDED_SIZE: Tuple[int, int] = (180, 960)
    DROID_CANVAS_SIZE: Tuple[int, int] = (192, 960)

    def __init__(self, mode: str = "YAM") -> None:
        self.mode = mode.upper()
        if self.mode not in ("YAM", "DROID"):
            raise ValueError(f"Unsupported canvas mode '{mode}'. Expected 'YAM' or 'DROID'.")

    @property
    def canvas_hw(self) -> Tuple[int, int]:
        return self.YAM_CANVAS_SIZE if self.mode == "YAM" else self.DROID_CANVAS_SIZE

    @property
    def tile_hw(self) -> Tuple[int, int]:
        return self.YAM_TILE_SIZE if self.mode == "YAM" else self.DROID_TILE_SIZE

    @property
    def num_views(self) -> int:
        return 4 if self.mode == "YAM" else 3

    @property
    def grid_rc(self) -> Tuple[int, int]:
        return (2, 2) if self.mode == "YAM" else (1, 3)

    @property
    def camera_names(self) -> Tuple[str, ...]:
        if self.mode == "YAM":
            return DEFAULT_EMBODIMENT_SPECS[EmbodimentTag.YAM].camera_names
        return DEFAULT_EMBODIMENT_SPECS[EmbodimentTag.DROID].camera_names

    @property
    def embodiment_tag(self) -> EmbodimentTag:
        return EmbodimentTag.YAM if self.mode == "YAM" else EmbodimentTag.DROID

    def _resize_views_if_needed(
        self,
        views: torch.Tensor,
        target_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """Resize `[..., N_cam, C, H, W]` to `target_hw` if `(H, W)` differ."""
        orig_shape = views.shape
        H, W = orig_shape[-2], orig_shape[-1]
        if (H, W) == target_hw:
            return views
        flat = views.reshape(-1, orig_shape[-3], H, W)
        resized = F.interpolate(flat, size=target_hw, mode="bilinear", align_corners=False)
        return resized.reshape(*orig_shape[:-2], target_hw[0], target_hw[1])

    def tile(self, views: torch.Tensor) -> torch.Tensor:
        """Tile multi-camera tensor `[..., N_cam, C, H_tile, W_tile]` -> `[..., C, H_canv, W_canv]`."""
        if views.ndim < 4:
            raise ValueError(f"Expected views with at least 4 dims [N_cam, C, H, W], got {views.shape}")

        N_cam = views.shape[-4]
        if self.mode == "YAM":
            if N_cam == 3:
                zero_cam = torch.zeros_like(views[..., :1, :, :, :])
                views = torch.cat([views, zero_cam], dim=-4)
            elif N_cam < 4:
                raise ValueError(f"YAM mode requires 3 or 4 camera views, got {N_cam}")
            views_4 = self._resize_views_if_needed(views[..., :4, :, :, :], self.YAM_TILE_SIZE)
            top_row = torch.cat([views_4[..., 0, :, :, :], views_4[..., 1, :, :, :]], dim=-1)
            bot_row = torch.cat([views_4[..., 2, :, :, :], views_4[..., 3, :, :, :]], dim=-1)
            return torch.cat([top_row, bot_row], dim=-2)

        if N_cam < 3:
            raise ValueError(f"DROID mode requires 3 camera views, got {N_cam}")
        views_3 = self._resize_views_if_needed(views[..., :3, :, :, :], self.DROID_TILE_SIZE)
        row_180x960 = torch.cat(
            [views_3[..., 0, :, :, :], views_3[..., 1, :, :, :], views_3[..., 2, :, :, :]],
            dim=-1,
        )
        pad_h = self.DROID_CANVAS_SIZE[0] - self.DROID_UNPADDED_SIZE[0]  # 12
        return F.pad(row_180x960, (0, 0, 0, pad_h), mode="constant", value=0.0)

    def untile(self, canvas: torch.Tensor) -> torch.Tensor:
        """Inverse of `tile`: splits `[..., C, H_canv, W_canv]` -> `[..., N_cam, C, H_tile, W_tile]`.

        Handles both canonical pixel canvas sizes (`480x640` / `192x960`) and arbitrary
        resized/latent canvas spatial grids cleanly.
        """
        H, W = int(canvas.shape[-2]), int(canvas.shape[-1])
        if self.mode == "YAM":
            if (H, W) == self.YAM_CANVAS_SIZE:
                th, tw = self.YAM_TILE_SIZE
                v0 = canvas[..., :th, :tw]
                v1 = canvas[..., :th, tw : 2 * tw]
                v2 = canvas[..., th : 2 * th, :tw]
                v3 = canvas[..., th : 2 * th, tw : 2 * tw]
                return torch.stack([v0, v1, v2, v3], dim=-4)
            # General 2x2 spatial split for scaled or latent canvases
            if H % 2 != 0 or W % 2 != 0:
                pad_h = H % 2
                pad_w = W % 2
                orig_lead = canvas.shape[:-3]
                c_ch = canvas.shape[-3]
                flat = canvas.reshape(-1, c_ch, H, W)
                flat = F.pad(flat, (0, pad_w, 0, pad_h), mode="replicate")
                H += pad_h
                W += pad_w
                canvas = flat.reshape(*orig_lead, c_ch, H, W)
            th, tw = H // 2, W // 2
            v0 = canvas[..., :th, :tw]
            v1 = canvas[..., :th, tw : 2 * tw]
            v2 = canvas[..., th : 2 * th, :tw]
            v3 = canvas[..., th : 2 * th, tw : 2 * tw]
            return torch.stack([v0, v1, v2, v3], dim=-4)

        # DROID mode (1 x 3 row)
        if (H, W) == self.DROID_CANVAS_SIZE:
            th, tw = self.DROID_TILE_SIZE
            unpadded = canvas[..., :th, :]
            v0 = unpadded[..., :, :tw]
            v1 = unpadded[..., :, tw : 2 * tw]
            v2 = unpadded[..., :, 2 * tw : 3 * tw]
            return torch.stack([v0, v1, v2], dim=-4)

        # General 1x3 spatial split for scaled or latent canvases
        if W % 3 != 0:
            pad_w = 3 - (W % 3)
            orig_lead = canvas.shape[:-3]
            c_ch = canvas.shape[-3]
            flat = canvas.reshape(-1, c_ch, H, W)
            flat = F.pad(flat, (0, pad_w, 0, 0), mode="replicate")
            W += pad_w
            canvas = flat.reshape(*orig_lead, c_ch, H, W)
        tw = W // 3
        v0 = canvas[..., :, :tw]
        v1 = canvas[..., :, tw : 2 * tw]
        v2 = canvas[..., :, 2 * tw : 3 * tw]
        return torch.stack([v0, v1, v2], dim=-4)

    def untile_latents(
        self,
        canvas_latents: torch.Tensor,
        target_view_hw: Optional[Tuple[int, int]] = None,
        patch_align: int = 2,
    ) -> torch.Tensor:
        """Untile 5D DreamDojo canvas latents `[B, C, T, H_c, W_c]` -> 6D `[B, V, T, C, H_v, W_v]`.

        Preserves every camera quadrant/tile with zero dropped features and guarantees
        `H_v` and `W_v` are divisible by `patch_align` (default 2 for Cosmos DiT `PatchEmbed`).
        """
        if canvas_latents.ndim != 5:
            raise ValueError(
                f"untile_latents expects 5D [B, C, T, H, W], got {tuple(canvas_latents.shape)}"
            )
        B, C, T, H_c, W_c = canvas_latents.shape
        # Convert [B, C, T, H_c, W_c] -> [B, T, C, H_c, W_c] so untile splits last two dims
        bt_c_hw = canvas_latents.permute(0, 2, 1, 3, 4).contiguous()
        views_btvchw = self.untile(bt_c_hw)  # [B, T, V, C, H_v, W_v]
        views_6d = views_btvchw.permute(0, 2, 1, 3, 4, 5).contiguous()  # [B, V, T, C, H_v, W_v]

        _, V, _, _, H_v, W_v = views_6d.shape
        if target_view_hw is not None:
            th, tw = int(target_view_hw[0]), int(target_view_hw[1])
        else:
            pa = max(1, int(patch_align))
            th = max(pa, ((H_v + pa - 1) // pa) * pa)
            tw = max(pa, ((W_v + pa - 1) // pa) * pa)

        if (H_v, W_v) != (th, tw):
            flat = views_6d.reshape(B * V * T, C, H_v, W_v)
            resized = F.interpolate(flat, size=(th, tw), mode="bilinear", align_corners=False)
            views_6d = resized.reshape(B, V, T, C, th, tw)
        return views_6d

    def tile_latents(
        self,
        views_6d: torch.Tensor,
        target_canvas_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Tile 6D multi-view latents `[B, V, T, C, H_v, W_v]` -> 5D `[B, C, T, H_c, W_c]`."""
        if views_6d.ndim != 6:
            raise ValueError(
                f"tile_latents expects 6D [B, V, T, C, H, W], got {tuple(views_6d.shape)}"
            )
        B, V, T, C, H_v, W_v = views_6d.shape
        if self.mode == "YAM":
            if V < 4:
                pad_v = views_6d[:, -1:, ...].expand(-1, 4 - V, -1, -1, -1, -1)
                v4 = torch.cat([views_6d, pad_v], dim=1)
            else:
                v4 = views_6d[:, :4]
            top = torch.cat([v4[:, 0], v4[:, 1]], dim=-1)  # [B, T, C, H_v, 2*W_v]
            bot = torch.cat([v4[:, 2], v4[:, 3]], dim=-1)
            canv_btchw = torch.cat([top, bot], dim=-2)  # [B, T, C, 2*H_v, 2*W_v]
        else:
            if V < 3:
                pad_v = views_6d[:, -1:, ...].expand(-1, 3 - V, -1, -1, -1, -1)
                v3 = torch.cat([views_6d, pad_v], dim=1)
            else:
                v3 = views_6d[:, :3]
            canv_btchw = torch.cat([v3[:, 0], v3[:, 1], v3[:, 2]], dim=-1)  # [B, T, C, H_v, 3*W_v]

        canv_5d = canv_btchw.permute(0, 2, 1, 3, 4).contiguous()  # [B, C, T, H_c, W_c]
        if target_canvas_hw is not None and (canv_5d.shape[-2], canv_5d.shape[-1]) != tuple(target_canvas_hw):
            th, tw = int(target_canvas_hw[0]), int(target_canvas_hw[1])
            flat = canv_5d.permute(0, 2, 1, 3, 4).reshape(B * T, C, canv_5d.shape[-2], canv_5d.shape[-1])
            resized = F.interpolate(flat, size=(th, tw), mode="bilinear", align_corners=False)
            canv_5d = resized.reshape(B, T, C, th, tw).permute(0, 2, 1, 3, 4).contiguous()
        return canv_5d


# =============================================================================
# Canonical Embodiment Coordinate Adapter g(.) / g_inv(.) (App. F.5, p. 93)
# =============================================================================


class DreamDojoEmbodimentAdapter:
    """Explicit coordinate & normalization adapter `g(.)` / `g_inv(.)` between GR00T 2 WAM and DreamDojo.

    Canonical mappings (locked to `groot2.configs.model_config.DEFAULT_EMBODIMENT_SPECS`):
      - **YAM**:
        * Full WAM `32-D`: `[L_pos(0:3), L_rot6d(3:9), L_grip(9), R_pos(10:13), R_rot6d(13:19),
          R_grip(19), L_joints(20:26), R_joints(26:32)]`
        * Compact DreamDojo YAM `14-D`: `[L_joints(6), L_grip(1), R_joints(6), R_grip(1)]`
          <-> indices `[20:26, 9:10, 26:32, 19:20]` of 32-D YAM!
        * UMI-Gripper `20-D`: first 20 dims `[0:20]` of 32-D YAM!
      - **DROID / RoboLab**:
        * Full WAM `14-D`: `[ee_pos(0:3), ee_rot(3:6), arm_joints(6:13), gripper(13)]`
        * Compact DreamDojo DROID `8-D`: `[arm_joints(7), gripper(1)]`
          <-> indices `[6:14]` of 14-D DROID!
    """

    YAM_14D_INDICES: Tuple[int, ...] = (20, 21, 22, 23, 24, 25, 9, 26, 27, 28, 29, 30, 31, 19)
    DROID_8D_INDICES: Tuple[int, ...] = (6, 7, 8, 9, 10, 11, 12, 13)

    def __init__(
        self,
        mode: str = "YAM",
        wm_action_dim: Optional[int] = None,
        wm_state_dim: Optional[int] = None,
        action_mean: Optional[torch.Tensor] = None,
        action_std: Optional[torch.Tensor] = None,
    ) -> None:
        self.mode = mode.upper()
        if self.mode not in ("YAM", "DROID"):
            raise ValueError(f"Unsupported DreamDojo mode {mode!r}; expected 'YAM' or 'DROID'")
        self.embodiment_tag = EmbodimentTag.YAM if self.mode == "YAM" else EmbodimentTag.DROID
        self.spec = DEFAULT_EMBODIMENT_SPECS[self.embodiment_tag]
        self.wam_state_dim = self.spec.state_dim
        self.wam_action_dim = self.spec.action_dim
        self.wm_action_dim = int(wm_action_dim) if wm_action_dim is not None else (
            self.spec.dreamdojo_action_dim or self.spec.action_dim
        )
        self.wm_state_dim = int(wm_state_dim) if wm_state_dim is not None else self.wm_action_dim
        self.action_mean = action_mean
        self.action_std = action_std

    def _indices_for_compact_dim(self, dim: int, target_dim: int) -> Optional[Tuple[int, ...]]:
        if dim == target_dim:
            return tuple(range(dim))
        if self.mode == "YAM" and target_dim == 32:
            if dim == 14:
                return self.YAM_14D_INDICES
            if dim == 20:
                return tuple(range(20))
        if self.mode == "DROID" and target_dim == 14:
            if dim == 8:
                return self.DROID_8D_INDICES
        return None

    def map_action_to_wm(self, policy_action: torch.Tensor) -> torch.Tensor:
        """Apply `g(A_r)`: map policy action `[..., D_pol]` into WM coordinates `[..., D_wm]`."""
        d_in = int(policy_action.shape[-1])
        d_wm = self.wm_action_dim
        if d_in == d_wm:
            out = policy_action
        else:
            idx = self._indices_for_compact_dim(d_wm, d_in)
            if idx is not None:
                idx_t = torch.tensor(idx, dtype=torch.long, device=policy_action.device)
                out = torch.index_select(policy_action, dim=-1, index=idx_t)
            else:
                # Reverse canonical scatter when d_in < d_wm via explicit mapping
                rev_idx = self._indices_for_compact_dim(d_in, d_wm)
                if rev_idx is not None:
                    out = torch.zeros(
                        (*policy_action.shape[:-1], d_wm),
                        dtype=policy_action.dtype,
                        device=policy_action.device,
                    )
                    idx_t = torch.tensor(rev_idx, dtype=torch.long, device=policy_action.device)
                    out.index_copy_(-1, idx_t, policy_action)
                elif d_wm < d_in:
                    # Explicit active prefix projection (e.g., compact test env with d_wm=8 vs 32)
                    out = policy_action[..., :d_wm]
                else:
                    raise ValueError(
                        f"Cannot map policy action dim {d_in} -> DreamDojo WM action dim {d_wm} "
                        f"for embodiment {self.mode}"
                    )

        if self.action_mean is not None and self.action_std is not None:
            mean = self.action_mean.to(device=out.device, dtype=out.dtype)
            std = self.action_std.to(device=out.device, dtype=out.dtype).clamp_min(1e-6)
            out = (out - mean) / std
        return out

    def map_state_to_wam(
        self,
        wm_state: torch.Tensor,
        target_state_dim: Optional[int] = None,
        allow_compact_prefix: bool = False,
    ) -> torch.Tensor:
        """Apply `g_inv`: map WM/env state `[..., D_in]` -> canonical WAM proprio `[..., target_state_dim]`.

        NEVER returns all-zeros for non-zero inputs; raises `ValueError` on incompatible dimensions.
        """
        d_target = int(target_state_dim if target_state_dim is not None else self.wam_state_dim)
        d_in = int(wm_state.shape[-1])
        if d_in <= 0:
            raise ValueError(f"Invalid empty state tensor with shape {tuple(wm_state.shape)}")
        if d_in == d_target:
            return wm_state

        idx = self._indices_for_compact_dim(d_in, d_target)
        if idx is not None:
            out = torch.zeros(
                (*wm_state.shape[:-1], d_target),
                dtype=wm_state.dtype,
                device=wm_state.device,
            )
            idx_t = torch.tensor(idx, dtype=torch.long, device=wm_state.device)
            out.index_copy_(-1, idx_t, wm_state)
            return out

        rev_idx = self._indices_for_compact_dim(d_target, d_in)
        if rev_idx is not None:
            idx_t = torch.tensor(rev_idx, dtype=torch.long, device=wm_state.device)
            return torch.index_select(wm_state, dim=-1, index=idx_t)

        if allow_compact_prefix and d_in < d_target:
            out = torch.zeros(
                (*wm_state.shape[:-1], d_target),
                dtype=wm_state.dtype,
                device=wm_state.device,
            )
            out[..., :d_in] = wm_state
            return out

        raise ValueError(
            f"Incompatible proprioception dimension {d_in} for embodiment '{self.mode}' "
            f"(expected {d_target} or canonical compact view)."
        )

    def map_action_to_wam(
        self,
        wm_action: torch.Tensor,
        target_action_dim: Optional[int] = None,
        allow_compact_prefix: bool = False,
    ) -> torch.Tensor:
        """Map compact WM action `[..., D_in]` -> canonical WAM action `[..., target_action_dim]`."""
        d_target = int(target_action_dim if target_action_dim is not None else self.wam_action_dim)
        return self.map_state_to_wam(
            wm_action,
            target_state_dim=d_target,
            allow_compact_prefix=allow_compact_prefix,
        )


# =============================================================================
# Eq. (20): Conditioning Latent Noise Augmentation
# =============================================================================


class ConditioningLatentNoiseAugmenter:
    """Discrete Conditioning Latent Noise Augmentation for DreamDojo Stabilization (Eq. 20).

    Perturbs context latents `C` via:
        `C_tilde = (1 - sigma) * C + sigma * eps`, `eps ~ N(0, I)`
    where `sigma in {0.0, 0.0245, 0.0480, 0.0925}` with probabilities `{0.2, 0.2, 0.4, 0.2}`.
    """

    SIGMA_LEVELS: Tuple[float, ...] = (0.0, 0.0245, 0.0480, 0.0925)
    SIGMA_PROBS: Tuple[float, ...] = (0.2, 0.2, 0.4, 0.2)

    def __init__(
        self,
        sigma_levels: Sequence[float] = SIGMA_LEVELS,
        sigma_probs: Sequence[float] = SIGMA_PROBS,
    ) -> None:
        if len(sigma_levels) != len(sigma_probs):
            raise ValueError("sigma_levels and sigma_probs must have equal length")
        total_p = sum(sigma_probs)
        if abs(total_p - 1.0) > 1e-5:
            raise ValueError(f"sigma_probs must sum to 1.0, got {total_p}")
        self.sigma_levels = tuple(float(s) for s in sigma_levels)
        self.sigma_probs = tuple(float(p) for p in sigma_probs)

    def sample_sigma(
        self,
        batch_size: int = 1,
        device: Union[str, torch.device] = "cpu",
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Sample discrete noise levels `sigma` for a batch of size `batch_size`."""
        probs = torch.tensor(self.sigma_probs, dtype=torch.float32, device=device)
        levels = torch.tensor(self.sigma_levels, dtype=torch.float32, device=device)
        indices = torch.multinomial(probs, num_samples=batch_size, replacement=True, generator=generator)
        return levels[indices]

    def augment(
        self,
        context_latents: torch.Tensor,
        sigma_override: Optional[Union[float, torch.Tensor]] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply Eq. (20): `C_tilde = (1 - sigma) * C + sigma * eps`."""
        B = context_latents.shape[0]
        if sigma_override is None:
            sigma = self.sample_sigma(batch_size=B, device=context_latents.device, generator=generator)
        elif isinstance(sigma_override, (int, float)):
            sigma = torch.full(
                (B,), float(sigma_override), dtype=context_latents.dtype, device=context_latents.device
            )
        else:
            sigma = sigma_override.to(device=context_latents.device, dtype=context_latents.dtype)

        sigma_b = sigma.view(B, *([1] * (context_latents.ndim - 1))).to(dtype=context_latents.dtype)
        eps = torch.randn(
            context_latents.shape,
            dtype=context_latents.dtype,
            device=context_latents.device,
            generator=generator,
        )
        c_tilde = (1.0 - sigma_b) * context_latents + sigma_b * eps
        return c_tilde, sigma


# =============================================================================
# Eq. (19): Autoregressive Chunk-Level Latent Rollout (ActionChunkConditionedDiT)
# =============================================================================


def update_context_sliding_tail(
    context_latents: torch.Tensor,
    future_latents: torch.Tensor,
    n_context: int = 2,
    time_dim: int = 2,
) -> torch.Tensor:
    """Compute Eq. (19) sliding-tail context update: `C_{r+1} = Tail_{N_c}([C_r, F_r])`."""
    concat = torch.cat([context_latents, future_latents], dim=time_dim)
    indices = torch.arange(
        concat.shape[time_dim] - n_context,
        concat.shape[time_dim],
        device=concat.device,
    )
    return torch.index_select(concat, dim=time_dim, index=indices)


def build_dreamdojo_dit_config(
    preset: str = "debug",
    latent_channels: int = 16,
    hidden_dim: Optional[int] = None,
    max_frames: int = 128,
) -> GR00T2Config:
    """Build a `GR00T2Config` tailored for `ActionChunkConditionedDiT` DreamDojo world models.

    Presets:
      - `"debug"`: fast CPU/GPU unit tests (`hidden_dim=128, layers=2, heads=4`, Wan 2.1 tiny VAE).
      - `"tiny"`: lightweight trainable WM (`hidden_dim=256, layers=4, heads=8`).
      - `"small"`: mid-scale WM (`hidden_dim=512, layers=8, heads=8`).
      - `"2b"`: exact NVIDIA DreamDojo 2B / Cosmos-Predict2.5-2B (`hidden_dim=2048, layers=28,
        heads=16, adaln_lora_dim=256, crossattn_emb_channels=1024`, Wan 2.1 16-ch VAE).
    """
    norm = str(preset).strip().lower()
    variant = "turbo" if latent_channels == 48 else "standard"
    cfg = GR00T2Config.from_preset(
        preset="2B" if norm == "2b" else norm,
        variant=variant,
        vae_latent_channels=int(latent_channels),
        max_frames=int(max_frames),
        use_condition_mask=True,
        concat_padding_mask=True,
    )
    if hidden_dim is not None and norm != "2b":
        h_dim = int(hidden_dim)
        # Choose a valid num_heads dividing hidden_dim cleanly with head_dim >= 12 (for 3D RoPE)
        n_heads = cfg.num_heads
        while n_heads > 1 and (h_dim % n_heads != 0 or (h_dim // n_heads) < 12):
            n_heads -= 1
        if h_dim % n_heads != 0:
            n_heads = 1
        cfg = GR00T2Config.from_preset(
            preset=norm,
            variant=variant,
            hidden_dim=h_dim,
            num_heads=n_heads,
            adaln_lora_dim=min(cfg.adaln_lora_dim, max(16, h_dim // 4)),
            crossattn_emb_channels=h_dim,
            crossattn_proj_in_channels=h_dim,
            text_dim=h_dim,
            vae_latent_channels=int(latent_channels),
            max_frames=int(max_frames),
            use_condition_mask=True,
            concat_padding_mask=True,
        )
    return cfg


class DreamDojoLatentWorldModel(nn.Module):
    """Action-Chunk-Conditioned Rectified-Flow DiT World Model (App. F.5, Eqs. 19-20).

    Built directly on `groot2.models.dit.ActionChunkConditionedDiT` (Cosmos-Predict2.5 /
    `external_repos/DreamDojo/cosmos_predict2/_src/predict2/action/networks/action_conditioned_minimal_v1_lvg_dit.py`):
      - Groups `temporal_compression_ratio` (default 4) robot actions per future latent frame
        via `action_embedder_B_D` and `action_embedder_B_3D` with ZERO temporal mean-pooling.
      - Runs multi-step Rectified Flow Euler denoising (`x_t = (1-sigma)*x0 + sigma*eps`,
        `v = eps - x0`) conditioned on context latents `C_r` (with Eq. 20 discrete noise
        augmentation during training / optional rollout) and action chunk `g(A_r)`.
      - Supports rolling `KVCacheConfig` / `AttentionOpWithKVCache` + `VideoSeqPos` streaming
        attention cache across autoregressive chunks.
      - Uses real causal Wan 2.1 / Wan 2.2 `FrozenVideoVAE` decoding with per-embodiment
        causal decoder cache (`use_cache=True` for YAM vs full-window decode for RoboLab/DROID
        per App. F.5 p. 93) while keeping history transitions `C_{r+1} = Tail_2([C_r, F_r])`
        purely in latent space to avoid decode->re-encode drift.
    """

    def __init__(
        self,
        latent_channels: int = 16,
        n_context: int = 2,
        n_future: int = 12,
        action_dim: int = 8,
        hidden_dim: Optional[int] = None,
        preset: str = "debug",
        mode: str = "YAM",
        temporal_compression_ratio: int = 4,
        num_denoising_steps: int = 4,
        use_kv_cache: bool = False,
        use_causal_vae_cache: Optional[bool] = None,
        dit_config: Optional[GR00T2Config] = None,
        vae: Optional[FrozenVideoVAE] = None,
    ) -> None:
        super().__init__()
        self.preset = str(preset).strip().lower()
        self.mode = mode.upper()
        self.latent_channels = int(latent_channels)
        self.n_context = int(n_context)
        self.n_future = int(n_future)
        self.action_dim = int(action_dim)
        self.temporal_compression_ratio = max(1, int(temporal_compression_ratio))
        self.num_denoising_steps = max(1, int(num_denoising_steps))
        self.use_kv_cache = bool(use_kv_cache)
        # App. F.5 p. 93: YAM retains causal VAE decoder cache; RoboLab/DROID decodes full window
        self.use_causal_vae_cache = (
            (self.mode == "YAM") if use_causal_vae_cache is None else bool(use_causal_vae_cache)
        )

        self.dit_config = dit_config or build_dreamdojo_dit_config(
            preset=self.preset,
            latent_channels=self.latent_channels,
            hidden_dim=hidden_dim,
            max_frames=max(128, (self.n_context + self.n_future) * 8),
        )
        self.hidden_dim = int(self.dit_config.hidden_dim)

        # Action-Chunk-Conditioned Rectified-Flow DiT backbone (Cosmos-Predict2.5 / DreamDojo)
        act_hid = (
            self.hidden_dim * 4
            if self.preset == "2b"
            else max(self.hidden_dim * 2, self.action_dim * self.temporal_compression_ratio * 2)
        )
        self.dit = ActionChunkConditionedDiT(
            config=self.dit_config,
            action_dim=self.action_dim,
            temporal_compression_ratio=self.temporal_compression_ratio,
            hidden_dim_in_action_embedder=act_hid,
        )

        # Learned unconditional prompt token bank for action-conditioned cross-attention
        # (used when no explicit Cosmos-Reason1 text embedding is passed)
        self.null_text_emb = nn.Parameter(
            torch.zeros(1, 1, self.dit_config.crossattn_emb_channels)
        )
        nn.init.normal_(self.null_text_emb, mean=0.0, std=0.02)

        # Eq. (20) Conditioning Latent Noise Augmenter & Rectified Flow Schedule
        self.noise_augmenter = ConditioningLatentNoiseAugmenter()
        self.flow_schedule = RectifiedFlowSchedule(
            train_time_distribution="logitnormal",
            shift=5.0,
            decoupled_time_prob=0.0,
        )

        # Rolling per-layer AttentionOpWithKVCache wrappers (Cosmos-Predict2.5 kv_cache.py)
        self.streaming_kv_caches = nn.ModuleList(
            [
                AttentionOpWithKVCache(block.self_attn._sdpa_bshd, max_cache_size=self.n_context)
                for block in self.dit.blocks
            ]
        )
        self._kv_chunk_idx: int = 0
        self._kv_batch_size: Optional[int] = None

        # Real Frozen Wan 2.1 / Wan 2.2 Causal 3D Video VAE for pixel decoding/encoding
        self.vae = vae if vae is not None else FrozenVideoVAE(self.dit_config)
        self._vae_cache_batch_size: Optional[int] = None

    def reset_kv_cache(self) -> None:
        """Reset rolling DiT KV caches across all blocks."""
        self._kv_chunk_idx = 0
        self._kv_batch_size = None
        for cache_op in self.streaming_kv_caches:
            cache_op.reset_kv_cache(max_cache_size=self.n_context)

    def reset_decoder_cache(self) -> None:
        """Reset causal Wan VAE streaming decoder cache (call between episodes)."""
        self._vae_cache_batch_size = None
        self.vae.reset_cache()

    def reset_caches(self) -> None:
        """Reset both DiT rolling KV cache and causal Wan VAE streaming cache."""
        self.reset_kv_cache()
        self.reset_decoder_cache()

    def load_cosmos_predict25_checkpoint(
        self,
        path_or_state_dict: Union[str, Path, Dict[str, torch.Tensor]],
        strict: bool = False,
        map_location: Union[str, torch.device] = "cpu",
    ) -> Dict[str, List[str]]:
        """Load pretrained Cosmos-Predict2.5 / DreamDojo 2B weights into `self.dit`."""
        return self.dit.load_cosmos_predict25_checkpoint(
            path_or_state_dict, strict=strict, map_location=map_location
        )

    def _align_action_chunk(
        self,
        action_chunk: torch.Tensor,
        n_future_latents: int,
    ) -> torch.Tensor:
        """Temporally align `action_chunk` `[B, H_act, D_act]` -> `[B, n_future * k, D_act]`.

        Preserves exact per-latent-frame temporal action order (ZERO temporal mean-pooling!).
        """
        if action_chunk.ndim == 2:
            action_chunk = action_chunk.unsqueeze(0)
        B, H_act, D_act = action_chunk.shape
        if D_act != self.action_dim:
            raise ValueError(
                f"Expected action_dim={self.action_dim}, got action_chunk with shape {tuple(action_chunk.shape)}"
            )
        target_len = n_future_latents * self.temporal_compression_ratio
        if H_act == target_len:
            return action_chunk
        if H_act == 1:
            return action_chunk.expand(B, target_len, D_act).contiguous()
        # Preserve exact temporal progression via 1D linear temporal resampling
        aligned = F.interpolate(
            action_chunk.transpose(1, 2),
            size=target_len,
            mode="linear",
            align_corners=True,
        ).transpose(1, 2).contiguous()
        return aligned

    def _pad_spatial_for_patchify(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Pad `[B, C, T, H, W]` if `H` or `W` is not divisible by `dit.patch_spatial`."""
        ps = self.dit.patch_spatial
        H, W = int(x.shape[-2]), int(x.shape[-1])
        pad_h = (ps - (H % ps)) % ps
        pad_w = (ps - (W % ps)) % ps
        if pad_h == 0 and pad_w == 0:
            return x, (0, 0)
        x_pad = F.pad(x, (0, pad_w, 0, pad_h, 0, 0), mode="replicate")
        return x_pad, (pad_h, pad_w)

    def _get_crossattn_context(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        crossattn_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if crossattn_emb is not None:
            return crossattn_emb.to(device=device, dtype=dtype)
        return self.null_text_emb.expand(batch_size, -1, -1).to(device=device, dtype=dtype)

    def _forward_dit_streaming_kv(
        self,
        x_B_C_T_H_W: torch.Tensor,
        timesteps_B_T: torch.Tensor,
        crossattn_emb: torch.Tensor,
        action: torch.Tensor,
        condition_video_input_mask_B_C_T_H_W: torch.Tensor,
        kv_cache_cfg: KVCacheConfig,
        t_frame_offset: int = 0,
    ) -> torch.Tensor:
        """Run `self.dit` blocks using rolling `AttentionOpWithKVCache` and global `VideoSeqPos`."""
        dit = self.dit
        bsz, _, t_lat, h_lat, w_lat = x_B_C_T_H_W.shape

        # Per-latent-frame action chunk embedding (exact ActionChunkConditionedDiT logic)
        k = dit.num_action_per_latent_frame
        t_act_lat = action.shape[1] // k
        act_grouped = action.reshape(bsz, t_act_lat, k * dit.action_dim)
        act_emb_D = dit.action_embedder_B_D(act_grouped)
        act_emb_3D = dit.action_embedder_B_3D(act_grouped)

        if t_act_lat < t_lat:
            n_ctx = t_lat - t_act_lat
            zero_d = torch.zeros((bsz, n_ctx, dit.model_channels), device=act_emb_D.device, dtype=act_emb_D.dtype)
            zero_3d = torch.zeros((bsz, n_ctx, 3 * dit.model_channels), device=act_emb_3D.device, dtype=act_emb_3D.dtype)
            act_emb_D = torch.cat([zero_d, act_emb_D], dim=1)
            act_emb_3D = torch.cat([zero_3d, act_emb_3D], dim=1)
        elif t_act_lat > t_lat:
            act_emb_D = act_emb_D[:, :t_lat, :]
            act_emb_3D = act_emb_3D[:, :t_lat, :]

        fut_mask = (1.0 - condition_video_input_mask_B_C_T_H_W[:, 0, :, 0, 0]).unsqueeze(-1)
        act_emb_D = act_emb_D * fut_mask.to(dtype=act_emb_D.dtype)
        act_emb_3D = act_emb_3D * fut_mask.to(dtype=act_emb_3D.dtype)

        x_in = x_B_C_T_H_W
        if dit.use_condition_mask:
            x_in = torch.cat([x_in, condition_video_input_mask_B_C_T_H_W.type_as(x_in)], dim=1)
        if dit.concat_padding_mask:
            pad = torch.zeros((bsz, 1, t_lat, h_lat, w_lat), device=x_in.device, dtype=x_in.dtype)
            x_in = torch.cat([x_in, pad], dim=1)

        x_5d = dit.x_embedder(x_in)  # [B, T_p, H_p, W_p, D]
        _, t_p, h_p, w_p, _ = x_5d.shape

        # Global streaming 3D coordinates via VideoSeqPos
        seq_pos = VideoSeqPos(T=t_p, H=h_p, W=w_p, device=x_5d.device)
        if t_frame_offset > 0:
            seq_pos = VideoSeqPos(
                T=t_p,
                H=h_p,
                W=w_p,
                pos_h=seq_pos.pos_h,
                pos_w=seq_pos.pos_w,
                pos_t=seq_pos.pos_t + int(t_frame_offset),
            )
        rope_emb = dit.pos_embedder.generate_embeddings_from_seq_pos(seq_pos)
        ctx = dit._project_crossattn_context(crossattn_emb)

        t_in = timesteps_B_T.float() if dit.use_wan_fp32_strategy else timesteps_B_T
        t_emb, adaln_lora = dit.t_embedder(t_in)
        t_emb = dit.t_embedding_norm(t_emb + act_emb_D.to(dtype=t_emb.dtype))
        if adaln_lora is not None:
            adaln_lora = adaln_lora + act_emb_3D.to(dtype=adaln_lora.dtype)

        tokens_per_frame = h_p * w_p
        x_flat = rearrange(x_5d, "b t h w d -> b (t h w) d")
        spans = [(f, f * tokens_per_frame, (f + 1) * tokens_per_frame) for f in range(t_p)]

        for block, kv_op in zip(dit.blocks, self.streaming_kv_caches):
            s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = block._compute_modulations(t_emb, adaln_lora)
            x_mod1 = _apply_grouped_modulate(x_flat, block.layer_norm_self_attn, s1, sc1, spans)

            sa = block.self_attn
            q, k_t, v_t = sa._proj_bshd(x_mod1, x_mod1, rope_emb=rope_emb, rope_len=x_mod1.shape[1])
            attn_bshd = kv_op(q, k_t, v_t, kv_cache_cfg=kv_cache_cfg)
            attn_out = sa.output_dropout(sa.output_proj(attn_bshd))
            x_flat = _apply_grouped_gate_residual(x_flat, attn_out, g1, spans)

            x_mod2 = _apply_grouped_modulate(x_flat, block.layer_norm_cross_attn, s2, sc2, spans)
            cross_out = block.cross_attn.forward_cross_attn(x_mod2, ctx, context_mask=None)
            x_flat = _apply_grouped_gate_residual(x_flat, cross_out, g2, spans)

            x_mod3 = _apply_grouped_modulate(x_flat, block.layer_norm_mlp, s3, sc3, spans)
            mlp_out = block.mlp(x_mod3)
            x_flat = _apply_grouped_gate_residual(x_flat, mlp_out, g3, spans)

        x_5d_out = rearrange(x_flat, "b (t h w) d -> b t h w d", t=t_p, h=h_p, w=w_p)
        x_proj = dit.final_layer(x_5d_out, t_emb, adaln_lora_B_T_3D=adaln_lora)
        return dit.unpatchify(x_proj)

    def predict_velocity(
        self,
        context_latents: torch.Tensor,
        noisy_future_latents: torch.Tensor,
        action_chunk: torch.Tensor,
        sigma_future: Union[float, torch.Tensor],
        sigma_context: Union[float, torch.Tensor] = 0.0,
        crossattn_emb: Optional[torch.Tensor] = None,
        use_kv_cache: Optional[bool] = None,
        store_kv: bool = False,
    ) -> torch.Tensor:
        """Predict Rectified Flow velocity `v = eps - x0` on `[context | future]` latents."""
        B, C_lat, N_c, H_lat, W_lat = context_latents.shape
        N_f = noisy_future_latents.shape[2]
        device = context_latents.device
        dtype = context_latents.dtype

        x_full = torch.cat([context_latents, noisy_future_latents], dim=2)  # [B, C, N_c+N_f, H, W]
        x_pad, (pad_h, pad_w) = self._pad_spatial_for_patchify(x_full)
        _, _, T_tot, H_p, W_p = x_pad.shape

        cond_mask = torch.zeros((B, 1, T_tot, H_p, W_p), device=device, dtype=dtype)
        cond_mask[:, :, :N_c] = 1.0

        # Build per-latent-frame timesteps [B, N_c + N_f]
        if isinstance(sigma_context, torch.Tensor):
            s_ctx = sigma_context.to(device=device, dtype=dtype).reshape(B, 1).expand(B, N_c)
        else:
            s_ctx = torch.full((B, N_c), float(sigma_context), device=device, dtype=dtype)

        if isinstance(sigma_future, torch.Tensor):
            s_fut = sigma_future.to(device=device, dtype=dtype).reshape(B, 1).expand(B, N_f)
        else:
            s_fut = torch.full((B, N_f), float(sigma_future), device=device, dtype=dtype)

        t_B_T = torch.cat([s_ctx, s_fut], dim=1)
        aligned_actions = self._align_action_chunk(action_chunk, n_future_latents=N_f)
        ctx_emb = self._get_crossattn_context(B, device=device, dtype=dtype, crossattn_emb=crossattn_emb)

        eff_kv = self.use_kv_cache if use_kv_cache is None else bool(use_kv_cache)
        if eff_kv:
            if self._kv_batch_size is not None and self._kv_batch_size != B:
                self.reset_kv_cache()
            self._kv_batch_size = B
            kv_cfg = KVCacheConfig(
                run_with_kv=(self._kv_chunk_idx > 0 and not store_kv),
                store_kv=store_kv,
                current_idx=self._kv_chunk_idx,
            )
            v_pad = self._forward_dit_streaming_kv(
                x_B_C_T_H_W=x_pad,
                timesteps_B_T=t_B_T,
                crossattn_emb=ctx_emb,
                action=aligned_actions,
                condition_video_input_mask_B_C_T_H_W=cond_mask,
                kv_cache_cfg=kv_cfg,
                t_frame_offset=self._kv_chunk_idx * N_f,
            )
        else:
            v_pad = self.dit(
                x_B_C_T_H_W=x_pad,
                timesteps_B_T=t_B_T,
                crossattn_emb=ctx_emb,
                action=aligned_actions,
                condition_video_input_mask_B_C_T_H_W=cond_mask,
                timesteps_are_scaled_1000=False,
            )

        if pad_h > 0 or pad_w > 0:
            v_full = v_pad[..., :H_lat, :W_lat]
        else:
            v_full = v_pad
        return v_full[:, :, N_c:, :, :]

    def compute_training_loss(
        self,
        context_latents: torch.Tensor,
        target_future_latents: torch.Tensor,
        action_chunk: torch.Tensor,
        apply_noise_aug: bool = True,
        crossattn_emb: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        """Train DreamDojo DiT via Rectified Flow + Eq. (20) discrete context noise augmentation."""
        B = context_latents.shape[0]
        device = context_latents.device
        dtype = context_latents.dtype

        if apply_noise_aug:
            c_in, sigma_ctx = self.noise_augmenter.augment(context_latents, generator=generator)
        else:
            c_in = context_latents
            sigma_ctx = torch.zeros((B,), dtype=dtype, device=device)

        sigma_fut = self.flow_schedule.sample_sigmas(
            batch_size=B, device=device, dtype=dtype, generator=generator
        )
        eps = torch.randn(
            target_future_latents.shape, dtype=dtype, device=device, generator=generator
        )
        f_noisy, v_target = self.flow_schedule.interpolate(target_future_latents, eps, sigma_fut)

        v_pred = self.predict_velocity(
            context_latents=c_in,
            noisy_future_latents=f_noisy,
            action_chunk=action_chunk,
            sigma_future=sigma_fut,
            sigma_context=sigma_ctx,
            crossattn_emb=crossattn_emb,
            use_kv_cache=False,
        )
        loss = F.mse_loss(v_pred, v_target)
        return {
            "loss": loss,
            "v_pred": v_pred,
            "v_target": v_target,
            "sigma_context": sigma_ctx,
            "sigma_future": sigma_fut,
        }

    def forward_chunk(
        self,
        context_latents: torch.Tensor,
        action_chunk: torch.Tensor,
        apply_noise_aug: bool = True,
        num_denoising_steps: Optional[int] = None,
        crossattn_emb: Optional[torch.Tensor] = None,
        use_kv_cache: Optional[bool] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate `N_f` future latents `F_r` via multi-step Rectified Flow Euler denoising and Eq. (19).

        Args:
            context_latents: `C_r` of shape `[B, C_lat, N_c, H_lat, W_lat]`.
            action_chunk: `g(A_r)` of shape `[B, H_act, D_act]` (temporally preserved, zero pooling).
            apply_noise_aug: Apply Eq. (20) discrete context noise augmentation to `C_r`.
            num_denoising_steps: Number of Rectified Flow Euler steps from `sigma=1.0 -> 0.0`.
            crossattn_emb: Optional cross-attention conditioning tensor.
            use_kv_cache: Override instance `self.use_kv_cache` for rolling KV cache streaming.
            generator: Optional deterministic RNG generator.

        Returns:
            Tuple of `(future_latents F_r, next_context C_{r+1}, sampled_sigma)`.
        """
        B, C_lat, N_c, H_lat, W_lat = context_latents.shape
        if N_c != self.n_context:
            raise ValueError(f"Expected N_c={self.n_context} context frames, got {N_c}")

        if apply_noise_aug:
            c_in, sampled_sigma = self.noise_augmenter.augment(context_latents, generator=generator)
        else:
            c_in = context_latents
            sampled_sigma = torch.zeros((B,), dtype=context_latents.dtype, device=context_latents.device)

        steps = self.num_denoising_steps if num_denoising_steps is None else max(1, int(num_denoising_steps))
        sigmas = torch.linspace(1.0, 0.0, steps + 1, device=context_latents.device, dtype=torch.float32)

        # Initialize pure Gaussian noise at sigma = 1.0
        f_t = torch.randn(
            (B, C_lat, self.n_future, H_lat, W_lat),
            dtype=context_latents.dtype,
            device=context_latents.device,
            generator=generator,
        )

        eff_kv = self.use_kv_cache if use_kv_cache is None else bool(use_kv_cache)

        for step_idx in range(steps):
            sigma_curr = float(sigmas[step_idx].item())
            sigma_next = float(sigmas[step_idx + 1].item())
            dt = sigma_curr - sigma_next
            v_fut = self.predict_velocity(
                context_latents=c_in,
                noisy_future_latents=f_t,
                action_chunk=action_chunk,
                sigma_future=sigma_curr,
                sigma_context=sampled_sigma,
                crossattn_emb=crossattn_emb,
                use_kv_cache=eff_kv,
                store_kv=False,
            )
            # Exact Rectified Flow reverse Euler step (v = eps - x0 => dx/dsigma = v)
            f_t = f_t - dt * v_fut

        future_latents = f_t
        next_context = update_context_sliding_tail(
            context_latents=context_latents,
            future_latents=future_latents,
            n_context=self.n_context,
            time_dim=2,
        )

        # Commit clean tail context frames into rolling KV cache for subsequent autoregressive rounds
        if eff_kv:
            with torch.no_grad():
                _ = self.predict_velocity(
                    context_latents=next_context.detach(),
                    noisy_future_latents=future_latents[:, :, :1].detach(),
                    action_chunk=action_chunk[:, : self.temporal_compression_ratio].detach(),
                    sigma_future=0.0,
                    sigma_context=0.0,
                    crossattn_emb=crossattn_emb,
                    use_kv_cache=True,
                    store_kv=True,
                )
            self._kv_chunk_idx += 1

        return future_latents, next_context, sampled_sigma

    @torch.no_grad()
    def decode_to_canvas(
        self,
        latents: torch.Tensor,
        canvas_hw: Tuple[int, int],
        use_cache: Optional[bool] = None,
        context_prefix_latents: Optional[torch.Tensor] = None,
        drop_conditioning_prefix_frames: int = 0,
    ) -> torch.Tensor:
        """Decode latent video `[B, C_lat, T, H_lat, W_lat]` to pixel canvas `[B, 3, T_out, H_canv, W_canv]`.

        Follows App. F.5 (p. 93):
          - **YAM (`use_cache=True`)**: Retains causal Wan VAE decoder cache across rollout
            rounds, decoding ONLY newly generated latents after round 0.
          - **RoboLab/DROID (`use_cache=False`)**: Decodes full `[C_r, F_r]` window at every
            round and drops the 5-frame conditioning prefix when requested.
        """
        eff_cache = self.use_causal_vae_cache if use_cache is None else bool(use_cache)
        B = int(latents.shape[0])

        if eff_cache:
            if self._vae_cache_batch_size is not None and self._vae_cache_batch_size != B:
                self.reset_decoder_cache()
            self._vae_cache_batch_size = B
            rgb_5d = self.vae.decode_latents(latents, bypass=False, use_cache=True, clamp=True)
            assert rgb_5d is not None
        else:
            decode_in = (
                torch.cat([context_prefix_latents, latents], dim=2)
                if context_prefix_latents is not None
                else latents
            )
            rgb_5d = self.vae.decode_latents(decode_in, bypass=False, use_cache=False, clamp=True)
            assert rgb_5d is not None
            if drop_conditioning_prefix_frames > 0 and rgb_5d.shape[2] > drop_conditioning_prefix_frames:
                rgb_5d = rgb_5d[:, :, drop_conditioning_prefix_frames:, :, :]

        # Resize decoded pixel frames to target canvas resolution if needed
        B_out, C_rgb, T_pix, H_out, W_out = rgb_5d.shape
        if (H_out, W_out) != tuple(canvas_hw):
            flat = rgb_5d.permute(0, 2, 1, 3, 4).reshape(B_out * T_pix, C_rgb, H_out, W_out)
            resized = F.interpolate(flat, size=canvas_hw, mode="bilinear", align_corners=False)
            rgb_5d = resized.view(B_out, T_pix, C_rgb, canvas_hw[0], canvas_hw[1]).permute(0, 2, 1, 3, 4).contiguous()
        return rgb_5d


# =============================================================================
# VideoMAE Binary / Multi-Instruction Success Detector (App. F.5, p. 94)
# =============================================================================


def build_3d_sinusoidal_pos_embed(
    t_len: int,
    h_len: int,
    w_len: int,
    embed_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Factorized 3D sinusoidal spatiotemporal positional embedding `[1, T*H*W, D]`."""
    dim_t = (embed_dim // 6) * 2
    dim_h = (embed_dim // 6) * 2
    dim_w = embed_dim - dim_t - dim_h
    if dim_w % 2 == 1:
        dim_w -= 1
    rem = embed_dim - (dim_t + dim_h + dim_w)

    def _sincos_1d(length: int, dim: int) -> torch.Tensor:
        if dim <= 0:
            return torch.zeros((length, 0), device=device, dtype=torch.float32)
        half = dim // 2
        pos = torch.arange(length, device=device, dtype=torch.float32)
        omega = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half, 1)
        )
        angles = torch.outer(pos, omega)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    emb_t = _sincos_1d(t_len, dim_t)[:, None, None, :].expand(t_len, h_len, w_len, -1)
    emb_h = _sincos_1d(h_len, dim_h)[None, :, None, :].expand(t_len, h_len, w_len, -1)
    emb_w = _sincos_1d(w_len, dim_w)[None, None, :, :].expand(t_len, h_len, w_len, -1)
    parts = [emb_t, emb_h, emb_w]
    if rem > 0:
        parts.append(torch.zeros((t_len, h_len, w_len, rem), device=device, dtype=torch.float32))
    pos_3d = torch.cat(parts, dim=-1).reshape(1, t_len * h_len * w_len, embed_dim)
    return pos_3d.to(dtype=dtype)


class VideoMAERewardDetector(nn.Module):
    """Spatiotemporal 3D Tubelet Transformer Binary / Multi-Instruction Success Detector (App. F.5).

    Fixes & features:
      - Exact 3D factorized sinusoidal + learnable spatiotemporal positional embeddings applied
        to ALL tubelet tokens (plus learnable CLS positional embedding).
      - Optional instruction-conditioned multi-head output (`num_instructions=9` for 9-instruction
        hardware sorting per App. F.5 p. 94, or `1` for single-task binary classification).
      - Supports loading pretrained VideoMAE weights via local checkpoint path OR HuggingFace
        `transformers.VideoMAEForVideoClassification` / `VideoMAEModel`.
    """

    def __init__(
        self,
        in_channels: int = 3,
        tubelet_size: Tuple[int, int, int] = (2, 16, 16),
        eval_hw: Tuple[int, int] = (64, 64),
        embed_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        success_threshold: float = 0.5,
        num_instructions: int = 1,
        instruction_names: Optional[Sequence[str]] = None,
        max_grid_t: int = 64,
        max_grid_h: int = 32,
        max_grid_w: int = 32,
        pretrained_model_name_or_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.tubelet_size = tuple(int(x) for x in tubelet_size)
        self.eval_hw = tuple(int(x) for x in eval_hw)
        self.embed_dim = int(embed_dim)
        self.success_threshold = float(success_threshold)
        self.num_instructions = max(1, int(num_instructions))
        self.instruction_to_id: Dict[str, int] = (
            {str(name).strip().lower(): i for i, name in enumerate(instruction_names)}
            if instruction_names is not None
            else {}
        )
        self.max_grid_t = int(max_grid_t)
        self.max_grid_h = int(max_grid_h)
        self.max_grid_w = int(max_grid_w)

        self.hf_backbone: Optional[nn.Module] = None

        self.tubelet_embed = nn.Conv3d(
            in_channels=self.in_channels,
            out_channels=self.embed_dim,
            kernel_size=self.tubelet_size,
            stride=self.tubelet_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.cls_pos_embed = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.cls_pos_embed, std=0.02)

        # Learnable factorized 3D spatiotemporal positional embeddings (added on top of 3D sin-cos!)
        dim_t = self.embed_dim // 4
        dim_h = self.embed_dim // 4
        dim_w = self.embed_dim - dim_t - dim_h
        self.pos_embed_t = nn.Parameter(torch.zeros(1, self.max_grid_t, 1, 1, dim_t))
        self.pos_embed_h = nn.Parameter(torch.zeros(1, 1, self.max_grid_h, 1, dim_h))
        self.pos_embed_w = nn.Parameter(torch.zeros(1, 1, 1, self.max_grid_w, dim_w))
        nn.init.trunc_normal_(self.pos_embed_t, std=0.02)
        nn.init.trunc_normal_(self.pos_embed_h, std=0.02)
        nn.init.trunc_normal_(self.pos_embed_w, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=num_heads,
            dim_feedforward=self.embed_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(self.embed_dim)
        self.head = nn.Linear(self.embed_dim, self.num_instructions)

        if pretrained_model_name_or_path is not None:
            self.load_pretrained_weights(pretrained_model_name_or_path)

    def get_3d_pos_embed(
        self,
        t_grid: int,
        h_grid: int,
        w_grid: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return combined 3D factorized sinusoidal + learnable pos embeddings `[1, T*H*W, D]`."""
        sin_pos = build_3d_sinusoidal_pos_embed(
            t_len=t_grid, h_len=h_grid, w_len=w_grid, embed_dim=self.embed_dim, device=device, dtype=dtype
        )

        # Interpolate learnable factorized 1D tables cleanly if grid exceeds initial max
        pt = self.pos_embed_t[:, : min(t_grid, self.max_grid_t)]
        if t_grid > self.max_grid_t:
            pt = F.interpolate(
                self.pos_embed_t.squeeze(2).squeeze(2).transpose(1, 2),
                size=t_grid,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2).unsqueeze(2).unsqueeze(2)
        ph = self.pos_embed_h[:, :, : min(h_grid, self.max_grid_h)]
        if h_grid > self.max_grid_h:
            ph = F.interpolate(
                self.pos_embed_h.squeeze(1).squeeze(2).transpose(1, 2),
                size=h_grid,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2).unsqueeze(1).unsqueeze(3)
        pw = self.pos_embed_w[:, :, :, : min(w_grid, self.max_grid_w)]
        if w_grid > self.max_grid_w:
            pw = F.interpolate(
                self.pos_embed_w.squeeze(1).squeeze(1).transpose(1, 2),
                size=w_grid,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2).unsqueeze(1).unsqueeze(1)

        learn_3d = torch.cat(
            [
                pt.expand(1, t_grid, h_grid, w_grid, -1),
                ph.expand(1, t_grid, h_grid, w_grid, -1),
                pw.expand(1, t_grid, h_grid, w_grid, -1),
            ],
            dim=-1,
        ).reshape(1, t_grid * h_grid * w_grid, self.embed_dim)
        return sin_pos + learn_3d.to(device=device, dtype=dtype)

    def load_pretrained_weights(
        self,
        path_or_hf_id: Union[str, Path],
        strict: bool = False,
    ) -> Dict[str, Any]:
        """Load pretrained VideoMAE weights from a local checkpoint or HuggingFace `transformers`."""
        p = Path(path_or_hf_id)
        if p.exists() and p.is_file():
            if p.suffix == ".safetensors":
                from safetensors.torch import load_file

                state = load_file(str(p), device="cpu")
            else:
                raw = torch.load(str(p), map_location="cpu", weights_only=False)
                if isinstance(raw, dict):
                    for key in ("state_dict", "model", "reward_detector"):
                        if key in raw and isinstance(raw[key], dict):
                            raw = raw[key]
                            break
                state = raw
            incompat = self.load_state_dict(state, strict=strict)
            return {
                "source": "checkpoint",
                "missing": list(incompat.missing_keys),
                "unexpected": list(incompat.unexpected_keys),
            }

        # Load pretrained HuggingFace VideoMAE backbone (`transformers.VideoMAEModel`)
        from transformers import VideoMAEModel

        backbone = VideoMAEModel.from_pretrained(str(path_or_hf_id))
        hf_dim = int(backbone.config.hidden_size)
        self.hf_backbone = backbone
        if hf_dim != self.embed_dim:
            self.head = nn.Linear(hf_dim, self.num_instructions)
            self.embed_dim = hf_dim
        if hasattr(backbone.config, "image_size"):
            sz = int(backbone.config.image_size)
            self.eval_hw = (sz, sz)
        return {"source": "huggingface", "model_id": str(path_or_hf_id), "hidden_size": hf_dim}

    def _resolve_instruction_ids(
        self,
        instruction_id: Optional[Union[int, str, Sequence[Union[int, str]], torch.Tensor]],
        batch_size: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if instruction_id is None:
            return None
        if isinstance(instruction_id, torch.Tensor):
            ids = instruction_id.to(device=device, dtype=torch.long).reshape(-1)
            if ids.numel() == 1 and batch_size > 1:
                ids = ids.expand(batch_size)
            return ids
        if isinstance(instruction_id, int):
            return torch.full((batch_size,), instruction_id, dtype=torch.long, device=device)
        if isinstance(instruction_id, str):
            idx = self.instruction_to_id.get(instruction_id.strip().lower(), 0)
            return torch.full((batch_size,), idx, dtype=torch.long, device=device)
        resolved = [
            int(item) if isinstance(item, int) else self.instruction_to_id.get(str(item).strip().lower(), 0)
            for item in instruction_id
        ]
        return torch.tensor(resolved, dtype=torch.long, device=device)

    def forward_logits(
        self,
        canvas_video: torch.Tensor,
        instruction_id: Optional[Union[int, str, Sequence[Union[int, str]], torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Compute raw success logits from canvas video `[B, 3, T, H, W]`."""
        if canvas_video.ndim == 4:
            canvas_video = canvas_video.unsqueeze(2).expand(-1, -1, self.tubelet_size[0], -1, -1)

        B, C, T, H, W = canvas_video.shape
        if (H, W) != self.eval_hw:
            flat = canvas_video.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
            resized = F.interpolate(flat, size=self.eval_hw, mode="bilinear", align_corners=False)
            x = resized.view(B, T, C, self.eval_hw[0], self.eval_hw[1]).permute(0, 2, 1, 3, 4).contiguous()
        else:
            x = canvas_video

        if self.hf_backbone is not None:
            # HuggingFace VideoMAE expects pixel_values [B, num_frames, C, H, W]
            target_t = int(getattr(self.hf_backbone.config, "num_frames", 16))
            if T != target_t:
                idx = torch.linspace(0, max(T - 1, 0), target_t, device=x.device).round().long()
                x_sel = x.index_select(dim=2, index=idx)
            else:
                x_sel = x
            pixel_values = x_sel.permute(0, 2, 1, 3, 4).contiguous()
            out = self.hf_backbone(pixel_values=pixel_values)
            pooled = out.last_hidden_state.mean(dim=1)
        else:
            if T < self.tubelet_size[0]:
                x = F.pad(x, (0, 0, 0, 0, 0, self.tubelet_size[0] - T))
            tubelets = self.tubelet_embed(x)  # [B, D, T_g, H_g, W_g]
            _, _, t_g, h_g, w_g = tubelets.shape
            tokens = tubelets.flatten(2).transpose(1, 2)  # [B, T_g*H_g*W_g, D]
            pos_3d = self.get_3d_pos_embed(
                t_grid=t_g, h_grid=h_g, w_grid=w_g, device=tokens.device, dtype=tokens.dtype
            )
            tokens = tokens + pos_3d

            cls = (self.cls_token + self.cls_pos_embed).expand(B, -1, -1).to(dtype=tokens.dtype)
            seq = torch.cat([cls, tokens], dim=1)
            encoded = self.norm(self.transformer(seq))
            pooled = encoded[:, 0, :] + encoded[:, 1:, :].mean(dim=1)

        all_logits = self.head(pooled)  # [B, num_instructions]
        if self.num_instructions == 1:
            return all_logits.squeeze(-1)

        inst_ids = self._resolve_instruction_ids(instruction_id, batch_size=B, device=all_logits.device)
        if inst_ids is None:
            return all_logits
        return all_logits.gather(1, inst_ids.clamp(0, self.num_instructions - 1).unsqueeze(1)).squeeze(1)

    def predict_success(
        self,
        canvas_video: torch.Tensor,
        instruction_id: Optional[Union[int, str, Sequence[Union[int, str]], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict success probability `p_succ in [0, 1]` and binary success mask."""
        logits = self.forward_logits(canvas_video, instruction_id=instruction_id)
        p_succ = torch.sigmoid(logits)
        is_success = p_succ >= self.success_threshold
        return p_succ, is_success


# =============================================================================
# DreamDojo Closed-Loop Neural World Environment (App. F.5, Eqs. 19-20)
# =============================================================================


class DreamDojoEnv:
    """Closed-Loop Action-Conditioned Neural World Environment (App. F.5, Eqs. 19-20).

    Supports both `YAM` (`480 x 640` 2x2 canvas, causal Wan VAE decoder cache) and
    `DROID` (`192 x 960` padded 1x3 canvas, full-window decode):
      - Runs a real `ActionChunkConditionedDiT` Rectified-Flow world model (`world_model`).
      - Carries history purely in latent space (`C_{r+1} = Tail_2([C_r, F_r])`, Eq. 19).
      - Outputs BOTH tiled DreamDojo canvas latents (`z_hist` / `context_latents`) AND
        properly untiled multi-view camera latents (`history_video` / `multiview_latents`)
        aligned with `GR00T2WorldActionModel` & `FrozenVideoVAE`.
      - Approximates proprioception by the **last executed action target** mapped cleanly
        to the embodiment's proprioception schema (App. F.5 p. 93).
      - Evaluates sparse binary success with `VideoMAERewardDetector` (supporting both
        single-task and multi-instruction sorting heads).
    """

    def __init__(
        self,
        mode: str = "YAM",
        action_dim: Optional[int] = None,
        action_horizon: Optional[int] = None,
        state_dim: Optional[int] = None,
        latent_channels: Optional[int] = None,
        latent_hw: Tuple[int, int] = (6, 8),
        n_context: int = 2,
        n_future: Optional[int] = None,
        max_episode_chunks: int = 5,
        decode_canvas: bool = False,
        apply_conditioning_noise: bool = True,
        success_threshold: float = 0.5,
        preset: str = "debug",
        temporal_compression_ratio: int = 4,
        num_denoising_steps: int = 2,
        use_kv_cache: bool = False,
        use_causal_vae_cache: Optional[bool] = None,
        num_instructions: int = 1,
        instruction_names: Optional[Sequence[str]] = None,
        wam_config: Optional[GR00T2Config] = None,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.tiler = MultiViewCanvasTiler(mode=mode)
        self.mode = self.tiler.mode
        self.embodiment_tag = self.tiler.embodiment_tag
        self.embodiment_spec = DEFAULT_EMBODIMENT_SPECS[self.embodiment_tag]
        self.wam_config = wam_config

        # Embodiment-aligned defaults (while honoring explicit caller overrides for compact tests!)
        if self.mode == "YAM":
            default_act_dim = self.embodiment_spec.action_dim  # 32-D YAM
            default_state_dim = self.embodiment_spec.state_dim  # 32-D YAM
            default_horizon = 24  # 24 actions @ 30Hz <-> 12 future frames @ 15Hz (3 latent frames)
            default_n_future = 3
        else:
            default_act_dim = self.embodiment_spec.dreamdojo_action_dim or 8  # 8-D DROID WM
            default_state_dim = self.embodiment_spec.state_dim  # 14-D DROID WAM proprio
            default_horizon = 16  # 16 actions @ 15Hz <-> 16 future frames @ 15Hz (4 latent frames)
            default_n_future = 4

        self.action_dim = int(action_dim) if action_dim is not None else int(default_act_dim)
        self.state_dim = int(state_dim) if state_dim is not None else int(default_state_dim)
        self.action_horizon = int(action_horizon) if action_horizon is not None else int(default_horizon)
        self.n_context = int(n_context)
        self.n_future = int(n_future) if n_future is not None else int(default_n_future)

        if latent_channels is not None:
            self.latent_channels = int(latent_channels)
        elif wam_config is not None:
            self.latent_channels = int(wam_config.vae_latent_channels)
        else:
            self.latent_channels = 16

        self.latent_hw = (int(latent_hw[0]), int(latent_hw[1]))
        self.max_episode_chunks = int(max_episode_chunks)
        self.decode_canvas = bool(decode_canvas)
        self.apply_conditioning_noise = bool(apply_conditioning_noise)
        self.use_causal_vae_cache = (
            (self.mode == "YAM") if use_causal_vae_cache is None else bool(use_causal_vae_cache)
        )

        self.embodiment_adapter = DreamDojoEmbodimentAdapter(
            mode=self.mode,
            wm_action_dim=self.action_dim,
            wm_state_dim=self.state_dim,
        )

        self.world_model = DreamDojoLatentWorldModel(
            latent_channels=self.latent_channels,
            n_context=self.n_context,
            n_future=self.n_future,
            action_dim=self.action_dim,
            preset=preset,
            mode=self.mode,
            temporal_compression_ratio=temporal_compression_ratio,
            num_denoising_steps=num_denoising_steps,
            use_kv_cache=use_kv_cache,
            use_causal_vae_cache=self.use_causal_vae_cache,
        ).to(self.device)
        self.world_model.eval()

        self.reward_detector = VideoMAERewardDetector(
            success_threshold=success_threshold,
            num_instructions=num_instructions,
            instruction_names=instruction_names,
        ).to(self.device)
        self.reward_detector.eval()

        self._context_latents: Optional[torch.Tensor] = None
        self._proprio_state: Optional[torch.Tensor] = None
        self._chunk_idx: int = 0
        self._progress: float = 0.0
        self._task_id: str = "default_task"
        self._scene_id: str = "scene_0"
        self._instruction: str = "Execute default_task in scene_0"
        self._instruction_id: Optional[Union[int, str]] = None
        self._seed: int = 0

    def _build_obs_dict(
        self,
        canvas: Optional[torch.Tensor],
        multiview_frames: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        assert self._context_latents is not None and self._proprio_state is not None
        target_view_hw = (
            (self.wam_config.latent_height, self.wam_config.latent_width)
            if self.wam_config is not None
            else None
        )
        mv_latents = self.tiler.untile_latents(
            self._context_latents,
            target_view_hw=target_view_hw,
            patch_align=2,
        )
        obs: Dict[str, Any] = {
            "context_latents": self._context_latents.detach().clone(),
            "z_hist": self._context_latents.detach().clone(),
            "history_video": mv_latents.detach().clone(),
            "multiview_latents": mv_latents.detach().clone(),
            "proprio_state": self._proprio_state.detach().clone(),
            "canvas": canvas,
            "multiview_frames": multiview_frames,
            "instruction": self._instruction,
            "instruction_id": self._instruction_id,
            "task_id": self._task_id,
            "scene_id": self._scene_id,
            "seed": self._seed,
            "embodiment": self.embodiment_tag.value,
            "embodiment_tag": self.embodiment_tag.value,
            "camera_names": self.tiler.camera_names,
            "canvas_mode": self.mode,
            "dreamdojo_compact_dim": self.state_dim,
        }
        return obs

    def reset(
        self,
        seed: Optional[int] = None,
        task_id: str = "default_task",
        scene_id: str = "scene_0",
        initial_views: Optional[torch.Tensor] = None,
        initial_context_latents: Optional[torch.Tensor] = None,
        initial_proprio: Optional[torch.Tensor] = None,
        instruction: Optional[str] = None,
        instruction_id: Optional[Union[int, str]] = None,
    ) -> Dict[str, Any]:
        """Reset DreamDojo simulator to an initial context `C_0` of `N_c = 2` latent frames."""
        if seed is not None:
            self._seed = int(seed)
            gen = torch.Generator(device=self.device).manual_seed(self._seed)
        else:
            gen = None

        self._task_id = str(task_id)
        self._scene_id = str(scene_id)
        self._instruction = instruction or f"Execute {self._task_id} in {self._scene_id}"
        self._instruction_id = instruction_id
        self._chunk_idx = 0
        self._progress = 0.0
        self.world_model.reset_caches()

        H_lat, W_lat = self.latent_hw
        canvas: Optional[torch.Tensor] = None
        mv_frames: Optional[torch.Tensor] = None

        if initial_context_latents is not None:
            ctx = initial_context_latents.to(device=self.device, dtype=torch.float32)
            if ctx.ndim == 4:
                ctx = ctx.unsqueeze(0)
            self._context_latents = ctx
        elif initial_views is not None:
            # Encode real multi-view conditioning clip through causal Wan VAE -> C_0
            views = initial_views.to(device=self.device, dtype=torch.float32)
            # Support [B, V, C, H, W] (1 frame) or [B, V, T, C, H, W]
            if views.ndim == 5:
                canvas_4d = self.tiler.tile(views)  # [B, 3, H_c, W_c]
                canvas_5d = canvas_4d.unsqueeze(2).expand(-1, -1, 5, -1, -1)
            elif views.ndim == 6:
                # [B, V, T, C, H, W] -> [B, T, V, C, H, W] -> tile -> [B, C, T, H_c, W_c]
                canvas_5d = self.tiler.tile(views.permute(0, 2, 1, 3, 4, 5)).permute(0, 2, 1, 3, 4)
            else:
                raise ValueError(f"Expected 5D or 6D initial_views, got {tuple(views.shape)}")
            with torch.no_grad():
                enc = self.world_model.vae.encode_video(canvas_5d)
                if enc.shape[2] >= self.n_context:
                    enc = enc[:, :, -self.n_context :]
                else:
                    pad_t = self.n_context - enc.shape[2]
                    enc = torch.cat([enc, enc[:, :, -1:].expand(-1, -1, pad_t, -1, -1)], dim=2)
                if (enc.shape[-2], enc.shape[-1]) != self.latent_hw:
                    B_e, C_e, T_e, H_e, W_e = enc.shape
                    flat = enc.permute(0, 2, 1, 3, 4).reshape(B_e * T_e, C_e, H_e, W_e)
                    enc = F.interpolate(flat, size=self.latent_hw, mode="bilinear", align_corners=False)
                    enc = enc.reshape(B_e, T_e, C_e, H_lat, W_lat).permute(0, 2, 1, 3, 4).contiguous()
                self._context_latents = enc
            canvas = canvas_5d
            mv_frames = self.tiler.untile(canvas_5d.permute(0, 2, 1, 3, 4)).permute(0, 2, 1, 3, 4, 5)
        else:
            self._context_latents = (
                torch.randn(
                    (1, self.latent_channels, self.n_context, H_lat, W_lat),
                    dtype=torch.float32,
                    device=self.device,
                    generator=gen,
                )
                * 0.25
            )

        if initial_proprio is not None:
            prop = initial_proprio.to(device=self.device, dtype=torch.float32)
            if prop.ndim == 1:
                prop = prop.unsqueeze(0)
            self._proprio_state = prop
        else:
            self._proprio_state = (
                torch.randn((1, self.state_dim), dtype=torch.float32, device=self.device, generator=gen)
                * 0.05
            )

        # Prime causal VAE decoder cache on round 0 when YAM streaming cache is enabled
        if canvas is None and self.decode_canvas:
            with torch.no_grad():
                canvas = self.world_model.decode_to_canvas(
                    self._context_latents,
                    canvas_hw=self.tiler.canvas_hw,
                    use_cache=self.use_causal_vae_cache,
                )
                mv_frames = self.tiler.untile(canvas.permute(0, 2, 1, 3, 4)).permute(0, 2, 1, 3, 4, 5)

        return self._build_obs_dict(canvas=canvas, multiview_frames=mv_frames)

    def _update_proprio_from_last_executed_action(self, executed_act: torch.Tensor) -> torch.Tensor:
        """App. F.5 p. 93: Approximate proprioception by the last executed action target."""
        last_action = executed_act[:, -1, :]  # [B, D_act]
        if last_action.shape[-1] == self.state_dim:
            return last_action.detach().clone()
        return self.embodiment_adapter.map_state_to_wam(
            last_action,
            target_state_dim=self.state_dim,
            allow_compact_prefix=True,
        ).detach().clone()

    def step(
        self,
        action_chunk: Union[np.ndarray, torch.Tensor],
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """Step the DreamDojo Rectified-Flow DiT world model by one chunk of actions."""
        if self._context_latents is None or self._proprio_state is None:
            self.reset()
        assert self._context_latents is not None and self._proprio_state is not None

        if isinstance(action_chunk, np.ndarray):
            raw_act = torch.from_numpy(action_chunk).to(device=self.device, dtype=torch.float32)
        else:
            raw_act = action_chunk.to(device=self.device, dtype=torch.float32)

        if raw_act.ndim == 1:
            raw_act = raw_act.unsqueeze(0).unsqueeze(0)
        elif raw_act.ndim == 2:
            raw_act = raw_act.unsqueeze(0)

        # Map policy action through canonical g(.) into DreamDojo WM action space
        wm_act = self.embodiment_adapter.map_action_to_wm(raw_act)
        prev_context = self._context_latents
        self._chunk_idx += 1

        with torch.no_grad():
            future_latents, next_context, sampled_sigma = self.world_model.forward_chunk(
                context_latents=prev_context,
                action_chunk=wm_act,
                apply_noise_aug=self.apply_conditioning_noise,
            )
            self._context_latents = next_context

            # App. F.5 p. 93: proprioception approximated by last executed action target
            self._proprio_state = self._update_proprio_from_last_executed_action(raw_act)

            # Decode future latents using real causal Wan VAE (YAM cached vs RoboLab/DROID full window)
            # Both exclude the 5-frame conditioning prefix from newly appended frames!
            eval_hw = self.tiler.canvas_hw if self.decode_canvas else self.reward_detector.eval_hw
            if self.use_causal_vae_cache:
                # If reset() didn't prime the cache (decode_canvas=False), prime on first step
                if self.world_model._vae_cache_batch_size is None:
                    _ = self.world_model.decode_to_canvas(
                        prev_context, canvas_hw=eval_hw, use_cache=True
                    )
                eval_canvas = self.world_model.decode_to_canvas(
                    future_latents,
                    canvas_hw=eval_hw,
                    use_cache=True,
                )
            else:
                # RoboLab / DROID: full-window decode [C_r, F_r], then drop 5-frame cond prefix
                prefix_pix_frames = self.world_model.vae.compute_pixel_frames(self.n_context)
                eval_canvas = self.world_model.decode_to_canvas(
                    future_latents,
                    canvas_hw=eval_hw,
                    use_cache=False,
                    context_prefix_latents=prev_context,
                    drop_conditioning_prefix_frames=prefix_pix_frames,
                )

            p_succ_tensor, is_succ_tensor = self.reward_detector.predict_success(
                eval_canvas, instruction_id=self._instruction_id
            )
            detector_prob = float(p_succ_tensor.mean().item())
            confirmed_success = bool(is_succ_tensor.any().item())

            prev_progress = self._progress
            self._progress = max(self._progress, detector_prob)
            stage_delta = self._progress - prev_progress

            terminated = confirmed_success
            truncated = bool(self._chunk_idx >= self.max_episode_chunks and not terminated)
            reward = 1.0 if terminated else 0.0

            target_view_hw = (
                (self.wam_config.latent_height, self.wam_config.latent_width)
                if self.wam_config is not None
                else None
            )
            mv_future_latents = self.tiler.untile_latents(
                future_latents,
                target_view_hw=target_view_hw,
                patch_align=2,
            )
            mv_frames = (
                self.tiler.untile(eval_canvas.permute(0, 2, 1, 3, 4)).permute(0, 2, 1, 3, 4, 5)
                if self.decode_canvas
                else None
            )

        obs = self._build_obs_dict(
            canvas=eval_canvas if self.decode_canvas else None,
            multiview_frames=mv_frames,
        )
        info = {
            "p_succ": detector_prob,
            "detector_p_succ": detector_prob,
            "confirmed_success": confirmed_success,
            "progress": self._progress,
            "stage_delta": stage_delta,
            "future_latents": future_latents.detach(),
            "multiview_future_latents": mv_future_latents.detach(),
            "context_latents": self._context_latents.detach(),
            "sampled_sigma": float(sampled_sigma.mean().item()),
            "chunk_idx": self._chunk_idx,
            "use_causal_vae_cache": self.use_causal_vae_cache,
        }
        return obs, reward, terminated, truncated, info
