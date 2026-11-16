"""Sec. B.2 & E.3 — Gripper UMI to YAM Bimanual Robot Transfer.

Implements:
1. Fisheye-to-Pinhole Wrist Camera Warping:
   - Warps raw 180 deg equidistant/stereographic fisheye UMI wrist images into a virtual
     pinhole camera with 78 x 63 deg FOV, focal length f = 202.96 px at 320 x 240 resolution
     (and resizes/crops to 224 x 320), pitched 27.1 deg downward so finger pads remain
     identically positioned across UMI handheld grippers and YAM robot wrists.
2. Grasp-Site Action Frame Alignment & Width Normalization:
   - Transforms 6-DoF flange poses to the grasp-site frame at +0.1347 m along local +Z:
       p_grasp = p_flange + R_flange @ [0, 0, 0.1347]^T
   - Normalizes continuous gripper opening width to w_norm in [0, 1] using
     w_max = 0.08555 m (85.55 mm) for UMI and w_max = 0.096 m (96.0 mm) for YAM.
3. 0.6 : 0.4 (UMI : YAM) Co-Training Batch Mixer:
   - Routes both UMI and YAM through the shared 32-D YAM action head, zeroing out the
     12 unobserved arm joint dimensions on UMI samples in the loss mask while supervising
     the 20-D bimanual grasp-site pose + gripper width dimensions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class FisheyeToPinholeConfig:
    """Camera intrinsic & extrinsic configuration for UMI -> YAM wrist camera alignment."""

    fisheye_fov_deg: float = 180.0
    pinhole_fov_h_deg: float = 78.0
    pinhole_fov_v_deg: float = 63.0
    pinhole_focal_px: float = 202.96
    pinhole_width: int = 320
    pinhole_height: int = 240
    output_height: int = 224
    output_width: int = 320
    pitch_down_deg: float = 27.1
    projection_model: Literal["equidistant", "stereographic"] = "equidistant"


class FisheyeToPinholeWarper:
    """Warps 180-deg UMI fisheye wrist camera images into a virtual YAM RealSense pinhole view.

    Mathematical formulation (Sec. B.2):
      1. For each pixel (u, v) in the virtual pinhole image (320 x 240, focal length f = 202.96 px,
         78 x 63 deg FOV), form the normalized pinhole ray in virtual camera coordinates:
             d_pin = normalize([(u - cx) / f, (v - cy) / f, 1.0]^T)
      2. Rotate ray by the virtual camera pitch offset (+27.1 deg downward around camera +X axis)
         into the physical fisheye camera frame:
             d_fish = R_x(pitch_rad) @ d_pin
      3. Project 3D ray d_fish = (X, Y, Z) onto the 180-deg fisheye image plane:
             theta = arccos(Z / ||d_fish||),   phi = atan2(Y, X)
         - Equidistant model:   r_norm = theta / (fov_rad / 2)
         - Stereographic model: r_norm = tan(theta / 2) / tan(fov_rad / 4)
         Normalized grid coordinates in [-1, 1]:
             x_grid = r_norm * cos(phi),   y_grid = r_norm * sin(phi)
      4. Bilinearly sample the fisheye image and crop/resize from 240 x 320 to 224 x 320.
    """

    def __init__(self, config: Optional[FisheyeToPinholeConfig] = None) -> None:
        self.cfg = config or FisheyeToPinholeConfig()
        self.grid_240x320, self.grid_224x320 = self._build_sampling_grids()

    def _build_sampling_grids(self) -> Tuple[torch.Tensor, torch.Tensor]:
        W = self.cfg.pinhole_width
        H = self.cfg.pinhole_height
        f = self.cfg.pinhole_focal_px
        cx = (W - 1) * 0.5
        cy = (H - 1) * 0.5

        u = np.linspace(0.0, W - 1.0, W, dtype=np.float64)
        v = np.linspace(0.0, H - 1.0, H, dtype=np.float64)
        uu, vv = np.meshgrid(u, v)  # (H, W)

        x_pin = (uu - cx) / f
        y_pin = (vv - cy) / f
        z_pin = np.ones_like(x_pin)
        rays_pin = np.stack([x_pin, y_pin, z_pin], axis=-1)  # (H, W, 3)
        rays_pin = rays_pin / np.linalg.norm(rays_pin, axis=-1, keepdims=True)

        # Pitch downward by 27.1 degrees around camera +X axis (right-handed: +X right, +Y down, +Z forward)
        pitch_rad = np.deg2rad(self.cfg.pitch_down_deg)
        cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)
        R_pitch = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, cp, -sp],
                [0.0, sp, cp],
            ],
            dtype=np.float64,
        )
        rays_fish = rays_pin @ R_pitch.T  # (H, W, 3)

        X = rays_fish[..., 0]
        Y = rays_fish[..., 1]
        Z = np.clip(rays_fish[..., 2], -1.0, 1.0)

        theta = np.arccos(Z)
        phi = np.arctan2(Y, X)
        half_fov = np.deg2rad(self.cfg.fisheye_fov_deg) * 0.5

        if self.cfg.projection_model == "stereographic":
            r_norm = np.tan(theta * 0.5) / np.tan(half_fov * 0.5)
        else:
            r_norm = theta / half_fov

        x_grid = r_norm * np.cos(phi)
        y_grid = r_norm * np.sin(phi)
        grid_240 = np.stack([x_grid, y_grid], axis=-1).astype(np.float32)  # (240, 320, 2)

        # Center crop vertically from 240 -> 224 (or resize if dimensions differ) directly in grid space
        out_h, out_w = self.cfg.output_height, self.cfg.output_width
        if out_h == 224 and out_w == 320 and H == 240 and W == 320:
            top = (H - out_h) // 2  # 8 px
            grid_224 = grid_240[top : top + out_h, :, :]
        else:
            t_grid = torch.from_numpy(grid_240).permute(2, 0, 1).unsqueeze(0)
            t_resized = F.interpolate(t_grid, size=(out_h, out_w), mode="bilinear", align_corners=True)
            grid_224 = t_resized.squeeze(0).permute(1, 2, 0).numpy()

        return torch.from_numpy(grid_240), torch.from_numpy(grid_224)

    def warp(
        self,
        fisheye_image: Union[np.ndarray, torch.Tensor],
        return_raw_320x240: bool = False,
    ) -> Union[np.ndarray, torch.Tensor]:
        """Warp raw 180-deg fisheye image(s) to virtual pinhole view (224x320 by default, or 240x320).

        Supports:
          - torch.Tensor of shape [B, C, H, W] or [C, H, W]
          - np.ndarray of shape [H, W, C] or [B, H, W, C]
        """
        is_numpy = isinstance(fisheye_image, np.ndarray)
        grid = self.grid_240x320 if return_raw_320x240 else self.grid_224x320

        if is_numpy:
            arr = np.asarray(fisheye_image)
            orig_dtype = arr.dtype
            single = arr.ndim == 3
            if single:
                arr = arr[None, ...]  # [1, H, W, C]
            tensor = torch.from_numpy(arr.astype(np.float32)).permute(0, 3, 1, 2)
            B = tensor.shape[0]
            warped = F.grid_sample(
                tensor,
                grid.unsqueeze(0).expand(B, -1, -1, -1),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )
            out = warped.permute(0, 2, 3, 1).numpy()
            if np.issubdtype(orig_dtype, np.integer):
                out = np.clip(np.round(out), 0, 255).astype(orig_dtype)
            else:
                out = out.astype(orig_dtype)
            return out[0] if single else out

        # PyTorch tensor path
        tensor = fisheye_image
        orig_dtype = tensor.dtype
        single = tensor.ndim == 3
        if single:
            tensor = tensor.unsqueeze(0)
        tensor_f = tensor.float()
        B = tensor_f.shape[0]
        grid_dev = grid.to(device=tensor_f.device, dtype=tensor_f.dtype).unsqueeze(0).expand(B, -1, -1, -1)
        warped = F.grid_sample(
            tensor_f,
            grid_dev,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        if orig_dtype == torch.uint8:
            warped = warped.round().clamp(0, 255).to(torch.uint8)
        else:
            warped = warped.to(orig_dtype)
        return warped.squeeze(0) if single else warped


class GraspSiteAligner:
    """Grasp-Site Action Frame Alignment & Gripper Width Normalization (Sec. B.2).

    - Grasp-site offset along local approach (+Z) axis:
        offset = [0, 0, 0.1347]^T  (0.1347 m = 134.7 mm)
        p_grasp = p_flange + R_flange @ [0, 0, 0.1347]^T
        R_grasp = R_flange
    - Gripper width normalization:
        w_norm = clip(w_meters / w_max, 0.0, 1.0)
      where w_max = 0.08555 m (85.55 mm) for UMI and w_max = 0.096 m (96.0 mm) for YAM.
    """

    GRASP_SITE_Z_OFFSET: float = 0.1347
    W_MAX_UMI: float = 0.08555
    W_MAX_YAM: float = 0.09600

    def __init__(self, z_offset: float = GRASP_SITE_Z_OFFSET) -> None:
        self.z_offset = float(z_offset)
        self.local_offset = np.array([0.0, 0.0, self.z_offset], dtype=np.float64)

    def flange_to_grasp_site(
        self,
        p_flange: Union[np.ndarray, torch.Tensor],
        R_flange: Union[np.ndarray, torch.Tensor],
    ) -> Union[np.ndarray, torch.Tensor]:
        """Compute p_grasp = p_flange + R_flange @ [0, 0, 0.1347]^T.

        Supports arbitrary batch dimensions: p_flange [..., 3], R_flange [..., 3, 3].
        """
        if isinstance(p_flange, torch.Tensor):
            offset = torch.tensor(
                [0.0, 0.0, self.z_offset], dtype=p_flange.dtype, device=p_flange.device
            )
            return p_flange + torch.matmul(R_flange, offset)

        p = np.asarray(p_flange, dtype=np.float64)
        R = np.asarray(R_flange, dtype=np.float64)
        return p + np.matmul(R, self.local_offset)

    def grasp_site_to_flange(
        self,
        p_grasp: Union[np.ndarray, torch.Tensor],
        R_grasp: Union[np.ndarray, torch.Tensor],
    ) -> Union[np.ndarray, torch.Tensor]:
        """Inverse transform: p_flange = p_grasp - R_grasp @ [0, 0, 0.1347]^T."""
        if isinstance(p_grasp, torch.Tensor):
            offset = torch.tensor(
                [0.0, 0.0, self.z_offset], dtype=p_grasp.dtype, device=p_grasp.device
            )
            return p_grasp - torch.matmul(R_grasp, offset)

        p = np.asarray(p_grasp, dtype=np.float64)
        R = np.asarray(R_grasp, dtype=np.float64)
        return p - np.matmul(R, self.local_offset)

    def transform_se3_flange_to_grasp(self, T_flange: np.ndarray) -> np.ndarray:
        """Transform 4x4 SE(3) flange pose(s) [..., 4, 4] to grasp-site SE(3) pose(s)."""
        T = np.asarray(T_flange, dtype=np.float64).copy()
        T[..., :3, 3] = self.flange_to_grasp_site(T[..., :3, 3], T[..., :3, :3])
        return T

    def transform_se3_grasp_to_flange(self, T_grasp: np.ndarray) -> np.ndarray:
        """Transform 4x4 SE(3) grasp-site pose(s) [..., 4, 4] back to flange SE(3) pose(s)."""
        T = np.asarray(T_grasp, dtype=np.float64).copy()
        T[..., :3, 3] = self.grasp_site_to_flange(T[..., :3, 3], T[..., :3, :3])
        return T

    @classmethod
    def normalize_width(
        cls,
        width_meters: Union[float, np.ndarray, torch.Tensor],
        embodiment: Literal["umi", "yam"] = "umi",
    ) -> Union[float, np.ndarray, torch.Tensor]:
        """Normalize continuous gripper opening width to w_norm in [0, 1]."""
        w_max = cls.W_MAX_UMI if embodiment.lower() == "umi" else cls.W_MAX_YAM
        if isinstance(width_meters, torch.Tensor):
            return torch.clamp(width_meters / w_max, 0.0, 1.0)
        if isinstance(width_meters, np.ndarray):
            return np.clip(width_meters / w_max, 0.0, 1.0)
        return float(np.clip(float(width_meters) / w_max, 0.0, 1.0))

    @classmethod
    def denormalize_width(
        cls,
        w_norm: Union[float, np.ndarray, torch.Tensor],
        embodiment: Literal["umi", "yam"] = "yam",
    ) -> Union[float, np.ndarray, torch.Tensor]:
        """Convert normalized gripper width w_norm in [0, 1] back to physical width in meters."""
        w_max = cls.W_MAX_UMI if embodiment.lower() == "umi" else cls.W_MAX_YAM
        if isinstance(w_norm, torch.Tensor):
            return torch.clamp(w_norm, 0.0, 1.0) * w_max
        if isinstance(w_norm, np.ndarray):
            return np.clip(w_norm, 0.0, 1.0) * w_max
        return float(np.clip(float(w_norm), 0.0, 1.0) * w_max)


def rotation_matrix_to_6d_ortho(R: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    """Extract continuous 6D rotation representation (first two columns of R) from [..., 3, 3]."""
    if isinstance(R, torch.Tensor):
        return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)
    R_arr = np.asarray(R, dtype=np.float64)
    return np.concatenate([R_arr[..., :, 0], R_arr[..., :, 1]], axis=-1)


class UMIToYAMCoTrainingMixer:
    """0.6 : 0.4 (UMI : YAM) Co-Training Batch Mixer with Shared YAM Action Head (Sec. B.2 & E.3).

    YAM 32-D State / Action space layout:
      - Indices 0..9   (10-D): Left arm grasp-site pose (3D pos + 6D rot = 9D) + normalized gripper width (1D)
      - Indices 10..19 (10-D): Right arm grasp-site pose (3D pos + 6D rot = 9D) + normalized gripper width (1D)
      - Indices 20..25  (6-D): Left arm 6 joint positions
      - Indices 26..31  (6-D): Right arm 6 joint positions
      Total = 20-D grasp-site + gripper width + 12-D arm joints = 32-D.

    For UMI samples:
      - The 20-D bimanual grasp-site pose + normalized gripper width are populated and supervised
        (`loss_mask[..., :20] = 1.0`).
      - The 12 unobserved arm joint dimensions (`indices 20..31`) are zeroed out in both state/action
        tensors and masked out in the Flow Matching loss (`loss_mask[..., 20:32] = 0.0`).
    """

    YAM_ACTION_DIM: int = 32
    GRASP_SITE_DIMS: int = 20
    ARM_JOINT_DIMS: int = 12

    def __init__(
        self,
        umi_ratio: float = 0.6,
        yam_ratio: float = 0.4,
        aligner: Optional[GraspSiteAligner] = None,
    ) -> None:
        total = umi_ratio + yam_ratio
        if total <= 0:
            raise ValueError("Sum of umi_ratio and yam_ratio must be positive.")
        self.umi_ratio = float(umi_ratio / total)
        self.yam_ratio = float(yam_ratio / total)
        self.aligner = aligner or GraspSiteAligner()

    def pack_bimanual_yam_vector(
        self,
        left_flange_pos: np.ndarray,
        left_flange_rot: np.ndarray,
        left_width_m: np.ndarray,
        right_flange_pos: np.ndarray,
        right_flange_rot: np.ndarray,
        right_width_m: np.ndarray,
        embodiment: Literal["umi", "yam"] = "umi",
        left_arm_joints: Optional[np.ndarray] = None,
        right_arm_joints: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Pack bimanual flange poses, gripper widths, and optional arm joints into 32-D YAM format.

        Returns:
            yam_32d: [..., 32] array in shared YAM action head coordinates.
            loss_mask: [..., 32] binary supervision mask (1.0 on [0:20], and 0.0 on [20:32] for UMI).
        """
        p_l_grasp = self.aligner.flange_to_grasp_site(left_flange_pos, left_flange_rot)
        p_r_grasp = self.aligner.flange_to_grasp_site(right_flange_pos, right_flange_rot)

        r6_l = rotation_matrix_to_6d_ortho(left_flange_rot)
        r6_r = rotation_matrix_to_6d_ortho(right_flange_rot)

        w_l = np.asarray(self.aligner.normalize_width(left_width_m, embodiment=embodiment), dtype=np.float64)[..., None]
        w_r = np.asarray(self.aligner.normalize_width(right_width_m, embodiment=embodiment), dtype=np.float64)[..., None]

        batch_shape = p_l_grasp.shape[:-1]
        if embodiment.lower() == "umi" or left_arm_joints is None or right_arm_joints is None:
            q_l = np.zeros(batch_shape + (6,), dtype=np.float64)
            q_r = np.zeros(batch_shape + (6,), dtype=np.float64)
            joint_mask_val = 0.0
        else:
            q_l = np.asarray(left_arm_joints, dtype=np.float64)
            q_r = np.asarray(right_arm_joints, dtype=np.float64)
            joint_mask_val = 1.0

        yam_32d = np.concatenate([p_l_grasp, r6_l, w_l, p_r_grasp, r6_r, w_r, q_l, q_r], axis=-1)
        mask = np.ones_like(yam_32d, dtype=np.float64)
        mask[..., 20:32] = joint_mask_val
        return yam_32d, mask

    def mix_batches(
        self,
        umi_batch: Dict[str, torch.Tensor],
        yam_batch: Dict[str, torch.Tensor],
        batch_size: Optional[int] = None,
        deterministic_split: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Combine UMI and YAM batches at the 0.6 : 0.4 co-training ratio for the shared YAM action head.

        Args:
            umi_batch: Dict with at least 'actions' [B_u, H, 20 or 32] and 'states' [B_u, 20 or 32]
                       (plus optional 'videos').
            yam_batch: Dict with at least 'actions' [B_y, H, 32] and 'states' [B_y, 32]
                       (plus optional 'videos').
            batch_size: Total output batch size B. Defaults to B_u + B_y (or round(B * 0.6) + round(B * 0.4)).
            deterministic_split: If True, selects exact 0.6*B UMI and 0.4*B YAM samples; otherwise draws
                                 Bernoulli(0.6) per slot.

        Returns:
            Dict containing:
              - 'states': [B, 32]
              - 'actions': [B, H, 32]
              - 'action_loss_mask': [B, H, 32] (zeros on [:, :, 20:32] for UMI samples, ones for YAM)
              - 'is_umi': [B] boolean tensor
              - 'shared_embodiment_tag': 'YAM'
              - any additional shared tensor keys (e.g. 'videos').
        """
        device = yam_batch["actions"].device
        dtype = yam_batch["actions"].dtype
        H = yam_batch["actions"].shape[1]

        b_avail_u = umi_batch["actions"].shape[0]
        b_avail_y = yam_batch["actions"].shape[0]
        if batch_size is None:
            batch_size = b_avail_u + b_avail_y

        if deterministic_split:
            n_umi = int(round(batch_size * self.umi_ratio))
            n_yam = batch_size - n_umi
        else:
            draws = torch.rand(batch_size, device=device) < self.umi_ratio
            n_umi = int(draws.sum().item())
            n_yam = batch_size - n_umi

        idx_u = torch.arange(n_umi, device=device) % b_avail_u
        idx_y = torch.arange(n_yam, device=device) % b_avail_y

        # Pad UMI states/actions from 20-D to 32-D if needed, and zero out the 12 arm joint dimensions
        umi_actions_raw = umi_batch["actions"][idx_u].to(device=device, dtype=dtype)
        if umi_actions_raw.shape[-1] == 20:
            umi_actions = torch.cat(
                [umi_actions_raw, torch.zeros((n_umi, H, 12), device=device, dtype=dtype)], dim=-1
            )
        elif umi_actions_raw.shape[-1] == 32:
            umi_actions = umi_actions_raw.clone()
            umi_actions[..., 20:32] = 0.0
        else:
            raise ValueError(f"Expected UMI actions last dim 20 or 32, got {umi_actions_raw.shape[-1]}")

        yam_actions = yam_batch["actions"][idx_y].to(device=device, dtype=dtype)
        actions = torch.cat([umi_actions, yam_actions], dim=0)

        if "states" in umi_batch and "states" in yam_batch:
            umi_states_raw = umi_batch["states"][idx_u].to(device=device, dtype=dtype)
            if umi_states_raw.shape[-1] == 20:
                umi_states = torch.cat(
                    [umi_states_raw, torch.zeros((n_umi, 12), device=device, dtype=dtype)], dim=-1
                )
            else:
                umi_states = umi_states_raw.clone()
                umi_states[..., 20:32] = 0.0
            yam_states = yam_batch["states"][idx_y].to(device=device, dtype=dtype)
            states = torch.cat([umi_states, yam_states], dim=0)
        else:
            states = torch.zeros((batch_size, 32), device=device, dtype=dtype)

        # Build loss mask: [B, H, 32]
        mask_umi = torch.ones((n_umi, H, 32), device=device, dtype=dtype)
        mask_umi[:, :, 20:32] = 0.0
        mask_yam = torch.ones((n_yam, H, 32), device=device, dtype=dtype)
        action_loss_mask = torch.cat([mask_umi, mask_yam], dim=0)

        is_umi = torch.cat(
            [
                torch.ones(n_umi, dtype=torch.bool, device=device),
                torch.zeros(n_yam, dtype=torch.bool, device=device),
            ],
            dim=0,
        )

        out: Dict[str, Union[torch.Tensor, str]] = {
            "states": states,
            "actions": actions,
            "action_loss_mask": action_loss_mask,
            "is_umi": is_umi,
            "shared_embodiment_tag": "YAM",
        }

        for k in umi_batch:
            if k in ("states", "actions", "action_loss_mask", "is_umi"):
                continue
            if k in yam_batch and isinstance(umi_batch[k], torch.Tensor) and isinstance(yam_batch[k], torch.Tensor):
                out[k] = torch.cat([umi_batch[k][idx_u].to(device), yam_batch[k][idx_y].to(device)], dim=0)

        return out  # type: ignore[return-value]

    @staticmethod
    def compute_masked_flow_matching_loss(
        v_pred: torch.Tensor,
        v_target: torch.Tensor,
        action_loss_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked MSE Flow Matching loss respecting the 20-D UMI / 32-D YAM supervision mask."""
        sq_err = (v_pred - v_target) ** 2 * action_loss_mask
        denom = action_loss_mask.sum().clamp_min(1.0)
        return sq_err.sum() / denom
