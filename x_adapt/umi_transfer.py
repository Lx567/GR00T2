"""Sec. B.2 & E.3 — Gripper UMI to YAM Bimanual Robot Transfer.

Implements:
1. Fisheye-to-Pinhole Wrist Camera Warping:
   - Warps raw 180 deg UMI fisheye wrist images (supporting Kannala-Brandt, equidistant,
     and stereographic projection models with configurable fisheye & pinhole intrinsics)
     into a virtual pinhole camera with 78 x 63 deg FOV, focal length fx = fy = 202.96 px
     at 320 x 240 resolution (and crops/resizes to 224 x 320), pitched 27.1 deg DOWNWARD
     toward +Y in OpenCV camera coordinates (+X right, +Y down, +Z forward) via R_x(-27.1 deg)
     so the virtual optical axis [0, 0, 1] maps to [0, +sin(27.1 deg), cos(27.1 deg)].
2. Grasp-Site Action Frame Alignment & Width Normalization:
   - Transforms 6-DoF flange poses to the grasp-site frame at +0.1347 m along local +Z:
       p_grasp = p_flange + R_flange @ [0, 0, 0.1347]^T
   - Normalizes continuous gripper opening width to w_norm in [0, 1] using
     w_max = 0.08555 m (85.55 mm) for UMI and w_max = 0.096 m (96.0 mm) for YAM.
   - Maps cleanly onto canonical YAM 32-D schema:
       [L_pos(3), L_rot6d(6), L_grip(1), R_pos(3), R_rot6d(6), R_grip(1), L_joints(6), R_joints(6)]
     with grippers at indices 9 and 19, and UMI 20-D occupying indices 0..19.
3. 0.6 : 0.4 (UMI : YAM) Seeded Random Co-Training Batch Mixer:
   - Uses seeded random sampling (never deterministic modular slicing) achieving true
     0.6 : 0.4 UMI:YAM mixing on the shared 32-D YAM action head with unobserved arm joints
     (indices 20..31) zeroed and masked out on UMI samples.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple, Union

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
    pinhole_fx: Optional[float] = None
    pinhole_fy: Optional[float] = None
    pinhole_cx: Optional[float] = None
    pinhole_cy: Optional[float] = None
    pinhole_width: int = 320
    pinhole_height: int = 240
    output_height: int = 224
    output_width: int = 320
    pitch_down_deg: float = 27.1
    projection_model: Literal["equidistant", "kannala_brandt", "stereographic"] = "kannala_brandt"
    # Optional Kannala-Brandt radial distortion coefficients (k1, k2, k3, k4):
    # theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
    # Defaults to (0, 0, 0, 0), reducing cleanly to ideal equidistant projection theta_d = theta.
    kb_coeffs: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    # Optional calibrated physical fisheye sensor intrinsics (e.g., OAK 640x400 or GoPro).
    # When None, uses normalized full-FOV fisheye projection covering [-1, 1]^2.
    fisheye_width: Optional[int] = None
    fisheye_height: Optional[int] = None
    fisheye_fx: Optional[float] = None
    fisheye_fy: Optional[float] = None
    fisheye_cx: Optional[float] = None
    fisheye_cy: Optional[float] = None

    @classmethod
    def from_opencv_fisheye_dict(
        cls,
        intr_dict: Dict[str, np.ndarray],
        target_fisheye_resolution: Optional[Tuple[int, int]] = None,
        **kwargs,
    ) -> "FisheyeToPinholeConfig":
        """Build config from an OpenCV / UMI fisheye calibration dict {'DIM': [w,h], 'K': (3,3), 'D': (4,1)}."""
        iw, ih = int(intr_dict["DIM"][0]), int(intr_dict["DIM"][1])
        K = np.asarray(intr_dict["K"], dtype=np.float64)
        D = np.asarray(intr_dict["D"], dtype=np.float64).reshape(-1)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        if target_fisheye_resolution is not None:
            ow, oh = int(target_fisheye_resolution[0]), int(target_fisheye_resolution[1])
            scale = float(oh) / max(float(ih), 1.0)
            fx *= scale
            fy *= scale
            cx = (cx - 0.5 * iw) * scale + 0.5 * ow
            cy *= scale
            iw, ih = ow, oh
        kb = tuple(float(D[i]) if i < D.size else 0.0 for i in range(4))
        return cls(
            projection_model="kannala_brandt",
            kb_coeffs=kb,  # type: ignore[arg-type]
            fisheye_width=iw,
            fisheye_height=ih,
            fisheye_fx=fx,
            fisheye_fy=fy,
            fisheye_cx=cx,
            fisheye_cy=cy,
            **kwargs,
        )


class FisheyeToPinholeWarper:
    """Warps 180-deg UMI fisheye wrist camera images into a virtual YAM RealSense pinhole view.

    Mathematical formulation (Sec. B.2 & App. E.3):
      OpenCV right-handed camera frame: +X right, +Y down, +Z forward.
      1. For each pixel (u, v) in the virtual pinhole image (320 x 240, fx = fy = 202.96 px,
         78 x 63 deg FOV), form the normalized pinhole ray in virtual camera coordinates:
             d_pin = normalize([(u - cx) / fx, (v - cy) / fy, 1.0]^T)
      2. Pitch virtual camera DOWNWARD by +pitch_down_deg (+27.1 deg toward +Y) relative to
         the physical fisheye camera via R_x(-pitch_rad):
             R_x(-pitch) = [[1, 0, 0], [0, cos(p), +sin(p)], [0, -sin(p), cos(p)]]
             d_fish = R_x(-pitch_rad) @ d_pin
         so virtual optical axis [0, 0, 1] maps to [0, +sin(27.1 deg), cos(27.1 deg)] (downward!).
      3. Project 3D ray d_fish = (X, Y, Z) onto the fisheye image plane:
             theta = arccos(Z / ||d_fish||),   phi = atan2(Y, X)
         - Kannala-Brandt: theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
         - Equidistant:    theta_d = theta
         - Stereographic:  r_norm = tan(theta / 2) / tan(fov_rad / 4)
         When explicit fisheye intrinsics (fisheye_fx, fisheye_fy, fisheye_cx, fisheye_cy,
         fisheye_width, fisheye_height) are configured, projects directly to sensor pixels:
             u_f = fx_f * theta_d * cos(phi) + cx_f,  v_f = fy_f * theta_d * sin(phi) + cy_f
         and normalizes to [-1, 1] for F.grid_sample.
      4. Bilinearly sample the fisheye image and crop/resize from 240 x 320 to 224 x 320.
    """

    def __init__(self, config: Optional[FisheyeToPinholeConfig] = None) -> None:
        self.cfg = config or FisheyeToPinholeConfig()
        self.R_pinhole_to_fisheye = self._build_pitch_matrix(self.cfg.pitch_down_deg)
        self.grid_240x320, self.grid_224x320 = self._build_sampling_grids()

    @staticmethod
    def _build_pitch_matrix(pitch_down_deg: float) -> np.ndarray:
        """Build R_x(-pitch_rad) mapping virtual downward-pitched pinhole rays to physical fisheye frame.

        In OpenCV camera coords (+X right, +Y down, +Z forward):
          R_x(-pitch) @ [0, 0, 1]^T = [0, +sin(pitch), cos(pitch)]^T  (pointing downward toward +Y).
        """
        pitch_rad = float(np.deg2rad(pitch_down_deg))
        cp, sp = float(np.cos(pitch_rad)), float(np.sin(pitch_rad))
        return np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, cp, sp],
                [0.0, -sp, cp],
            ],
            dtype=np.float64,
        )

    def _distort_theta_kb(self, theta: np.ndarray) -> np.ndarray:
        """Apply Kannala-Brandt odd-order polynomial distortion theta_d(theta)."""
        k1, k2, k3, k4 = self.cfg.kb_coeffs
        t2 = theta * theta
        return theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def project_pinhole_ray_to_fisheye(self, ray_pinhole: np.ndarray) -> np.ndarray:
        """Rotate ray(s) [..., 3] from downward-pitched virtual pinhole frame to physical fisheye frame."""
        rays = np.asarray(ray_pinhole, dtype=np.float64)
        norms = np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-12)
        rays_u = rays / norms
        return rays_u @ self.R_pinhole_to_fisheye.T

    def _build_sampling_grids(self) -> Tuple[torch.Tensor, torch.Tensor]:
        W = self.cfg.pinhole_width
        H = self.cfg.pinhole_height
        fx = float(self.cfg.pinhole_fx if self.cfg.pinhole_fx is not None else self.cfg.pinhole_focal_px)
        fy = float(self.cfg.pinhole_fy if self.cfg.pinhole_fy is not None else self.cfg.pinhole_focal_px)
        cx = float(self.cfg.pinhole_cx if self.cfg.pinhole_cx is not None else (W - 1) * 0.5)
        cy = float(self.cfg.pinhole_cy if self.cfg.pinhole_cy is not None else (H - 1) * 0.5)

        u = np.linspace(0.0, W - 1.0, W, dtype=np.float64)
        v = np.linspace(0.0, H - 1.0, H, dtype=np.float64)
        uu, vv = np.meshgrid(u, v)  # (H, W)

        x_pin = (uu - cx) / fx
        y_pin = (vv - cy) / fy
        z_pin = np.ones_like(x_pin)
        rays_pin = np.stack([x_pin, y_pin, z_pin], axis=-1)  # (H, W, 3)
        rays_fish = self.project_pinhole_ray_to_fisheye(rays_pin)

        X = rays_fish[..., 0]
        Y = rays_fish[..., 1]
        Z = np.clip(rays_fish[..., 2], -1.0, 1.0)

        theta = np.arccos(Z)
        phi = np.arctan2(Y, X)
        half_fov = np.deg2rad(self.cfg.fisheye_fov_deg) * 0.5

        use_calibrated_fisheye = (
            self.cfg.fisheye_fx is not None
            and self.cfg.fisheye_width is not None
            and self.cfg.fisheye_height is not None
        )

        if use_calibrated_fisheye:
            f_fx = float(self.cfg.fisheye_fx)  # type: ignore[arg-type]
            f_fy = float(self.cfg.fisheye_fy if self.cfg.fisheye_fy is not None else f_fx)
            f_w = int(self.cfg.fisheye_width)  # type: ignore[arg-type]
            f_h = int(self.cfg.fisheye_height)  # type: ignore[arg-type]
            f_cx = float(self.cfg.fisheye_cx if self.cfg.fisheye_cx is not None else (f_w - 1) * 0.5)
            f_cy = float(self.cfg.fisheye_cy if self.cfg.fisheye_cy is not None else (f_h - 1) * 0.5)

            if self.cfg.projection_model == "stereographic":
                r_proj = 2.0 * np.tan(theta * 0.5)
            elif self.cfg.projection_model == "kannala_brandt":
                r_proj = self._distort_theta_kb(theta)
            else:
                r_proj = theta

            u_fish = f_fx * r_proj * np.cos(phi) + f_cx
            v_fish = f_fy * r_proj * np.sin(phi) + f_cy
            x_grid = (2.0 * u_fish / max(f_w - 1, 1)) - 1.0
            y_grid = (2.0 * v_fish / max(f_h - 1, 1)) - 1.0
        else:
            if self.cfg.projection_model == "stereographic":
                r_norm = np.tan(theta * 0.5) / max(float(np.tan(half_fov * 0.5)), 1e-12)
            elif self.cfg.projection_model == "kannala_brandt":
                theta_d = self._distort_theta_kb(theta)
                half_fov_d = float(self._distort_theta_kb(np.array([half_fov], dtype=np.float64))[0])
                r_norm = theta_d / max(half_fov_d, 1e-12)
            else:
                r_norm = theta / max(half_fov, 1e-12)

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
                arr = arr[None, ...]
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
        """Compute p_grasp = p_flange + R_flange @ [0, 0, 0.1347]^T."""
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
    """0.6 : 0.4 (UMI : YAM) Seeded Random Co-Training Batch Mixer on Shared YAM 32-D Head (Sec. B.2 & E.3).

    Canonical YAM 32-D State / Action space layout:
      - Indices  0..2  (3-D): Left grasp-site position [x, y, z]
      - Indices  3..8  (6-D): Left grasp-site 6D ortho rotation
      - Index    9     (1-D): Left normalized gripper width in [0, 1]
      - Indices 10..12 (3-D): Right grasp-site position [x, y, z]
      - Indices 13..18 (6-D): Right grasp-site 6D ortho rotation
      - Index   19     (1-D): Right normalized gripper width in [0, 1]
      - Indices 20..25 (6-D): Left arm 6 joint positions
      - Indices 26..31 (6-D): Right arm 6 joint positions
      Total = 20-D bimanual EE + gripper (indices 0..19) + 12-D arm joints (indices 20..31) = 32-D.
    """

    YAM_ACTION_DIM: int = 32
    GRASP_SITE_DIMS: int = 20
    ARM_JOINT_DIMS: int = 12
    LEFT_GRIPPER_IDX: int = 9
    RIGHT_GRIPPER_IDX: int = 19

    def __init__(
        self,
        umi_ratio: float = 0.6,
        yam_ratio: float = 0.4,
        aligner: Optional[GraspSiteAligner] = None,
        seed: Optional[int] = 42,
    ) -> None:
        total = umi_ratio + yam_ratio
        if total <= 0:
            raise ValueError("Sum of umi_ratio and yam_ratio must be positive.")
        self.umi_ratio = float(umi_ratio / total)
        self.yam_ratio = float(yam_ratio / total)
        self.aligner = aligner or GraspSiteAligner()
        self._generator = torch.Generator()
        if seed is not None:
            self._generator.manual_seed(int(seed))
        else:
            self._generator.seed()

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
        """Pack bimanual flange poses, gripper widths, and optional arm joints into canonical 32-D YAM format.

        Returns:
            yam_32d: [..., 32] array with grippers at indices 9 & 19.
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

    @staticmethod
    def unpack_bimanual_yam_vector(yam_32d: np.ndarray) -> Dict[str, np.ndarray]:
        """Unpack canonical 32-D YAM vector into named semantic slices (grippers at indices 9 and 19)."""
        arr = np.asarray(yam_32d, dtype=np.float64)
        if arr.shape[-1] != 32:
            raise ValueError(f"Expected last dimension 32 for YAM vector, got {arr.shape[-1]}")
        return {
            "left_pos": arr[..., 0:3],
            "left_rot6d": arr[..., 3:9],
            "left_gripper": arr[..., 9],
            "right_pos": arr[..., 10:13],
            "right_rot6d": arr[..., 13:19],
            "right_gripper": arr[..., 19],
            "left_joints": arr[..., 20:26],
            "right_joints": arr[..., 26:32],
        }

    @staticmethod
    def _sample_random_indices(
        n_needed: int,
        n_avail: int,
        generator: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        """Draw n_needed random indices from [0, n_avail) via seeded random permutation(s)
        (no deterministic modular slicing)."""
        if n_needed <= 0:
            return torch.empty(0, dtype=torch.long, device=device)
        chunks: List[torch.Tensor] = []
        remaining = n_needed
        while remaining > 0:
            perm = torch.randperm(n_avail, generator=generator)
            take = min(remaining, n_avail)
            chunks.append(perm[:take])
            remaining -= take
        return torch.cat(chunks, dim=0).to(device)

    def mix_batches(
        self,
        umi_batch: Dict[str, torch.Tensor],
        yam_batch: Dict[str, torch.Tensor],
        batch_size: Optional[int] = None,
        deterministic_split: bool = True,
        generator: Optional[torch.Generator] = None,
        shuffle_output: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Combine UMI and YAM batches at the 0.6 : 0.4 co-training ratio using seeded random sampling.

        Args:
            umi_batch: Dict with at least 'actions' [B_u, H, 20 or 32] and optional 'states' / 'videos'.
            yam_batch: Dict with at least 'actions' [B_y, H, 32] and optional 'states' / 'videos'.
            batch_size: Total output batch size B. Defaults to B_u + B_y.
            deterministic_split: If True, uses exact count round(0.6 * B) UMI and B - n_umi YAM;
                otherwise draws Bernoulli(0.6) per slot using the seeded generator.
            generator: Optional CPU torch.Generator overriding the mixer's internal RNG.
            shuffle_output: If True, randomly shuffles output batch ordering across UMI and YAM slots;
                if False (default), keeps UMI rows in [:n_umi] and YAM rows in [n_umi:] while still
                randomly sampling rows from both pools.
        """
        device = yam_batch["actions"].device
        dtype = yam_batch["actions"].dtype
        H = yam_batch["actions"].shape[1]
        gen = generator if generator is not None else self._generator

        b_avail_u = int(umi_batch["actions"].shape[0])
        b_avail_y = int(yam_batch["actions"].shape[0])
        if b_avail_u <= 0 or b_avail_y <= 0:
            raise ValueError("Both umi_batch and yam_batch must be non-empty.")

        if batch_size is None:
            batch_size = b_avail_u + b_avail_y

        if deterministic_split:
            n_umi = int(round(batch_size * self.umi_ratio))
            n_yam = batch_size - n_umi
        else:
            draws = torch.rand(batch_size, generator=gen) < self.umi_ratio
            n_umi = int(draws.sum().item())
            n_yam = batch_size - n_umi

        idx_u = self._sample_random_indices(n_umi, b_avail_u, gen, umi_batch["actions"].device)
        idx_y = self._sample_random_indices(n_yam, b_avail_y, gen, yam_batch["actions"].device)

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

        perm = torch.randperm(batch_size, generator=gen).to(device) if shuffle_output else None

        def _maybe_perm(t: torch.Tensor) -> torch.Tensor:
            return t[perm] if perm is not None else t

        out: Dict[str, Union[torch.Tensor, str]] = {
            "states": _maybe_perm(states),
            "actions": _maybe_perm(actions),
            "action_loss_mask": _maybe_perm(action_loss_mask),
            "is_umi": _maybe_perm(is_umi),
            "shared_embodiment_tag": "YAM",
        }

        for k in umi_batch:
            if k in ("states", "actions", "action_loss_mask", "is_umi"):
                continue
            if k in yam_batch and isinstance(umi_batch[k], torch.Tensor) and isinstance(yam_batch[k], torch.Tensor):
                u_v = umi_batch[k][idx_u.to(umi_batch[k].device)].to(device)
                y_v = yam_batch[k][idx_y.to(yam_batch[k].device)].to(device)
                out[k] = _maybe_perm(torch.cat([u_v, y_v], dim=0))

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
