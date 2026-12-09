"""
Human-1M Quantitative Filtering Pipeline (Sec. C.1, Table 8 & Table 9).

Implements:
1. Human1MQuantitativeFilter (Table 8, 24 past + 48 future = 72 frames @ 30 Hz):
   Evaluates candidate windows against all 5 quantitative criteria:
     1) Head angular speed: Mean <= 20.0 deg/s (via SO(3) relative rotation angle * fps)
     2) Head translational speed: Mean <= 0.2 m/s
     3) Hand bone-length error: Maximum <= 0.05 relative — MAD of the 20 finger-bone lengths
        from their per-episode medians divided by the mean of those medians (5% threshold)
     4) Hand visibility: Both hands in frame — checks ALL 21 keypoints per hand (configurable
        `min_visible_keypoint_ratio`, default 1.0), supports wide-angle ego pinhole / fisheye
        camera intrinsics, and transforms world-frame keypoints via inv(head_poses_se3) when
        `keypoints_frame="world"` (preserving `"camera"` default per App. C.1.1)
     5) Wrist translational speed: Maximum <= 1.0 m/s

2. HumanDataStudioV132Validator (Table 9, In-Lab Human Data Studio Guidelines v1.3.2):
   Validates in-lab human recordings against studio quality criteria:
     - Stable head pose (no rotation), both hands visible in 100% of frames
     - Wrist speed distribution: <5% samples >= 0.40 m/s AND <=60% samples < 0.03 m/s
     - Wrist camera alignment: 4.4 cm calibration block scale in [0.8, 1.2]x robot view,
       human-robot hand IoU > 0.5 with arms extended
     - Speed-conditioned hand-pose jitter <= 4x robot reference per speed band + confidence
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn


# Standard 21-keypoint hand skeleton bone parent->child pairs (20 bone segments)
HAND_21_BONE_PAIRS: Tuple[Tuple[int, int], ...] = (
    # Thumb
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    # Index
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    # Middle
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    # Ring
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    # Pinky
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)


@dataclass
class Human1MFilterConfig:
    """Thresholds and window parameters for Human-1M Table 8 quality control."""

    past_frames: int = 24
    future_frames: int = 48
    fps: float = 30.0
    stride: int = 1

    max_head_rot_speed_deg_s: float = 20.0
    max_head_trans_speed_m_s: float = 0.2
    head_speed_aggregation: Literal["mean", "max"] = "mean"

    max_hand_bone_rel_mad: float = 0.05
    require_both_hands_in_fov: bool = True
    min_visible_keypoint_ratio: float = 1.0  # All 21 keypoints per hand (configurable e.g. 0.85..1.0)
    max_wrist_trans_speed_m_s: float = 1.0

    # Camera geometry for ego FOV projection (default wide-angle ego FOV: fx=fy=0.5*w_px)
    fov_width_px: int = 320
    fov_height_px: int = 224
    default_focal_scale: float = 0.5
    camera_model: Literal["pinhole", "fisheye"] = "pinhole"
    fisheye_dist_coeffs: Optional[Tuple[float, float, float, float]] = None
    max_fisheye_fov_deg: float = 170.0
    min_depth_m: float = 0.05
    keypoints_frame: Literal["camera", "world"] = "camera"

    @property
    def window_size(self) -> int:
        return self.past_frames + self.future_frames


@dataclass
class Human1MQCResult:
    """
    Per-window pass/fail masks and summary statistics for the Human-1M QC pipeline.
    Supports both attribute access (`result.pass_mask`) and dict-style indexing (`result["pass_mask"]`).
    """

    pass_mask: torch.Tensor  # [N_win] bool
    head_rot_pass: torch.Tensor  # [N_win] bool
    head_trans_pass: torch.Tensor  # [N_win] bool
    bone_mad_pass: torch.Tensor  # [N_win] bool
    hands_fov_pass: torch.Tensor  # [N_win] bool
    wrist_speed_pass: torch.Tensor  # [N_win] bool

    window_max_head_rot_deg_s: torch.Tensor  # [N_win] float
    window_max_head_trans_m_s: torch.Tensor  # [N_win] float
    window_max_bone_rel_mad: torch.Tensor  # [N_win] float
    window_hands_fov_ratio: torch.Tensor  # [N_win] float
    window_max_wrist_speed_m_s: torch.Tensor  # [N_win] float

    window_mean_head_rot_deg_s: Optional[torch.Tensor] = None  # [N_win] float
    window_mean_head_trans_m_s: Optional[torch.Tensor] = None  # [N_win] float
    frame_quality_mask: Optional[torch.Tensor] = None  # [T] bool (frames covered by >=1 passing window)
    window_ranges: List[Tuple[int, int, int]] = field(default_factory=list)  # (start_idx, t0_idx, end_idx)
    summary: Dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        if key in self.summary:
            return self.summary[key]
        raise KeyError(key)

    def keys(self) -> List[str]:
        return [
            "pass_mask",
            "head_rot_pass",
            "head_trans_pass",
            "bone_mad_pass",
            "hands_fov_pass",
            "wrist_speed_pass",
            "window_max_head_rot_deg_s",
            "window_max_head_trans_m_s",
            "window_mean_head_rot_deg_s",
            "window_mean_head_trans_m_s",
            "window_max_bone_rel_mad",
            "window_hands_fov_ratio",
            "window_max_wrist_speed_m_s",
            "frame_quality_mask",
            "window_ranges",
            "summary",
        ]


class Human1MQuantitativeFilter(nn.Module):
    """
    Implements the Human-1M Quantitative Filtering Pipeline (Sec. C.1, Table 8)
    over sliding windows of 24 past frames + 48 future frames (72 frames total).
    """

    def __init__(self, config: Optional[Human1MFilterConfig] = None, **kwargs: Any) -> None:
        super().__init__()
        if config is None:
            config = Human1MFilterConfig(**kwargs)
        self.config = config
        parent_idx = [p for p, _ in HAND_21_BONE_PAIRS]
        child_idx = [c for _, c in HAND_21_BONE_PAIRS]
        self.register_buffer(
            "bone_parent_idx", torch.tensor(parent_idx, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "bone_child_idx", torch.tensor(child_idx, dtype=torch.long), persistent=False
        )

    @staticmethod
    def compute_so3_rotational_speed_deg_s(
        head_rotations: torch.Tensor,
        fps: float = 30.0,
    ) -> torch.Tensor:
        """
        Computes per-step SO(3) rotational speed in deg/s from a sequence of rotation matrices
        `head_rotations` of shape [T, 3, 3].
        Returns tensor of shape [T - 1].
        """
        if head_rotations.dim() != 3 or head_rotations.shape[-2:] != (3, 3):
            raise ValueError(
                f"Expected head_rotations of shape [T, 3, 3], got {head_rotations.shape}"
            )
        r_t = head_rotations[:-1].float()
        r_next = head_rotations[1:].float()
        r_rel = torch.matmul(r_t.transpose(-1, -2), r_next)
        trace = r_rel[:, 0, 0] + r_rel[:, 1, 1] + r_rel[:, 2, 2]
        raw_cos = (trace - 1.0) * 0.5
        cos_theta = torch.clamp(raw_cos, -1.0 + 1e-7, 1.0 - 1e-7)
        angle_rad = torch.where(
            raw_cos >= 1.0 - 1e-7,
            torch.zeros_like(raw_cos),
            torch.acos(cos_theta),
        )
        angle_deg = angle_rad * (180.0 / math.pi)
        return angle_deg * float(fps)

    @staticmethod
    def compute_translational_speed_m_s(
        positions: torch.Tensor,
        fps: float = 30.0,
    ) -> torch.Tensor:
        """
        Computes per-step Euclidean translational speed in m/s from `positions` [T, ..., 3].
        Returns tensor of shape [T - 1, ...].
        """
        pos_f = positions.float()
        diffs = pos_f[1:] - pos_f[:-1]
        dist = torch.linalg.norm(diffs, dim=-1)
        return dist * float(fps)

    @staticmethod
    def transform_world_keypoints_to_camera(
        keypoints_world: torch.Tensor,
        head_rotations: torch.Tensor,
        head_positions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Transforms 3D keypoints `[T, K, 3]` from world frame into head-camera frame using
        `inv(T_world_head)`: `p_cam = R_world_head^T @ (p_world - t_world_head)`.
        """
        p = keypoints_world.float()
        r_t = head_rotations.float().transpose(-1, -2)  # [T, 3, 3]
        t = head_positions.float().unsqueeze(-2)  # [T, 1, 3]
        centered = p - t  # [T, K, 3]
        return torch.einsum("tij,tkj->tki", r_t, centered)

    def compute_hand_bone_lengths(self, hand_keypoints_3d: torch.Tensor) -> torch.Tensor:
        """
        Computes 20 bone segment lengths from 21 3D hand keypoints `[..., 21, 3] -> [..., 20]`.
        """
        if hand_keypoints_3d.shape[-2] != 21 or hand_keypoints_3d.shape[-1] != 3:
            raise ValueError(
                f"Expected hand keypoints of shape [..., 21, 3], got {hand_keypoints_3d.shape}"
            )
        p_idx = self.bone_parent_idx.to(hand_keypoints_3d.device)
        c_idx = self.bone_child_idx.to(hand_keypoints_3d.device)
        parents = hand_keypoints_3d.index_select(dim=-2, index=p_idx)
        children = hand_keypoints_3d.index_select(dim=-2, index=c_idx)
        return torch.linalg.norm((children - parents).float(), dim=-1)

    def compute_window_bone_relative_mad(
        self,
        window_bone_lengths: torch.Tensor,
        episode_medians: Optional[torch.Tensor] = None,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """
        Computes Table 8 Hand Bone-Length Error across a temporal window `[W, ..., 20]`:
          - Per-frame MAD of the 20 finger-bone lengths from their per-episode medians
            (or window medians if `episode_medians` is None), divided by the mean of those medians:
                err_t = mean_b(|L_{t,b} - med_b|) / mean_b(med_b)
          - Returns the MAXIMUM per-frame relative MAD over the window (`max_t err_t`).
        """
        med_L = (
            episode_medians.to(device=window_bone_lengths.device, dtype=torch.float32)
            if episode_medians is not None
            else torch.median(window_bone_lengths.float(), dim=0).values
        )  # [..., 20]
        abs_dev = torch.abs(window_bone_lengths.float() - med_L.unsqueeze(0))  # [W, ..., 20]
        frame_mad = abs_dev.mean(dim=-1)  # [W, ...]
        mean_med = torch.clamp(med_L.mean(dim=-1), min=eps)  # [...]
        rel_err_t = frame_mad / mean_med.unsqueeze(0)  # [W, ...]
        return rel_err_t.amax(dim=0)

    def check_hands_in_fov(
        self,
        left_hand_kp_cam: torch.Tensor,
        right_hand_kp_cam: torch.Tensor,
        K: Optional[torch.Tensor] = None,
        hand_visibility_mask: Optional[torch.Tensor] = None,
        min_visible_ratio: Optional[float] = None,
        camera_model: Optional[Literal["pinhole", "fisheye"]] = None,
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> torch.Tensor:
        """
        Checks per-frame whether BOTH left and right hands are visible within the camera FOV
        by projecting ALL 21 keypoints of each hand (not merely the centroid).

        Supports pinhole and equidistant/Kannala-Brandt fisheye ego cameras. When `K is None`,
        uses a wide-angle ego focal length `fx = fy = default_focal_scale * w_px` (0.5 * w_px).

        Args:
            left_hand_kp_cam: `[T, 21, 3]` in camera frame.
            right_hand_kp_cam: `[T, 21, 3]` in camera frame.
            K: Optional `[3, 3]` camera intrinsics.
            hand_visibility_mask: Optional `[T, 2]` or `[T, 2, 21]` explicit visibility mask.
            min_visible_ratio: Minimum fraction of the 21 keypoints per hand required in FOV
                (defaults to `config.min_visible_keypoint_ratio`, 1.0 = all 21 keypoints).
            camera_model: `"pinhole"` or `"fisheye"` (defaults to `config.camera_model`).
            dist_coeffs: Optional 4-element Kannala-Brandt distortion `(k1, k2, k3, k4)`.

        Returns:
            both_visible: `[T]` boolean tensor.
        """
        req_ratio = (
            float(self.config.min_visible_keypoint_ratio)
            if min_visible_ratio is None
            else float(min_visible_ratio)
        )
        if hand_visibility_mask is not None:
            vis = (
                hand_visibility_mask > 0.5
                if hand_visibility_mask.is_floating_point()
                else hand_visibility_mask.bool()
            )
            if vis.dim() == 3 and vis.shape[1] >= 2:
                left_ok = vis[:, 0].float().mean(dim=-1) >= (req_ratio - 1e-6)
                right_ok = vis[:, 1].float().mean(dim=-1) >= (req_ratio - 1e-6)
                return left_ok & right_ok
            if vis.dim() == 2 and vis.shape[1] >= 2:
                return vis[:, 0] & vis[:, 1]
            return vis.flatten().bool()

        w_px = float(self.config.fov_width_px)
        h_px = float(self.config.fov_height_px)
        device = left_hand_kp_cam.device
        cam_mode = camera_model or self.config.camera_model
        coeffs = dist_coeffs if dist_coeffs is not None else self.config.fisheye_dist_coeffs

        if K is None:
            fx = fy = float(self.config.default_focal_scale) * w_px
            cx = 0.5 * w_px
            cy = 0.5 * h_px
        else:
            K_f = K.float()
            fx = float(K_f[0, 0].item())
            fy = float(K_f[1, 1].item())
            cx = float(K_f[0, 2].item())
            cy = float(K_f[1, 2].item())

        max_half_fov_rad = 0.5 * math.radians(float(self.config.max_fisheye_fov_deg))

        def _hand_in_fov(kp: torch.Tensor) -> torch.Tensor:
            kp_f = kp.float()  # [T, 21, 3]
            if kp_f.dim() == 2:
                kp_f = kp_f.unsqueeze(-2)
            x, y, z = kp_f[..., 0], kp_f[..., 1], kp_f[..., 2]
            finite = torch.isfinite(x) & torch.isfinite(y) & torch.isfinite(z)

            if cam_mode == "fisheye":
                r_xy = torch.hypot(x, y)
                norm_3d = torch.sqrt(r_xy * r_xy + z * z + 1e-12)
                theta = torch.atan2(r_xy, z)
                depth_valid = (norm_3d > self.config.min_depth_m) & (theta <= max_half_fov_rad)
                if coeffs is not None and len(coeffs) >= 4:
                    k1, k2, k3, k4 = (float(coeffs[0]), float(coeffs[1]), float(coeffs[2]), float(coeffs[3]))
                    t2 = theta * theta
                    theta_d = theta * (1.0 + k1 * t2 + k2 * t2 * t2 + k3 * t2 * t2 * t2 + k4 * t2 * t2 * t2 * t2)
                else:
                    theta_d = theta
                scale = torch.where(r_xy > 1e-6, theta_d / torch.clamp(r_xy, min=1e-6), torch.ones_like(r_xy))
                u = fx * (scale * x) + cx
                v = fy * (scale * y) + cy
            else:
                depth_valid = z > self.config.min_depth_m
                z_safe = torch.clamp(z, min=1e-4)
                u = fx * (x / z_safe) + cx
                v = fy * (y / z_safe) + cy

            kp_in_bounds = finite & depth_valid & (u >= 0.0) & (u < w_px) & (v >= 0.0) & (v < h_px)
            vis_ratio = kp_in_bounds.float().mean(dim=-1)  # [T]
            return vis_ratio >= (req_ratio - 1e-6)

        left_ok = _hand_in_fov(left_hand_kp_cam)
        right_ok = _hand_in_fov(right_hand_kp_cam)
        return (left_ok & right_ok).to(device=device)

    def evaluate_trajectory(
        self,
        head_rotations: Optional[torch.Tensor] = None,
        head_positions: Optional[torch.Tensor] = None,
        head_poses_se3: Optional[torch.Tensor] = None,
        left_hand_keypoints_3d: Optional[torch.Tensor] = None,
        right_hand_keypoints_3d: Optional[torch.Tensor] = None,
        wrist_positions: Optional[torch.Tensor] = None,
        hand_visibility_mask: Optional[torch.Tensor] = None,
        camera_K: Optional[torch.Tensor] = None,
        fps: Optional[float] = None,
        keypoints_frame: Optional[Literal["camera", "world"]] = None,
        camera_model: Optional[Literal["pinhole", "fisheye"]] = None,
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> Human1MQCResult:
        """
        Runs the 5-criterion Human-1M Table 8 quantitative filtering pipeline across all sliding
        windows of length `24 + 48 = 72` frames in a trajectory.

        When `keypoints_frame == "world"`, transforms 3D hand keypoints into the head camera frame
        via `inv(head_poses_se3)` before FOV checks. Defaults to `"camera"` per App. C.1.1.
        """
        if head_poses_se3 is not None:
            if head_rotations is None:
                head_rotations = head_poses_se3[:, :3, :3]
            if head_positions is None:
                head_positions = head_poses_se3[:, :3, 3]

        if head_rotations is None or head_positions is None:
            raise ValueError(
                "Must provide either `head_poses_se3` ([T, 4, 4]) or both `head_rotations` ([T, 3, 3]) and `head_positions` ([T, 3])."
            )
        if left_hand_keypoints_3d is None or right_hand_keypoints_3d is None:
            raise ValueError(
                "Must provide `left_hand_keypoints_3d` and `right_hand_keypoints_3d` of shape [T, 21, 3]."
            )

        eff_fps = float(fps if fps is not None else self.config.fps)
        eff_kp_frame = keypoints_frame or self.config.keypoints_frame
        total_frames = int(head_rotations.shape[0])
        win_size = self.config.window_size
        past_f = self.config.past_frames
        stride = max(1, int(self.config.stride))
        device = head_rotations.device

        if total_frames < win_size:
            raise ValueError(
                f"Trajectory length T={total_frames} is shorter than required window size {win_size} "
                f"({self.config.past_frames} past + {self.config.future_frames} future)."
            )

        # Transform world-frame hand keypoints into camera frame if needed
        if eff_kp_frame == "world":
            left_cam = self.transform_world_keypoints_to_camera(
                left_hand_keypoints_3d, head_rotations, head_positions
            )
            right_cam = self.transform_world_keypoints_to_camera(
                right_hand_keypoints_3d, head_rotations, head_positions
            )
        else:
            left_cam = left_hand_keypoints_3d
            right_cam = right_hand_keypoints_3d

        # 1. Per-step head rotational speed (deg/s) [T - 1]
        head_rot_speed = self.compute_so3_rotational_speed_deg_s(head_rotations, fps=eff_fps)

        # 2. Per-step head translational speed (m/s) [T - 1]
        head_trans_speed = self.compute_translational_speed_m_s(head_positions, fps=eff_fps)

        # 3. Per-frame hand bone lengths [T, 2, 20] & per-episode bone medians [2, 20]
        left_bones = self.compute_hand_bone_lengths(left_cam)  # [T, 20]
        right_bones = self.compute_hand_bone_lengths(right_cam)  # [T, 20]
        both_bones = torch.stack([left_bones, right_bones], dim=1)  # [T, 2, 20]
        episode_bone_medians = torch.median(both_bones.float(), dim=0).values  # [2, 20]

        # 4. Per-frame both-hands in FOV checking ALL 21 keypoints/hand [T]
        both_hands_fov = self.check_hands_in_fov(
            left_hand_kp_cam=left_cam,
            right_hand_kp_cam=right_cam,
            K=camera_K,
            hand_visibility_mask=hand_visibility_mask,
            camera_model=camera_model,
            dist_coeffs=dist_coeffs,
        )

        # 5. Per-step wrist translational speed (m/s) [T - 1, 2]
        if wrist_positions is None:
            wrist_positions = torch.stack(
                [left_hand_keypoints_3d[:, 0, :], right_hand_keypoints_3d[:, 0, :]], dim=1
            )
        wrist_speed = self.compute_translational_speed_m_s(wrist_positions, fps=eff_fps)  # [T - 1, 2]

        window_starts = list(range(0, total_frames - win_size + 1, stride))
        num_windows = len(window_starts)

        mean_head_rot_list: List[torch.Tensor] = []
        max_head_rot_list: List[torch.Tensor] = []
        mean_head_trans_list: List[torch.Tensor] = []
        max_head_trans_list: List[torch.Tensor] = []
        max_bone_mad_list: List[torch.Tensor] = []
        fov_ratio_list: List[torch.Tensor] = []
        max_wrist_speed_list: List[torch.Tensor] = []
        window_ranges: List[Tuple[int, int, int]] = []

        for s in window_starts:
            e = s + win_size
            t0 = s + past_f
            window_ranges.append((s, t0, e))

            win_hr = head_rot_speed[s : e - 1]
            win_ht = head_trans_speed[s : e - 1]
            mean_head_rot_list.append(win_hr.mean())
            max_head_rot_list.append(win_hr.amax())
            mean_head_trans_list.append(win_ht.mean())
            max_head_trans_list.append(win_ht.amax())

            win_bones = both_bones[s:e]  # [72, 2, 20]
            win_bone_mad = self.compute_window_bone_relative_mad(
                win_bones, episode_medians=episode_bone_medians
            ).amax()

            win_fov = both_hands_fov[s:e].float().mean()
            win_wrist = wrist_speed[s : e - 1].amax()

            max_bone_mad_list.append(win_bone_mad)
            fov_ratio_list.append(win_fov)
            max_wrist_speed_list.append(win_wrist)

        win_mean_head_rot = torch.stack(mean_head_rot_list).to(device)
        win_max_head_rot = torch.stack(max_head_rot_list).to(device)
        win_mean_head_trans = torch.stack(mean_head_trans_list).to(device)
        win_max_head_trans = torch.stack(max_head_trans_list).to(device)
        win_max_bone_mad = torch.stack(max_bone_mad_list).to(device)
        win_fov_ratio = torch.stack(fov_ratio_list).to(device)
        win_max_wrist_speed = torch.stack(max_wrist_speed_list).to(device)

        # Table 8 specifies Mean <= 20 deg/s and Mean <= 0.2 m/s (configurable to "max")
        hr_metric = (
            win_mean_head_rot if self.config.head_speed_aggregation == "mean" else win_max_head_rot
        )
        ht_metric = (
            win_mean_head_trans if self.config.head_speed_aggregation == "mean" else win_max_head_trans
        )

        head_rot_pass = hr_metric <= self.config.max_head_rot_speed_deg_s
        head_trans_pass = ht_metric <= self.config.max_head_trans_speed_m_s
        bone_mad_pass = win_max_bone_mad <= self.config.max_hand_bone_rel_mad
        if self.config.require_both_hands_in_fov:
            hands_fov_pass = win_fov_ratio >= (1.0 - 1e-6)
        else:
            hands_fov_pass = torch.ones_like(head_rot_pass, dtype=torch.bool)
        wrist_speed_pass = win_max_wrist_speed <= self.config.max_wrist_trans_speed_m_s

        pass_mask = (
            head_rot_pass
            & head_trans_pass
            & bone_mad_pass
            & hands_fov_pass
            & wrist_speed_pass
        )

        # Per-frame quality mask: True on frames belonging to at least one passing window
        frame_quality_mask = torch.zeros(total_frames, dtype=torch.bool, device=device)
        for idx, (s, _, e) in enumerate(window_ranges):
            if bool(pass_mask[idx].item()):
                frame_quality_mask[s:e] = True

        num_passed = int(pass_mask.sum().item())
        summary = {
            "total_frames": total_frames,
            "window_size": win_size,
            "past_frames": self.config.past_frames,
            "future_frames": self.config.future_frames,
            "num_windows": num_windows,
            "num_passed": num_passed,
            "pass_rate": float(num_passed / max(num_windows, 1)),
            "head_rot_pass_rate": float(head_rot_pass.float().mean().item()),
            "head_trans_pass_rate": float(head_trans_pass.float().mean().item()),
            "bone_mad_pass_rate": float(bone_mad_pass.float().mean().item()),
            "hands_fov_pass_rate": float(hands_fov_pass.float().mean().item()),
            "wrist_speed_pass_rate": float(wrist_speed_pass.float().mean().item()),
            "keypoints_frame": eff_kp_frame,
            "head_speed_aggregation": self.config.head_speed_aggregation,
        }

        return Human1MQCResult(
            pass_mask=pass_mask,
            head_rot_pass=head_rot_pass,
            head_trans_pass=head_trans_pass,
            bone_mad_pass=bone_mad_pass,
            hands_fov_pass=hands_fov_pass,
            wrist_speed_pass=wrist_speed_pass,
            window_max_head_rot_deg_s=win_max_head_rot,
            window_max_head_trans_m_s=win_max_head_trans,
            window_mean_head_rot_deg_s=win_mean_head_rot,
            window_mean_head_trans_m_s=win_mean_head_trans,
            window_max_bone_rel_mad=win_max_bone_mad,
            window_hands_fov_ratio=win_fov_ratio,
            window_max_wrist_speed_m_s=win_max_wrist_speed,
            frame_quality_mask=frame_quality_mask,
            window_ranges=window_ranges,
            summary=summary,
        )

    def forward(self, *args: Any, **kwargs: Any) -> Human1MQCResult:
        return self.evaluate_trajectory(*args, **kwargs)


@dataclass
class HumanDataStudioV132Config:
    """
    Thresholds for Table 9: In-Lab Human Data Studio Guidelines v1.3.2 (App. C.1.3, p. 59).
    """

    fps: float = 30.0
    # Stable head pose (no rotation)
    max_head_rot_speed_deg_s: float = 5.0
    max_head_trans_speed_m_s: float = 0.05
    # Both hands in 100% of frames
    min_hands_visible_frame_ratio: float = 1.0
    # Wrist speed pace bounds: <5% >= 0.40 m/s, <=60% < 0.03 m/s
    fast_wrist_speed_threshold_m_s: float = 0.40
    max_fast_wrist_fraction: float = 0.05  # strictly < 5%
    idle_wrist_speed_threshold_m_s: float = 0.03
    max_idle_wrist_fraction: float = 0.60  # <= 60%
    # Wrist camera alignment: 4.4 cm calibration block scale 0.8-1.2x, hand IoU > 0.5
    calibration_block_size_m: float = 0.044
    min_block_scale_ratio: float = 0.8
    max_block_scale_ratio: float = 1.2
    min_hand_alignment_iou: float = 0.5  # strictly > 0.5
    # Speed-conditioned hand-pose jitter <= 4.0x robot reference per speed band
    max_jitter_ratio_vs_robot: float = 4.0
    speed_band_edges_m_s: Tuple[float, ...] = (0.0, 0.03, 0.20, 0.40, float("inf"))
    default_robot_ref_jitter_by_band: Tuple[float, ...] = (0.5, 1.5, 3.0, 6.0)
    min_pose_confidence: float = 0.5


@dataclass
class HumanDataStudioV132Result:
    """Validation result for Table 9 In-Lab Human Data Studio v1.3.2 criteria."""

    passed: bool
    head_stable_pass: bool
    hands_fov_pass: bool
    wrist_fast_fraction_pass: bool
    wrist_idle_fraction_pass: bool
    block_scale_pass: bool
    hand_iou_pass: bool
    jitter_pass: bool
    confidence_pass: bool
    metrics: Dict[str, Any] = field(default_factory=dict)


class HumanDataStudioV132Validator(nn.Module):
    """
    Validates in-lab human recordings against Table 9 (Human Data Studio Guidelines v1.3.2, p. 59):
      - Stable head pose (no rotation) & both hands visible in 100% of frames
      - Wrist speed: `<5%` samples `>= 0.40 m/s` and `<= 60%` samples `< 0.03 m/s`
      - Wrist camera calibration: `4.4 cm` block scale in `[0.8, 1.2]x` robot view & hand `IoU > 0.5`
      - Speed-conditioned hand-pose jitter `<= 4x` robot reference across speed bands
    """

    def __init__(
        self,
        config: Optional[HumanDataStudioV132Config] = None,
        fov_filter: Optional[Human1MQuantitativeFilter] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.config = config or HumanDataStudioV132Config(**kwargs)
        self.fov_filter = fov_filter or Human1MQuantitativeFilter(
            Human1MFilterConfig(fps=self.config.fps, min_visible_keypoint_ratio=1.0)
        )

    @staticmethod
    def compute_hand_pose_jitter(hand_keypoints_3d: torch.Tensor, fps: float = 30.0) -> torch.Tensor:
        """
        Computes per-frame hand-pose jitter as mean 3D acceleration magnitude (m/s^2)
        across all 21 keypoints: `||p[t+1] - 2*p[t] + p[t-1]||_2 * fps^2`.
        Returns tensor of shape `[T - 2]`.
        """
        p = hand_keypoints_3d.float()
        if p.shape[0] < 3:
            return torch.zeros(0, dtype=torch.float32, device=p.device)
        accel = (p[2:] - 2.0 * p[1:-1] + p[:-2]) * (float(fps) ** 2)  # [T-2, 21, 3]
        return torch.linalg.norm(accel, dim=-1).mean(dim=-1)  # [T-2]

    def evaluate_episode(
        self,
        head_rotations: Optional[torch.Tensor] = None,
        head_positions: Optional[torch.Tensor] = None,
        head_poses_se3: Optional[torch.Tensor] = None,
        left_hand_keypoints_3d: Optional[torch.Tensor] = None,
        right_hand_keypoints_3d: Optional[torch.Tensor] = None,
        wrist_positions: Optional[torch.Tensor] = None,
        hand_visibility_mask: Optional[torch.Tensor] = None,
        camera_K: Optional[torch.Tensor] = None,
        keypoints_frame: Literal["camera", "world"] = "camera",
        calibration_block_scale_ratio: Optional[float] = None,
        observed_block_px: Optional[float] = None,
        robot_ref_block_px: Optional[float] = None,
        hand_alignment_iou: Optional[float] = None,
        robot_ref_jitter_by_band: Optional[Sequence[float]] = None,
        pose_confidence: Optional[torch.Tensor] = None,
        fps: Optional[float] = None,
    ) -> HumanDataStudioV132Result:
        """Evaluates an in-lab episode against all Table 9 v1.3.2 studio criteria."""
        if head_poses_se3 is not None:
            if head_rotations is None:
                head_rotations = head_poses_se3[:, :3, :3]
            if head_positions is None:
                head_positions = head_poses_se3[:, :3, 3]

        if left_hand_keypoints_3d is None or right_hand_keypoints_3d is None:
            raise ValueError("Must provide both `left_hand_keypoints_3d` and `right_hand_keypoints_3d`.")

        eff_fps = float(fps if fps is not None else self.config.fps)

        # 1. Head stability (no rotation)
        if head_rotations is not None and head_positions is not None and head_rotations.shape[0] >= 2:
            hr_speed = Human1MQuantitativeFilter.compute_so3_rotational_speed_deg_s(
                head_rotations, fps=eff_fps
            )
            ht_speed = Human1MQuantitativeFilter.compute_translational_speed_m_s(
                head_positions, fps=eff_fps
            )
            mean_hr = float(hr_speed.mean().item())
            mean_ht = float(ht_speed.mean().item())
            head_stable_pass = (
                mean_hr <= self.config.max_head_rot_speed_deg_s
                and mean_ht <= self.config.max_head_trans_speed_m_s
            )
        else:
            mean_hr = 0.0
            mean_ht = 0.0
            head_stable_pass = True

        # 2. Both hands in 100% of frames
        if keypoints_frame == "world" and head_rotations is not None and head_positions is not None:
            left_cam = Human1MQuantitativeFilter.transform_world_keypoints_to_camera(
                left_hand_keypoints_3d, head_rotations, head_positions
            )
            right_cam = Human1MQuantitativeFilter.transform_world_keypoints_to_camera(
                right_hand_keypoints_3d, head_rotations, head_positions
            )
        else:
            left_cam = left_hand_keypoints_3d
            right_cam = right_hand_keypoints_3d

        both_vis = self.fov_filter.check_hands_in_fov(
            left_hand_kp_cam=left_cam,
            right_hand_kp_cam=right_cam,
            K=camera_K,
            hand_visibility_mask=hand_visibility_mask,
            min_visible_ratio=1.0,
        )
        hands_visible_ratio = float(both_vis.float().mean().item())
        hands_fov_pass = hands_visible_ratio >= (self.config.min_hands_visible_frame_ratio - 1e-6)

        # 3. Wrist speed distribution: <5% >= 0.40 m/s, <=60% < 0.03 m/s
        if wrist_positions is None:
            wrist_positions = torch.stack(
                [left_hand_keypoints_3d[:, 0, :], right_hand_keypoints_3d[:, 0, :]], dim=1
            )
        wrist_speeds = Human1MQuantitativeFilter.compute_translational_speed_m_s(
            wrist_positions, fps=eff_fps
        )  # [T - 1, 2]
        flat_speeds = wrist_speeds.flatten()
        fast_frac = float((flat_speeds >= self.config.fast_wrist_speed_threshold_m_s).float().mean().item())
        idle_frac = float((flat_speeds < self.config.idle_wrist_speed_threshold_m_s).float().mean().item())
        wrist_fast_fraction_pass = fast_frac < self.config.max_fast_wrist_fraction
        wrist_idle_fraction_pass = idle_frac <= self.config.max_idle_wrist_fraction

        # 4. Wrist camera alignment: 4.4 cm block scale in [0.8, 1.2]x & hand IoU > 0.5
        block_scale = calibration_block_scale_ratio
        if block_scale is None and observed_block_px is not None and robot_ref_block_px is not None:
            block_scale = float(observed_block_px) / max(float(robot_ref_block_px), 1e-6)
        if block_scale is None:
            block_scale_pass = True
        else:
            block_scale_pass = (
                self.config.min_block_scale_ratio <= float(block_scale) <= self.config.max_block_scale_ratio
            )

        if hand_alignment_iou is None:
            hand_iou_pass = True
        else:
            hand_iou_pass = float(hand_alignment_iou) > self.config.min_hand_alignment_iou

        # 5. Speed-conditioned hand-pose jitter <= 4x robot reference per speed band
        left_jitter = self.compute_hand_pose_jitter(left_hand_keypoints_3d, fps=eff_fps)
        right_jitter = self.compute_hand_pose_jitter(right_hand_keypoints_3d, fps=eff_fps)
        band_edges = self.config.speed_band_edges_m_s
        ref_jitters = tuple(
            robot_ref_jitter_by_band
            if robot_ref_jitter_by_band is not None
            else self.config.default_robot_ref_jitter_by_band
        )
        band_ratios: Dict[str, float] = {}
        jitter_pass = True
        if left_jitter.numel() > 0:
            # Align per-frame jitter [T-2] with average wrist speed at interior frames [T-2, 2]
            interior_speeds = 0.5 * (wrist_speeds[:-1] + wrist_speeds[1:])  # [T-2, 2]
            both_jitters = torch.stack([left_jitter, right_jitter], dim=1)  # [T-2, 2]
            sp_flat = interior_speeds.flatten()
            jt_flat = both_jitters.flatten()
            for b_i in range(len(band_edges) - 1):
                lo, hi = band_edges[b_i], band_edges[b_i + 1]
                in_band = (sp_flat >= lo) & (sp_flat < hi)
                if bool(in_band.any().item()):
                    mean_j = float(jt_flat[in_band].mean().item())
                    ref_j = float(ref_jitters[min(b_i, len(ref_jitters) - 1)])
                    ratio = mean_j / max(ref_j, 1e-6)
                    band_ratios[f"[{lo:.2f},{hi:.2f})"] = ratio
                    if ratio > self.config.max_jitter_ratio_vs_robot:
                        jitter_pass = False

        # 6. Optional per-frame hand-pose confidence
        if pose_confidence is not None and pose_confidence.numel() > 0:
            mean_conf = float(pose_confidence.float().mean().item())
            confidence_pass = mean_conf >= self.config.min_pose_confidence
        else:
            mean_conf = 1.0
            confidence_pass = True

        passed = (
            head_stable_pass
            and hands_fov_pass
            and wrist_fast_fraction_pass
            and wrist_idle_fraction_pass
            and block_scale_pass
            and hand_iou_pass
            and jitter_pass
            and confidence_pass
        )

        return HumanDataStudioV132Result(
            passed=passed,
            head_stable_pass=head_stable_pass,
            hands_fov_pass=hands_fov_pass,
            wrist_fast_fraction_pass=wrist_fast_fraction_pass,
            wrist_idle_fraction_pass=wrist_idle_fraction_pass,
            block_scale_pass=block_scale_pass,
            hand_iou_pass=hand_iou_pass,
            jitter_pass=jitter_pass,
            confidence_pass=confidence_pass,
            metrics={
                "mean_head_rot_deg_s": mean_hr,
                "mean_head_trans_m_s": mean_ht,
                "hands_visible_frame_ratio": hands_visible_ratio,
                "wrist_fast_fraction_ge_0_40": fast_frac,
                "wrist_idle_fraction_lt_0_03": idle_frac,
                "calibration_block_scale_ratio": block_scale,
                "hand_alignment_iou": hand_alignment_iou,
                "speed_band_jitter_ratios": band_ratios,
                "mean_pose_confidence": mean_conf,
            },
        )

    def forward(self, *args: Any, **kwargs: Any) -> HumanDataStudioV132Result:
        return self.evaluate_episode(*args, **kwargs)
