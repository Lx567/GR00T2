"""
Human-1M Quantitative Filtering Pipeline (Sec. C.1, Table 8).

Evaluates egocentric human manipulation trajectories over sliding windows of
24 past frames + 48 future frames (72 frames total) against 5 physical/kinematic criteria:
  1. Head rotational speed <= 20.0 deg/s (computed via SO(3) relative rotation angle * fps)
  2. Head translational speed <= 0.2 m/s
  3. Hand bone-length relative MAD error <= 0.05 across all 21 hand keypoints / 20 bone segments:
       median(|L_t - median(L)|) / median(L) <= 0.05
  4. Both hands visible within camera FOV across the window
  5. Wrist translational speed <= 1.0 m/s
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
    max_hand_bone_rel_mad: float = 0.05
    require_both_hands_in_fov: bool = True
    max_wrist_trans_speed_m_s: float = 1.0

    fov_width_px: int = 320
    fov_height_px: int = 224
    min_depth_m: float = 0.05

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
            "window_max_bone_rel_mad",
            "window_hands_fov_ratio",
            "window_max_wrist_speed_m_s",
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
        cos_theta = torch.clamp((trace - 1.0) * 0.5, -1.0 + 1e-7, 1.0 - 1e-7)
        # Handle exact 1.0 without numerical NaN
        raw_cos = (trace - 1.0) * 0.5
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

    def compute_hand_bone_lengths(self, hand_keypoints_3d: torch.Tensor) -> torch.Tensor:
        """
        Computes 20 bone segment lengths from 21 3D hand keypoints.

        Args:
            hand_keypoints_3d: [..., 21, 3]

        Returns:
            bone_lengths: [..., 20]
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
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """
        Computes relative MAD error across a window of bone lengths:
            rel_mad = median_t(|L_t - median_t(L)|) / median_t(L)
        Args:
            window_bone_lengths: [W, ..., 20] where W = 72 is the temporal window length.
        Returns:
            max relative MAD across all bone segments (scalar or [...] tensor).
        """
        med_L = torch.median(window_bone_lengths, dim=0).values  # [..., 20]
        abs_dev = torch.abs(window_bone_lengths - med_L.unsqueeze(0))
        mad = torch.median(abs_dev, dim=0).values  # [..., 20]
        rel_mad = mad / torch.clamp(med_L, min=eps)
        return rel_mad.amax(dim=-1)

    def check_hands_in_fov(
        self,
        left_hand_kp_cam: torch.Tensor,
        right_hand_kp_cam: torch.Tensor,
        K: Optional[torch.Tensor] = None,
        hand_visibility_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Checks per-frame whether both left and right hands are visible within the camera FOV.

        Args:
            left_hand_kp_cam: [T, 21, 3] in camera frame (or normalized coordinates).
            right_hand_kp_cam: [T, 21, 3] in camera frame.
            K: Optional [3, 3] intrinsics matrix. If None, uses a default pinhole model for
               `fov_width_px x fov_height_px` or checks wrist/palm visibility.
            hand_visibility_mask: Optional [T, 2] explicit visibility indicator (bool or float > 0.5).

        Returns:
            both_visible: [T] boolean tensor.
        """
        if hand_visibility_mask is not None:
            vis = hand_visibility_mask > 0.5 if hand_visibility_mask.is_floating_point() else hand_visibility_mask.bool()
            if vis.dim() == 2 and vis.shape[1] >= 2:
                return vis[:, 0] & vis[:, 1]
            return vis.flatten().bool()

        w_px = float(self.config.fov_width_px)
        h_px = float(self.config.fov_height_px)
        device = left_hand_kp_cam.device

        if K is None:
            fx = fy = 0.8 * w_px
            cx = 0.5 * w_px
            cy = 0.5 * h_px
        else:
            K_f = K.float()
            fx = float(K_f[0, 0].item())
            fy = float(K_f[1, 1].item())
            cx = float(K_f[0, 2].item())
            cy = float(K_f[1, 2].item())

        def _hand_in_fov(kp: torch.Tensor) -> torch.Tensor:
            # Check centroid/wrist of the hand is in front of camera and within image FOV
            centroid = kp.float().mean(dim=-2)  # [T, 3]
            x, y, z = centroid[:, 0], centroid[:, 1], centroid[:, 2]
            z_valid = z > self.config.min_depth_m
            z_safe = torch.clamp(z, min=1e-4)
            u = fx * (x / z_safe) + cx
            v = fy * (y / z_safe) + cy
            in_bounds = (u >= 0.0) & (u < w_px) & (v >= 0.0) & (v < h_px)
            return z_valid & in_bounds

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
    ) -> Human1MQCResult:
        """
        Runs the 5-stage Human-1M Table 8 quantitative filtering pipeline across all sliding
        windows of length `24 + 48 = 72` frames in a trajectory.

        Args:
            head_rotations: [T, 3, 3] SO(3) rotation matrices (optional if `head_poses_se3` is given).
            head_positions: [T, 3] 3D head positions in meters (optional if `head_poses_se3` is given).
            head_poses_se3: [T, 4, 4] SE(3) head pose matrices.
            left_hand_keypoints_3d: [T, 21, 3] 3D keypoints for the left hand.
            right_hand_keypoints_3d: [T, 21, 3] 3D keypoints for the right hand.
            wrist_positions: Optional [T, 2, 3] left/right wrist positions (defaults to keypoint 0 of each hand).
            hand_visibility_mask: Optional [T, 2] boolean/confidence mask for both hands in FOV.
            camera_K: Optional [3, 3] camera intrinsics for FOV check.
            fps: Optional override for trajectory frame rate (defaults to `config.fps`).

        Returns:
            `Human1MQCResult` containing per-window boolean pass masks and summary metrics.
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

        # 1. Per-step head rotational speed (deg/s) [T - 1]
        head_rot_speed = self.compute_so3_rotational_speed_deg_s(head_rotations, fps=eff_fps)

        # 2. Per-step head translational speed (m/s) [T - 1]
        head_trans_speed = self.compute_translational_speed_m_s(head_positions, fps=eff_fps)

        # 3. Per-frame hand bone lengths [T, 2, 20]
        left_bones = self.compute_hand_bone_lengths(left_hand_keypoints_3d)  # [T, 20]
        right_bones = self.compute_hand_bone_lengths(right_hand_keypoints_3d)  # [T, 20]
        both_bones = torch.stack([left_bones, right_bones], dim=1)  # [T, 2, 20]

        # 4. Per-frame both-hands in FOV [T]
        both_hands_fov = self.check_hands_in_fov(
            left_hand_kp_cam=left_hand_keypoints_3d,
            right_hand_kp_cam=right_hand_keypoints_3d,
            K=camera_K,
            hand_visibility_mask=hand_visibility_mask,
        )

        # 5. Per-step wrist translational speed (m/s) [T - 1, 2]
        if wrist_positions is None:
            wrist_positions = torch.stack(
                [left_hand_keypoints_3d[:, 0, :], right_hand_keypoints_3d[:, 0, :]], dim=1
            )
        wrist_speed = self.compute_translational_speed_m_s(wrist_positions, fps=eff_fps)  # [T - 1, 2]

        window_starts = list(range(0, total_frames - win_size + 1, stride))
        num_windows = len(window_starts)

        max_head_rot_list: List[torch.Tensor] = []
        max_head_trans_list: List[torch.Tensor] = []
        max_bone_mad_list: List[torch.Tensor] = []
        fov_ratio_list: List[torch.Tensor] = []
        max_wrist_speed_list: List[torch.Tensor] = []
        window_ranges: List[Tuple[int, int, int]] = []

        for s in window_starts:
            e = s + win_size
            t0 = s + past_f
            window_ranges.append((s, t0, e))

            # Transitions inside [s, e) have indices [s, e - 1) in (T - 1)-length speed arrays
            win_head_rot = head_rot_speed[s : e - 1].amax()
            win_head_trans = head_trans_speed[s : e - 1].amax()

            win_bones = both_bones[s:e]  # [72, 2, 20]
            win_bone_mad = self.compute_window_bone_relative_mad(win_bones).amax()

            win_fov = both_hands_fov[s:e].float().mean()
            win_wrist = wrist_speed[s : e - 1].amax()

            max_head_rot_list.append(win_head_rot)
            max_head_trans_list.append(win_head_trans)
            max_bone_mad_list.append(win_bone_mad)
            fov_ratio_list.append(win_fov)
            max_wrist_speed_list.append(win_wrist)

        win_max_head_rot = torch.stack(max_head_rot_list).to(device)
        win_max_head_trans = torch.stack(max_head_trans_list).to(device)
        win_max_bone_mad = torch.stack(max_bone_mad_list).to(device)
        win_fov_ratio = torch.stack(fov_ratio_list).to(device)
        win_max_wrist_speed = torch.stack(max_wrist_speed_list).to(device)

        head_rot_pass = win_max_head_rot <= self.config.max_head_rot_speed_deg_s
        head_trans_pass = win_max_head_trans <= self.config.max_head_trans_speed_m_s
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
            window_max_bone_rel_mad=win_max_bone_mad,
            window_hands_fov_ratio=win_fov_ratio,
            window_max_wrist_speed_m_s=win_max_wrist_speed,
            window_ranges=window_ranges,
            summary=summary,
        )

    def forward(self, *args: Any, **kwargs: Any) -> Human1MQCResult:
        return self.evaluate_trajectory(*args, **kwargs)
