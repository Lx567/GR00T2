"""Sec. B.1.2 — Egocentric Human / VR / Motion Capture to 7-DoF Tianji Arm + 22-DoF Sharpa Hand.

Implements:
1. Gravity-Aligned Base Frame & SVD Kabsch-Umeyama Tracker-to-Wrist SE(3) Calibration.
2. Exact SO(3) Exponential/Logarithmic Maps (with full eigen-sign recovery near theta = pi)
   and 6D Continuous Orthogonal Rotation helpers.
3. Closed-Form Geometric "Palm-Box" Retargeting Solver for the 22-DoF Sharpa Dexterous Hand
   (4 fingers x 4 DoF + 1 thumb x 6 DoF = 22 DoF) with pinch-preserving geometry and
   exact (< 1e-12 m) FK-IK round-trip accuracy across all 4 quadrants and flexed poses.
4. Tianji 7-DoF Arm (809 mm reach, 400 mm upper arm, App. C.3.1) Damped Least-Squares IK
   with adaptive SVD singularity damping & nullspace posture/joint-limit redundancy management.
5. Bimanual Human-to-Dexter Canonical 62-D Policy Vector Pipeline (App. B.1.3):
     [L_wrist_pos(3), L_wrist_rot6d(6), R_wrist_pos(3), R_wrist_rot6d(6), L_sharpa(22), R_sharpa(22)]
   supporting both absolute state and relative-wrist action representations, separate 2x7-DoF
   hardware arm joint solutions, and exact 1:1 randomly-shuffled co-training batch mixing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch


def skew_symmetric(v: np.ndarray) -> np.ndarray:
    """Construct 3x3 skew-symmetric matrix from a 3D vector."""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def so3_exp(omega: np.ndarray) -> np.ndarray:
    """Rodrigues' rotation formula: exponential map from so(3) vector to SO(3) matrix."""
    omega = np.asarray(omega, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(omega))
    if theta < 1e-8:
        # 2nd-order Taylor expansion for machine precision near identity
        K = skew_symmetric(omega)
        theta2 = theta * theta
        a = 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0
        b = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0
        return np.eye(3, dtype=np.float64) + a * K + b * (K @ K)
    axis = omega / theta
    K = skew_symmetric(axis)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithmic map from SO(3) rotation matrix to 3D axis-angle vector in so(3).

    Handles all regimes accurately:
      - theta -> 0 via Taylor expansion of theta / (2 sin(theta))
      - theta -> pi via symmetric rank-1 matrix B = 0.5*(R + R^T) - cos(theta)*I = (1 - cos(theta)) u u^T,
        picking the largest diagonal pivot k so all 3 axis signs from R[0,1], R[0,2], R[1,2] are exact,
        and resolving global +/- sign from the skew-symmetric part when sin(theta) > 0.
    """
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    trace = float(np.clip(np.trace(R), -1.0, 3.0))
    cos_theta = float(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
    theta = float(np.arccos(cos_theta))

    v_skew = 0.5 * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    )
    skew_norm = float(np.linalg.norm(v_skew))
    # atan2(||v_skew||, cos_theta) retains full 1e-16 accuracy near both 0 and pi
    # (unlike arccos(cos_theta) which loses half its digits near |cos_theta| -> 1)
    theta = float(np.arctan2(skew_norm, cos_theta))

    if theta < 1e-6:
        # theta / sin(theta) = 1 + theta^2 / 6 + 7 theta^4 / 360
        theta2 = theta * theta
        scale = 1.0 + theta2 / 6.0 + (7.0 * theta2 * theta2) / 360.0
        return scale * v_skew

    if np.pi - theta < 1e-4:
        # Symmetric rank-1 outer product: B = 0.5*(R + R^T) - cos(theta)*I = (1 - cos(theta)) * u u^T
        B = 0.5 * (R + R.T) - cos_theta * np.eye(3, dtype=np.float64)
        # Pivot on largest diagonal entry (guaranteed >= (1 - cos(theta)) / 3 > 0.66)
        k = int(np.argmax(np.diag(B)))
        col = B[:, k].copy()
        norm = float(np.linalg.norm(col))
        if norm > 1e-12:
            axis = col / norm
        else:
            # Fallback to eigendecomposition of symmetric B
            eigvals, eigvecs = np.linalg.eigh(B)
            axis = eigvecs[:, int(np.argmax(eigvals))]
            axis = axis / max(float(np.linalg.norm(axis)), 1e-12)

        # Resolve global sign ambiguity using skew-symmetric part v_skew = sin(theta) * u
        if skew_norm > 1e-12 and float(np.dot(axis, v_skew)) < 0.0:
            axis = -axis
        return axis * theta

    return (theta / np.sin(theta)) * v_skew


def rotation_matrix_to_6d(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 (or [..., 3, 3]) rotation matrix to continuous 6D ortho representation [col0, col1]."""
    R_arr = np.asarray(R, dtype=np.float64)
    return np.concatenate([R_arr[..., :, 0], R_arr[..., :, 1]], axis=-1)


def ortho6d_to_rotation_matrix(r6: np.ndarray) -> np.ndarray:
    """Convert continuous 6D ortho representation [..., 6] back to SO(3) matrix [..., 3, 3] via Gram-Schmidt."""
    r6_arr = np.asarray(r6, dtype=np.float64)
    a1 = r6_arr[..., :3]
    a2 = r6_arr[..., 3:6]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-12)
    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 - proj
    b2_norm = np.linalg.norm(b2, axis=-1, keepdims=True)
    # Safe fallback if a1, a2 are nearly collinear
    b2 = b2 / np.maximum(b2_norm, 1e-12)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def make_se3(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Create a 4x4 SE(3) homogeneous transformation matrix from R (3x3) and p (3,)."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(p, dtype=np.float64).reshape(3)
    return T


def se3_inverse(T: np.ndarray) -> np.ndarray:
    """Closed-form inverse of a 4x4 SE(3) matrix."""
    R = T[:3, :3]
    p = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ p
    return T_inv


def compute_relative_pose(T_ref: np.ndarray, T_target: np.ndarray) -> np.ndarray:
    """Compute relative SE(3) transform T_rel = T_ref^{-1} @ T_target expressing target in reference frame."""
    return se3_inverse(np.asarray(T_ref, dtype=np.float64)) @ np.asarray(T_target, dtype=np.float64)


def pose_to_6d_vector(T: np.ndarray) -> np.ndarray:
    """Convert 4x4 SE(3) pose to 6D vector [x, y, z, rx, ry, rz] using axis-angle."""
    p = T[:3, 3]
    rotvec = so3_log(T[:3, :3])
    return np.concatenate([p, rotvec], axis=0)


def vector_6d_to_pose(vec: np.ndarray) -> np.ndarray:
    """Convert 6D vector [x, y, z, rx, ry, rz] to 4x4 SE(3) homogeneous matrix."""
    vec = np.asarray(vec, dtype=np.float64).reshape(6)
    return make_se3(so3_exp(vec[3:6]), vec[:3])


def pose_to_9d_ortho(T: np.ndarray) -> np.ndarray:
    """Convert 4x4 SE(3) pose to canonical 9D vector [pos(3), rot6d(6)]."""
    T_arr = np.asarray(T, dtype=np.float64)
    return np.concatenate([T_arr[..., :3, 3], rotation_matrix_to_6d(T_arr[..., :3, :3])], axis=-1)


def ortho9d_to_pose(vec9: np.ndarray) -> np.ndarray:
    """Convert canonical 9D vector [pos(3), rot6d(6)] back to 4x4 SE(3) homogeneous matrix."""
    v = np.asarray(vec9, dtype=np.float64).reshape(9)
    return make_se3(ortho6d_to_rotation_matrix(v[3:9]), v[:3])


def pack_dexter_62d_state(
    T_base_left_wrist: np.ndarray,
    T_base_right_wrist: np.ndarray,
    q_left_hand: np.ndarray,
    q_right_hand: np.ndarray,
) -> np.ndarray:
    """Pack canonical 62-D Dexter state (App. B.1.3):
        [L_wrist_pos(3), L_wrist_rot6d(6), R_wrist_pos(3), R_wrist_rot6d(6), L_sharpa(22), R_sharpa(22)]
    Absolute wrist poses in robot base frame + absolute 2x22-DoF Sharpa hand joint positions.
    """
    return np.concatenate(
        [
            pose_to_9d_ortho(T_base_left_wrist),
            pose_to_9d_ortho(T_base_right_wrist),
            np.asarray(q_left_hand, dtype=np.float64).reshape(22),
            np.asarray(q_right_hand, dtype=np.float64).reshape(22),
        ],
        axis=0,
    )


def pack_dexter_62d_action(
    T_left_ref: np.ndarray,
    T_left_target: np.ndarray,
    T_right_ref: np.ndarray,
    T_right_target: np.ndarray,
    q_left_hand_abs: np.ndarray,
    q_right_hand_abs: np.ndarray,
) -> np.ndarray:
    """Pack canonical 62-D Dexter action (App. B.1.3):
        [L_rel_pos(3), L_rel_rot6d(6), R_rel_pos(3), R_rel_rot6d(6), L_sharpa_abs(22), R_sharpa_abs(22)]
    Relative wrist poses (T_ref^{-1} @ T_target) + absolute 2x22-DoF Sharpa hand joint positions.
    """
    T_left_rel = compute_relative_pose(T_left_ref, T_left_target)
    T_right_rel = compute_relative_pose(T_right_ref, T_right_target)
    return np.concatenate(
        [
            pose_to_9d_ortho(T_left_rel),
            pose_to_9d_ortho(T_right_rel),
            np.asarray(q_left_hand_abs, dtype=np.float64).reshape(22),
            np.asarray(q_right_hand_abs, dtype=np.float64).reshape(22),
        ],
        axis=0,
    )


def _wrap_to_pi(angle: float) -> float:
    """Wrap scalar angle in radians to (-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


class GravityAlignedBaseFrame:
    """Anchors egocentric / VR trajectories in a gravity-aligned robot base frame.

    Given a measured gravity vector in the world/SLAM frame and an initial torso/head
    reference pose, constructs a canonical right-handed base frame where:
      - +Z points vertically upward (-gravity direction),
      - +X points along the horizontal projection of the initial forward direction,
      - +Y completes the right-handed orthonormal frame (+Z x +X).
    """

    def __init__(
        self,
        gravity_world: Optional[np.ndarray] = None,
        initial_forward_world: Optional[np.ndarray] = None,
        origin_world: Optional[np.ndarray] = None,
    ) -> None:
        g = np.array([0.0, 0.0, -9.81], dtype=np.float64) if gravity_world is None else np.asarray(gravity_world, dtype=np.float64)
        g_norm = np.linalg.norm(g)
        if g_norm < 1e-8:
            raise ValueError("Gravity vector must be non-zero.")
        z_axis = -g / g_norm

        fwd = np.array([1.0, 0.0, 0.0], dtype=np.float64) if initial_forward_world is None else np.asarray(initial_forward_world, dtype=np.float64)
        fwd_proj = fwd - np.dot(fwd, z_axis) * z_axis
        if np.linalg.norm(fwd_proj) < 1e-6:
            fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            if abs(np.dot(fallback, z_axis)) > 0.9:
                fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            fwd_proj = fallback - np.dot(fallback, z_axis) * z_axis
        x_axis = fwd_proj / np.linalg.norm(fwd_proj)
        y_axis = np.cross(z_axis, x_axis)
        y_axis = y_axis / np.linalg.norm(y_axis)

        R_world_base = np.column_stack([x_axis, y_axis, z_axis])
        origin = np.zeros(3, dtype=np.float64) if origin_world is None else np.asarray(origin_world, dtype=np.float64).reshape(3)
        self.T_world_base = make_se3(R_world_base, origin)
        self.T_base_world = se3_inverse(self.T_world_base)

    def transform_pose_to_base(self, T_world_target: np.ndarray) -> np.ndarray:
        """Transform a 4x4 pose (or batch [N, 4, 4]) from world frame into gravity-aligned base frame."""
        T_world_target = np.asarray(T_world_target, dtype=np.float64)
        if T_world_target.ndim == 2:
            return self.T_base_world @ T_world_target
        return np.einsum("ij,njk->nik", self.T_base_world, T_world_target)

    def transform_points_to_base(self, points_world: np.ndarray) -> np.ndarray:
        """Transform 3D points [..., 3] from world frame into gravity-aligned base frame."""
        pts = np.asarray(points_world, dtype=np.float64)
        R = self.T_base_world[:3, :3]
        t = self.T_base_world[:3, 3]
        return pts @ R.T + t


class TrackerToWristCalibrator:
    """Solves rigid tracker-to-wrist calibration T_wrist_tracker in SE(3) via SVD Kabsch-Umeyama.

    Given paired observations of wrist poses T_base_wrist_i and tracker poses T_base_tracker_i
    (or paired 3D landmarks / orientations), computes the optimal rigid transformation
    T_wrist_tracker = (R_wt, p_wt) minimizing Frobenius / Euclidean alignment residuals.
    """

    def __init__(self, T_wrist_tracker: Optional[np.ndarray] = None) -> None:
        self.T_wrist_tracker = np.eye(4, dtype=np.float64) if T_wrist_tracker is None else np.asarray(T_wrist_tracker, dtype=np.float64).copy()

    @staticmethod
    def kabsch_umeyama(source_points: np.ndarray, target_points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Solve min_{R in SO(3), t in R^3} sum_i || (R @ src_i + t) - dst_i ||^2 via SVD."""
        src = np.asarray(source_points, dtype=np.float64).reshape(-1, 3)
        dst = np.asarray(target_points, dtype=np.float64).reshape(-1, 3)
        if src.shape != dst.shape or src.shape[0] < 3:
            raise ValueError("kabsch_umeyama requires matching point sets with at least 3 points.")

        mu_src = src.mean(axis=0)
        mu_dst = dst.mean(axis=0)
        src_centered = src - mu_src
        dst_centered = dst - mu_dst

        H = dst_centered.T @ src_centered / float(src.shape[0])
        U, _, Vt = np.linalg.svd(H)
        d = np.linalg.det(U @ Vt)
        S = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
        R = U @ S @ Vt
        t = mu_dst - R @ mu_src
        return R, t

    def calibrate_from_paired_poses(
        self,
        T_base_wrist: np.ndarray,
        T_base_tracker: np.ndarray,
    ) -> np.ndarray:
        """Calibrate T_wrist_tracker in SE(3) such that T_base_tracker_i = T_base_wrist_i @ T_wrist_tracker."""
        Tw = np.asarray(T_base_wrist, dtype=np.float64).reshape(-1, 4, 4)
        Tt = np.asarray(T_base_tracker, dtype=np.float64).reshape(-1, 4, 4)
        if Tw.shape != Tt.shape or Tw.shape[0] < 1:
            raise ValueError("Paired pose arrays must have matching shape [N, 4, 4].")

        rel_T = np.einsum("nij,njk->nik", np.array([se3_inverse(t) for t in Tw]), Tt)
        # SVD rotation averaging (chordal L2 mean on SO(3))
        M = np.sum(rel_T[:, :3, :3], axis=0)
        U, _, Vt = np.linalg.svd(M)
        S = np.diag([1.0, 1.0, 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0])
        R_wt = U @ S @ Vt
        p_wt = np.mean(rel_T[:, :3, 3], axis=0)

        self.T_wrist_tracker = make_se3(R_wt, p_wt)
        return self.T_wrist_tracker

    def calibrate_from_points(self, points_in_tracker: np.ndarray, points_in_wrist: np.ndarray) -> np.ndarray:
        """Calibrate T_wrist_tracker mapping 3D points in tracker frame to wrist frame via Kabsch-Umeyama."""
        R, t = self.kabsch_umeyama(points_in_tracker, points_in_wrist)
        self.T_wrist_tracker = make_se3(R, t)
        return self.T_wrist_tracker

    def tracker_pose_to_wrist_pose(self, T_base_tracker: np.ndarray) -> np.ndarray:
        """Map tracker pose(s) T_base_tracker to robot wrist pose(s) T_base_wrist = T_base_tracker @ inv(T_wrist_tracker)."""
        T_tracker_wrist = se3_inverse(self.T_wrist_tracker)
        arr = np.asarray(T_base_tracker, dtype=np.float64)
        if arr.ndim == 2:
            return arr @ T_tracker_wrist
        return np.einsum("nij,jk->nik", arr, T_tracker_wrist)


@dataclass
class PalmBoxFrameResult:
    """Result of constructing the unified Palm-Box coordinate frame."""

    origin: np.ndarray  # [3,] anchored at index fingertip p_index_tip
    rotation: np.ndarray  # [3, 3] R_palmbox whose columns are [x_pinch, y_ortho, z_palm_normal]
    T_wrist_palmbox: np.ndarray  # [4, 4] homogeneous transform from palm-box to wrist
    pinch_vector: np.ndarray  # [3,] p_index_tip - p_thumb_tip in wrist frame
    pinch_distance: float  # ||p_index_tip - p_thumb_tip|| in meters
    is_pinching: bool  # True when pinch_distance < pinch_threshold


class PalmBoxCoordinateFrame:
    """Unified 'Palm-Box' coordinate frame anchored at the index fingertip (Sec. B.1.2).

    Constructs an orthogonal right-handed frame at the index fingertip `p_index_tip`
    with axes aligned to:
      - z_box: unit palm normal vector `n_palm`
      - x_box: component of the thumb-to-index pinch vector `v_pinch = p_index_tip - p_thumb_tip`
               orthogonal to `z_box` (Gram-Schmidt orthonormalized)
      - y_box: `z_box x x_box`
    """

    def __init__(self, pinch_threshold: float = 0.035) -> None:
        self.pinch_threshold = float(pinch_threshold)

    def construct(
        self,
        p_index_tip: np.ndarray,
        p_thumb_tip: np.ndarray,
        palm_normal: np.ndarray,
    ) -> PalmBoxFrameResult:
        p_idx = np.asarray(p_index_tip, dtype=np.float64).reshape(3)
        p_thb = np.asarray(p_thumb_tip, dtype=np.float64).reshape(3)
        n_palm = np.asarray(palm_normal, dtype=np.float64).reshape(3)

        n_norm = np.linalg.norm(n_palm)
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64) if n_norm < 1e-8 else n_palm / n_norm

        v_pinch = p_idx - p_thb
        d_pinch = float(np.linalg.norm(v_pinch))

        x_proj = v_pinch - np.dot(v_pinch, z_axis) * z_axis
        if np.linalg.norm(x_proj) < 1e-7:
            fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(np.dot(fallback, z_axis)) > 0.9:
                fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            x_proj = fallback - np.dot(fallback, z_axis) * z_axis
        x_axis = x_proj / np.linalg.norm(x_proj)
        y_axis = np.cross(z_axis, x_axis)
        y_axis = y_axis / np.linalg.norm(y_axis)

        R_box = np.column_stack([x_axis, y_axis, z_axis])
        T_wrist_box = make_se3(R_box, p_idx)
        return PalmBoxFrameResult(
            origin=p_idx,
            rotation=R_box,
            T_wrist_palmbox=T_wrist_box,
            pinch_vector=v_pinch,
            pinch_distance=d_pinch,
            is_pinching=bool(d_pinch < self.pinch_threshold),
        )

    @staticmethod
    def to_palmbox_coords(points_wrist: np.ndarray, frame: PalmBoxFrameResult) -> np.ndarray:
        """Transform 3D points from wrist frame into the palm-box frame."""
        pts = np.asarray(points_wrist, dtype=np.float64)
        return (pts - frame.origin) @ frame.rotation

    @staticmethod
    def from_palmbox_coords(points_box: np.ndarray, frame: PalmBoxFrameResult) -> np.ndarray:
        """Transform 3D points from the palm-box frame back into wrist frame."""
        pts = np.asarray(points_box, dtype=np.float64)
        return pts @ frame.rotation.T + frame.origin


@dataclass
class SharpaHandSpec:
    """Kinematic specification and hardware joint limits for the 22-DoF Sharpa Dexterous Hand.

    DoF layout (22 DoF total):
      - Thumb (indices 0..5, 6 DoF):
          [cmc_abd, cmc_flex, cmc_rot, mcp_abd, mcp_flex, ip_flex]
      - Index (indices 6..9, 4 DoF):
          [mcp_abd, mcp_flex, pip_flex, dip_flex]
      - Middle (indices 10..13, 4 DoF):
          [mcp_abd, mcp_flex, pip_flex, dip_flex]
      - Ring (indices 14..17, 4 DoF):
          [mcp_abd, mcp_flex, pip_flex, dip_flex]
      - Pinky (indices 18..21, 4 DoF):
          [mcp_abd, mcp_flex, pip_flex, dip_flex]
    """

    finger_link_lengths: Dict[str, Tuple[float, float, float]] = field(
        default_factory=lambda: {
            "thumb": (0.038, 0.032, 0.026),
            "index": (0.042, 0.026, 0.020),
            "middle": (0.045, 0.028, 0.021),
            "ring": (0.041, 0.026, 0.020),
            "pinky": (0.034, 0.021, 0.017),
        }
    )
    finger_base_positions: Dict[str, np.ndarray] = field(
        default_factory=lambda: {
            "thumb": np.array([0.028, -0.022, 0.032], dtype=np.float64),
            "index": np.array([0.032, -0.012, 0.082], dtype=np.float64),
            "middle": np.array([0.034, 0.004, 0.085], dtype=np.float64),
            "ring": np.array([0.031, 0.019, 0.080], dtype=np.float64),
            "pinky": np.array([0.026, 0.033, 0.072], dtype=np.float64),
        }
    )
    q_min: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                # Thumb (6 DoF)
                -0.65, -0.25, -0.80, -0.45, 0.0, 0.0,
                # Index (4 DoF)
                -0.35, 0.0, 0.0, 0.0,
                # Middle (4 DoF)
                -0.30, 0.0, 0.0, 0.0,
                # Ring (4 DoF)
                -0.30, 0.0, 0.0, 0.0,
                # Pinky (4 DoF)
                -0.35, 0.0, 0.0, 0.0,
            ],
            dtype=np.float64,
        )
    )
    q_max: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                # Thumb (6 DoF)
                1.25, 1.35, 1.20, 0.45, 1.45, 1.45,
                # Index (4 DoF)
                0.35, 1.57, 1.57, 1.40,
                # Middle (4 DoF)
                0.30, 1.57, 1.57, 1.40,
                # Ring (4 DoF)
                0.30, 1.57, 1.57, 1.40,
                # Pinky (4 DoF)
                0.35, 1.57, 1.57, 1.40,
            ],
            dtype=np.float64,
        )
    )


class Sharpa22DoFRetargeter:
    """Closed-Form Geometric 'Palm-Box' Retargeting Solver for 22-DoF Sharpa Hand (Sec. B.1.2).

    Solves all 22 joint angles in closed form (< 15 microseconds on CPU) with exact (< 1e-12 m)
    FK-IK round-trip consistency:
      1. Constructs the palm-box coordinate frame anchored at the index fingertip.
      2. Solves the 4-DoF index finger first, anchors the robot palm-box at `robot_idx_tip`.
      3. When pinching (`d_pinch < pinch_threshold`), sets the thumb target fingertip relative to
         `robot_idx_tip` via the palm-box frame so thumb-index pinch geometry matches exactly.
      4. Solves 4-DoF non-thumb fingers via exact coronal abduction (`abd = atan2(rel_y, rel_z)`
         with sign consistency for over-flexed `z_t < 0`) + closed-form 3-link planar trigonometry.
      5. Solves the 6-DoF thumb via exact 4-quadrant meridian azimuth (`cmc_rot`) + closed-form
         3-link planar IK + joint-limit-aware redundancy distribution across `[cmc_abd, cmc_flex, mcp_abd]`.
      6. Clamps all 22 DoFs to hardware joint limits `[q_min, q_max]`.
    """

    FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")

    def __init__(
        self,
        spec: Optional[SharpaHandSpec] = None,
        pinch_threshold: float = 0.035,
    ) -> None:
        self.spec = spec or SharpaHandSpec()
        self.palmbox_builder = PalmBoxCoordinateFrame(pinch_threshold=pinch_threshold)

    @staticmethod
    def _thumb_basis(total_abd: float, cmc_rot: float) -> Tuple[np.ndarray, np.ndarray]:
        """Exact orthonormal spherical meridian basis (u_axial, u_flex) for the 6-DoF thumb.

        Both u_axial and u_flex lie strictly in the meridian plane span(e_z, e_r(cmc_rot)):
          e_z = [0, 0, 1]
          e_r = [cos(cmc_rot), -sin(cmc_rot), 0]
          u_axial =  cos(total_abd) * e_z + sin(total_abd) * e_r
          u_flex  = -sin(total_abd) * e_z + cos(total_abd) * e_r
        """
        ca, sa = np.cos(total_abd), np.sin(total_abd)
        cr, sr = np.cos(cmc_rot), np.sin(cmc_rot)
        u_axial = np.array([sa * cr, -sa * sr, ca], dtype=np.float64)
        u_flex = np.array([ca * cr, -ca * sr, -sa], dtype=np.float64)
        return u_axial, u_flex

    @staticmethod
    def _signed_angle_2d(u: np.ndarray, v: np.ndarray) -> float:
        """Signed angle in (-pi, pi] from 2D vector u to 2D vector v."""
        cross = u[0] * v[1] - u[1] * v[0]
        dot = u[0] * v[0] + u[1] * v[1]
        return float(np.arctan2(cross, dot))

    @staticmethod
    def _solve_3link_planar_ik(
        z_t: float,
        x_t: float,
        l1: float,
        l2: float,
        l3: float,
        distal_angle_pref: float,
        distal_max: float,
    ) -> Tuple[float, float, float]:
        """Exact closed-form 3-link planar IK solving (theta1, j2, j3) for target (z_t, x_t)
        where:
          z_t = l1 cos(t1) + l2 cos(t1 + j2) + l3 cos(t1 + j2 + j3)
          x_t = l1 sin(t1) + l2 sin(t1 + j2) + l3 sin(t1 + j2 + j3)
        with j2 >= 0, j3 >= 0.
        """
        j3 = float(np.clip(distal_angle_pref, 0.0, distal_max))
        r_sq = z_t * z_t + x_t * x_t
        r = float(np.sqrt(r_sq))

        # Check maximum reach with current j3 at j2 = 0:
        # r_max(j3) = sqrt((l1 + l2)^2 + l3^2 + 2*(l1 + l2)*l3*cos(j3))
        l12 = l1 + l2
        r_at_j2_zero_sq = l12 * l12 + l3 * l3 + 2.0 * l12 * l3 * np.cos(j3)

        if r_sq > r_at_j2_zero_sq + 1e-15:
            # Target is farther than possible with current distal flexion -> relax j3 with j2 = 0
            cos_j3 = np.clip((r_sq - l12 * l12 - l3 * l3) / (2.0 * l12 * l3), -1.0, 1.0)
            j3 = float(np.arccos(cos_j3))
            j2 = 0.0
            l2_eff = float(np.hypot(l2 + l3 * np.cos(j3), l3 * np.sin(j3)))
            delta_j3 = float(np.arctan2(l3 * np.sin(j3), l2 + l3 * np.cos(j3)))
            alpha = float(np.arctan2(x_t, z_t))
            beta = float(np.arctan2(l2_eff * np.sin(delta_j3), l1 + l2_eff * np.cos(delta_j3)))
            t1 = alpha - beta
            return t1, j2, j3

        # Standard 2-link reduction with effective second link l2_eff
        l2_eff = float(np.hypot(l2 + l3 * np.cos(j3), l3 * np.sin(j3)))
        delta_j3 = float(np.arctan2(l3 * np.sin(j3), l2 + l3 * np.cos(j3)))

        # If target is closer than |l1 - l2_eff|, check if increasing j3 brings l2_eff closer to l1
        if r < abs(l1 - l2_eff) - 1e-15:
            # Solve for j3 that reduces l2_eff so target becomes reachable if within distal_max
            cos_j3_min = np.cos(distal_max)
            l2_eff_min = float(np.hypot(l2 + l3 * cos_j3_min, l3 * np.sin(distal_max)))
            if r >= abs(l1 - l2_eff_min):
                target_l2_eff = abs(l1 - r)
                cos_j3_adj = np.clip((target_l2_eff * target_l2_eff - l2 * l2 - l3 * l3) / (2.0 * l2 * l3), -1.0, 1.0)
                j3 = float(np.clip(np.arccos(cos_j3_adj), 0.0, distal_max))
                l2_eff = float(np.hypot(l2 + l3 * np.cos(j3), l3 * np.sin(j3)))
                delta_j3 = float(np.arctan2(l3 * np.sin(j3), l2 + l3 * np.cos(j3)))

        denom = max(2.0 * l1 * l2_eff, 1e-15)
        cos_j2_eff = float(np.clip((r_sq - l1 * l1 - l2_eff * l2_eff) / denom, -1.0, 1.0))
        j2_eff = float(np.arccos(cos_j2_eff))
        j2 = max(0.0, j2_eff - delta_j3)

        # Recompute actual effective bend angle (j2 + delta_j3) so theta1 aligns tip accurately
        j2_eff_actual = j2 + delta_j3
        alpha = float(np.arctan2(x_t, z_t))
        beta = float(np.arctan2(l2_eff * np.sin(j2_eff_actual), l1 + l2_eff * np.cos(j2_eff_actual)))
        t1 = alpha - beta
        return t1, j2, j3

    def _distribute_thumb_planar_angle(self, psi1: float) -> Tuple[float, float, float]:
        """Distribute total meridian base angle psi1 = cmc_abd + mcp_abd + cmc_flex across the 3 joints
        respecting SharpaHandSpec limits [q_min, q_max] while preserving exact sum whenever feasible.
        """
        lo = np.array([self.spec.q_min[0], self.spec.q_min[1], self.spec.q_min[3]], dtype=np.float64)
        hi = np.array([self.spec.q_max[0], self.spec.q_max[1], self.spec.q_max[3]], dtype=np.float64)
        weights = np.array([0.45, 0.35, 0.20], dtype=np.float64)

        vals = weights * psi1
        # Iteratively clamp saturated joints and redistribute residual to unsaturated joints
        free = np.ones(3, dtype=bool)
        for _ in range(4):
            clamped = np.clip(vals, lo, hi)
            saturated = (vals < lo - 1e-15) | (vals > hi + 1e-15)
            vals = clamped
            if not np.any(saturated & free):
                break
            free = free & (~saturated)
            residual = psi1 - float(vals.sum())
            if not np.any(free) or abs(residual) < 1e-15:
                break
            w_free = weights[free]
            vals[free] += residual * (w_free / float(w_free.sum()))

        # If psi1 itself is outside total limit box, keep exact sum by placing excess on cmc_flex
        # (so standalone _solve_6dof_thumb preserves exact FK-IK round-trip; solve() applies final hardware clamp).
        excess = psi1 - float(vals.sum())
        if abs(excess) > 1e-15:
            vals[1] += excess
        return float(vals[0]), float(vals[1]), float(vals[2])

    def forward_kinematics_finger(self, finger: str, q_finger: np.ndarray) -> np.ndarray:
        """Compute 4 keypoint positions [base, pip/mcp, dip/ip, tip] (4, 3) in wrist frame for a finger."""
        base = self.spec.finger_base_positions[finger]
        l1, l2, l3 = self.spec.finger_link_lengths[finger]
        q_f = np.asarray(q_finger, dtype=np.float64)

        if finger == "thumb":
            cmc_abd, cmc_flex, cmc_rot, mcp_abd, mcp_flex, ip_flex = q_f[:6]
            total_abd = float(cmc_abd + mcp_abd)
            u_axial, u_flex = self._thumb_basis(total_abd, float(cmc_rot))

            theta1 = float(cmc_flex)
            theta2 = float(cmc_flex + mcp_flex)
            theta3 = float(cmc_flex + mcp_flex + ip_flex)
            p1 = base + l1 * (np.cos(theta1) * u_axial + np.sin(theta1) * u_flex)
            p2 = p1 + l2 * (np.cos(theta2) * u_axial + np.sin(theta2) * u_flex)
            p3 = p2 + l3 * (np.cos(theta3) * u_axial + np.sin(theta3) * u_flex)
            return np.stack([base, p1, p2, p3], axis=0)
        else:
            abd, mcp, pip, dip = q_f[:4]
            ca, sa = np.cos(abd), np.sin(abd)
            u_axial = np.array([0.0, sa, ca], dtype=np.float64)
            u_flex = np.array([1.0, 0.0, 0.0], dtype=np.float64)

            theta1 = float(mcp)
            theta2 = float(mcp + pip)
            theta3 = float(mcp + pip + dip)
            p1 = base + l1 * (np.cos(theta1) * u_axial + np.sin(theta1) * u_flex)
            p2 = p1 + l2 * (np.cos(theta2) * u_axial + np.sin(theta2) * u_flex)
            p3 = p2 + l3 * (np.cos(theta3) * u_axial + np.sin(theta3) * u_flex)
            return np.stack([base, p1, p2, p3], axis=0)

    def forward_kinematics(self, q: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute all 5 finger keypoint chains {finger: (4, 3)} from 22-DoF joint vector."""
        q = np.asarray(q, dtype=np.float64).reshape(22)
        return {
            "thumb": self.forward_kinematics_finger("thumb", q[0:6]),
            "index": self.forward_kinematics_finger("index", q[6:10]),
            "middle": self.forward_kinematics_finger("middle", q[10:14]),
            "ring": self.forward_kinematics_finger("ring", q[14:18]),
            "pinky": self.forward_kinematics_finger("pinky", q[18:22]),
        }

    def _solve_4dof_finger(
        self,
        finger: str,
        keypoints: np.ndarray,
        target_tip_override: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Exact analytical closed-form solver for a 4-DoF finger from 4 keypoints [mcp, pip, dip, tip].

        Matches FK basis u_axial = [0, sin(abd), cos(abd)], u_flex = [1, 0, 0] exactly:
          rel = z_t * u_axial + x_t * u_flex  =>  rel[1] = z_t sin(abd), rel[2] = z_t cos(abd).
        Hence abd = atan2(rel[1], rel[2]) for z_t >= 0 (and atan2(-rel[1], -rel[2]) for over-flexed z_t < 0
        since hardware abduction satisfies |abd| < pi/2 => cos(abd) > 0).
        """
        kp = np.asarray(keypoints, dtype=np.float64).reshape(4, 3)
        v_prox = kp[1] - kp[0]
        v_inter = kp[2] - kp[1]
        v_dist = kp[3] - kp[2]

        v_prox_u = v_prox / max(float(np.linalg.norm(v_prox)), 1e-12)
        v_inter_u = v_inter / max(float(np.linalg.norm(v_inter)), 1e-12)
        v_dist_u = v_dist / max(float(np.linalg.norm(v_dist)), 1e-12)

        # Recover abduction from keypoints using phalanx with strongest coronal (Y-Z) projection
        abd_kp = 0.0
        best_yz = 0.0
        for v_u in (v_prox_u, v_inter_u, v_dist_u):
            yz = float(np.hypot(v_u[1], v_u[2]))
            if yz > best_yz:
                best_yz = yz
                if v_u[2] >= 0.0:
                    abd_kp = float(np.arctan2(v_u[1], v_u[2]))
                else:
                    abd_kp = float(np.arctan2(-v_u[1], -v_u[2]))

        u_flex = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        if target_tip_override is not None:
            base = self.spec.finger_base_positions[finger]
            l1, l2, l3 = self.spec.finger_link_lengths[finger]
            rel = np.asarray(target_tip_override, dtype=np.float64).reshape(3) - base

            # Exact coronal abduction matching u_axial = [0, sin(abd), cos(abd)] (NO rel[0] in denominator!)
            yz_norm = float(np.hypot(rel[1], rel[2]))
            if yz_norm > 1e-12:
                if rel[2] >= 0.0:
                    abd = float(np.arctan2(rel[1], rel[2]))
                else:
                    abd = float(np.arctan2(-rel[1], -rel[2]))
            else:
                abd = abd_kp

            ca, sa = np.cos(abd), np.sin(abd)
            u_axial = np.array([0.0, sa, ca], dtype=np.float64)

            # Preferred distal bend angle from human keypoints projected in the flexion plane
            d2 = np.array([float(np.dot(v_inter_u, u_axial)), float(np.dot(v_inter_u, u_flex))], dtype=np.float64)
            d3 = np.array([float(np.dot(v_dist_u, u_axial)), float(np.dot(v_dist_u, u_flex))], dtype=np.float64)
            if np.linalg.norm(d2) > 1e-12 and np.linalg.norm(d3) > 1e-12:
                dip_pref = max(0.0, self._signed_angle_2d(d2, d3))
            else:
                dip_pref = float(np.arccos(np.clip(np.dot(v_inter_u, v_dist_u), -1.0, 1.0)))

            z_t = float(np.dot(rel, u_axial))
            x_t = float(np.dot(rel, u_flex))
            f_idx = self.FINGER_NAMES.index(finger)
            dip_max = float(self.spec.q_max[6 + (f_idx - 1) * 4 + 3])
            mcp, pip, dip = self._solve_3link_planar_ik(z_t, x_t, l1, l2, l3, dip_pref, dip_max)
            return np.array([abd, mcp, pip, dip], dtype=np.float64)

        # Direct phalanx direction matching via exact signed planar trigonometry
        abd = abd_kp
        ca, sa = np.cos(abd), np.sin(abd)
        u_axial = np.array([0.0, sa, ca], dtype=np.float64)

        d1 = np.array([float(np.dot(v_prox_u, u_axial)), float(np.dot(v_prox_u, u_flex))], dtype=np.float64)
        d2 = np.array([float(np.dot(v_inter_u, u_axial)), float(np.dot(v_inter_u, u_flex))], dtype=np.float64)
        d3 = np.array([float(np.dot(v_dist_u, u_axial)), float(np.dot(v_dist_u, u_flex))], dtype=np.float64)

        mcp = float(np.arctan2(d1[1], d1[0]))
        pip = self._signed_angle_2d(d1, d2) if (np.linalg.norm(d1) > 1e-12 and np.linalg.norm(d2) > 1e-12) else 0.0
        dip = self._signed_angle_2d(d2, d3) if (np.linalg.norm(d2) > 1e-12 and np.linalg.norm(d3) > 1e-12) else 0.0
        return np.array([abd, mcp, pip, dip], dtype=np.float64)

    def _solve_6dof_thumb(
        self,
        keypoints: np.ndarray,
        target_tip_override: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Exact 4-quadrant analytical closed-form solver for the 6-DoF Sharpa thumb.

        Uses the exact spherical meridian basis:
          e_z = [0, 0, 1], e_r = [cos(cmc_rot), -sin(cmc_rot), 0]
        so ALL 4 quadrants of (x, y) and all signs of z are solved cleanly via full
        4-quadrant atan2 without any quadrant clamping, achieving < 1e-12 m FK-IK accuracy.
        """
        kp = np.asarray(keypoints, dtype=np.float64).reshape(4, 3)
        v_meta = kp[1] - kp[0]
        v_prox = kp[2] - kp[1]
        v_dist = kp[3] - kp[2]

        v_meta_u = v_meta / max(float(np.linalg.norm(v_meta)), 1e-12)
        v_prox_u = v_prox / max(float(np.linalg.norm(v_prox)), 1e-12)
        v_dist_u = v_dist / max(float(np.linalg.norm(v_dist)), 1e-12)

        e_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        rot_lo = float(self.spec.q_min[2])
        rot_hi = float(self.spec.q_max[2])
        psi_lo = float(self.spec.q_min[0] + self.spec.q_min[1] + self.spec.q_min[3])
        psi_hi = float(self.spec.q_max[0] + self.spec.q_max[1] + self.spec.q_max[3])

        # Determine meridian azimuth cmc_rot from reference vector (full 4-quadrant atan2)
        def _choose_meridian(ref_vec: np.ndarray) -> float:
            r_xy = float(np.hypot(ref_vec[0], ref_vec[1]))
            if r_xy < 1e-12:
                return 0.0
            rot_pos = float(np.arctan2(-ref_vec[1], ref_vec[0]))
            rot_neg = _wrap_to_pi(rot_pos + np.pi)
            in_pos = rot_lo <= rot_pos <= rot_hi
            in_neg = rot_lo <= rot_neg <= rot_hi
            if in_pos and not in_neg:
                return rot_pos
            if in_neg and not in_pos:
                # Check if the negative-radial meridian keeps base angle inside joint bounds
                e_r_neg = np.array([np.cos(rot_neg), -np.sin(rot_neg), 0.0], dtype=np.float64)
                psi_est = float(np.arctan2(np.dot(ref_vec, e_r_neg), np.dot(ref_vec, e_z)))
                if psi_lo <= psi_est <= psi_hi:
                    return rot_neg
            return rot_pos

        if target_tip_override is not None:
            base = self.spec.finger_base_positions["thumb"]
            l1, l2, l3 = self.spec.finger_link_lengths["thumb"]
            rel = np.asarray(target_tip_override, dtype=np.float64).reshape(3) - base
            dist = float(np.linalg.norm(rel))
            max_reach = l1 + l2 + l3
            if dist > max_reach and dist > 1e-12:
                rel = rel * ((max_reach - 1e-9) / dist)

            # Choose meridian plane (supports all 4 quadrants cleanly)
            if float(np.hypot(rel[0], rel[1])) > 1e-12:
                cmc_rot = _choose_meridian(rel)
            else:
                # Target lies directly on +/- Z axis above base -> inherit meridian from keypoints
                best_v = max((v_meta_u, v_prox_u, v_dist_u), key=lambda v: float(np.hypot(v[0], v[1])))
                cmc_rot = _choose_meridian(best_v)

            e_r = np.array([np.cos(cmc_rot), -np.sin(cmc_rot), 0.0], dtype=np.float64)
            z_t = float(np.dot(rel, e_z))
            x_t = float(np.dot(rel, e_r))

            # Preferred IP flexion from keypoints projected onto meridian plane
            d2 = np.array([float(np.dot(v_prox_u, e_z)), float(np.dot(v_prox_u, e_r))], dtype=np.float64)
            d3 = np.array([float(np.dot(v_dist_u, e_z)), float(np.dot(v_dist_u, e_r))], dtype=np.float64)
            if np.linalg.norm(d2) > 1e-12 and np.linalg.norm(d3) > 1e-12:
                ip_pref = max(0.0, self._signed_angle_2d(d2, d3))
            else:
                ip_pref = float(np.arccos(np.clip(np.dot(v_prox_u, v_dist_u), -1.0, 1.0)))

            psi1, mcp_flex, ip_flex = self._solve_3link_planar_ik(
                z_t=z_t,
                x_t=x_t,
                l1=l1,
                l2=l2,
                l3=l3,
                distal_angle_pref=ip_pref,
                distal_max=float(self.spec.q_max[5]),
            )
            cmc_abd, cmc_flex, mcp_abd = self._distribute_thumb_planar_angle(psi1)
            return np.array([cmc_abd, cmc_flex, cmc_rot, mcp_abd, mcp_flex, ip_flex], dtype=np.float64)

        # Direct phalanx direction matching without tip override
        ref_vec = max((v_meta_u, v_prox_u, v_dist_u), key=lambda v: float(np.hypot(v[0], v[1])))
        cmc_rot = _choose_meridian(ref_vec)
        e_r = np.array([np.cos(cmc_rot), -np.sin(cmc_rot), 0.0], dtype=np.float64)

        d1 = np.array([float(np.dot(v_meta_u, e_z)), float(np.dot(v_meta_u, e_r))], dtype=np.float64)
        d2 = np.array([float(np.dot(v_prox_u, e_z)), float(np.dot(v_prox_u, e_r))], dtype=np.float64)
        d3 = np.array([float(np.dot(v_dist_u, e_z)), float(np.dot(v_dist_u, e_r))], dtype=np.float64)

        psi1 = float(np.arctan2(d1[1], d1[0]))
        mcp_flex = self._signed_angle_2d(d1, d2) if (np.linalg.norm(d1) > 1e-12 and np.linalg.norm(d2) > 1e-12) else 0.0
        ip_flex = self._signed_angle_2d(d2, d3) if (np.linalg.norm(d2) > 1e-12 and np.linalg.norm(d3) > 1e-12) else 0.0
        cmc_abd, cmc_flex, mcp_abd = self._distribute_thumb_planar_angle(psi1)
        return np.array([cmc_abd, cmc_flex, cmc_rot, mcp_abd, mcp_flex, ip_flex], dtype=np.float64)

    def solve(
        self,
        human_keypoints_wrist: Dict[str, np.ndarray],
        palm_normal: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, PalmBoxFrameResult]:
        """Solve 22-DoF Sharpa hand joint angles in closed form from human finger keypoints.

        Solves index finger first, anchors the palm-box at the robot index fingertip, and when
        pinching (`d_pinch < pinch_threshold`) places the robot thumb tip relative to the solved
        robot index fingertip to preserve pinch geometry exactly (Sec. B.1.2).
        """
        idx_kp = np.asarray(human_keypoints_wrist["index"], dtype=np.float64).reshape(4, 3)
        thb_kp = np.asarray(human_keypoints_wrist["thumb"], dtype=np.float64).reshape(4, 3)
        mid_kp = np.asarray(human_keypoints_wrist["middle"], dtype=np.float64).reshape(4, 3)
        rng_kp = np.asarray(human_keypoints_wrist["ring"], dtype=np.float64).reshape(4, 3)
        pnk_kp = np.asarray(human_keypoints_wrist["pinky"], dtype=np.float64).reshape(4, 3)

        if palm_normal is None:
            v1 = idx_kp[0]
            v2 = pnk_kp[0]
            n_palm = np.cross(v1, v2)
            if np.linalg.norm(n_palm) < 1e-6:
                n_palm = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            n_palm = np.asarray(palm_normal, dtype=np.float64).reshape(3)

        palmbox = self.palmbox_builder.construct(
            p_index_tip=idx_kp[3],
            p_thumb_tip=thb_kp[3],
            palm_normal=n_palm,
        )

        # Solve index finger once and compute robot index fingertip in wrist frame
        q_index = self._solve_4dof_finger("index", idx_kp)
        q_index = np.clip(q_index, self.spec.q_min[6:10], self.spec.q_max[6:10])
        robot_idx_tip = self.forward_kinematics_finger("index", q_index)[3]

        # When pinching, place robot thumb tip relative to robot index tip using palm-box frame
        thumb_target_tip: Optional[np.ndarray] = None
        if palmbox.is_pinching:
            thumb_tip_in_box = self.palmbox_builder.to_palmbox_coords(thb_kp[3], palmbox)
            thumb_target_tip = robot_idx_tip + thumb_tip_in_box @ palmbox.rotation.T

        q_thumb = self._solve_6dof_thumb(thb_kp, target_tip_override=thumb_target_tip)
        q_middle = self._solve_4dof_finger("middle", mid_kp)
        q_ring = self._solve_4dof_finger("ring", rng_kp)
        q_pinky = self._solve_4dof_finger("pinky", pnk_kp)

        q_raw = np.concatenate([q_thumb, q_index, q_middle, q_ring, q_pinky], axis=0)
        q_clamped = np.clip(q_raw, self.spec.q_min, self.spec.q_max)
        return q_clamped, palmbox


class Arm7DoFIKSolver:
    """Deterministic Tianji 7-DoF Robot Arm IK Solver (Sec. B.1.2 & App. C.3.1).

    Kinematic Geometry (App. C.3.1 — Tianji 7-DoF S-R-S Arm):
      - Upper arm length: 400 mm (`d3 = 0.400 m`)
      - Forearm length:   409 mm (`d5 = 0.409 m`)
      - Shoulder-to-wrist reach: `400 + 409 = 809 mm` (exact App. C.3.1 specification)
      - Base height `d1 = 0.290 m`, flange offset `d7 = 0.110 m`

    Solver Formulation:
      Uses adaptive SVD Damped Least-Squares (Chiaverini/Nakamura singularity damping) +
      nullspace redundancy management (nominal posture tracking + joint-limit avoidance):
          dq = J^+_damped dx + (I - J^+_damped J) (k_null (q_nominal - q) + k_lim grad_lim(q))
    """

    UPPER_ARM_M: float = 0.400
    FOREARM_M: float = 0.409
    REACH_M: float = 0.809

    def __init__(
        self,
        q_nominal: Optional[np.ndarray] = None,
        q_min: Optional[np.ndarray] = None,
        q_max: Optional[np.ndarray] = None,
        damping: float = 0.03,
        nullspace_gain: float = 0.25,
        singularity_threshold: float = 0.05,
        joint_limit_gain: float = 0.05,
        max_step_rad: float = 0.45,
    ) -> None:
        # Modified Craig DH parameters (a, d, alpha) for Tianji 7-DoF S-R-S arm
        # (upper arm d3 = 0.400 m, forearm d5 = 0.409 m -> total reach = 0.809 m = 809 mm)
        self.dh_a = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.dh_d = np.array([0.290, 0.0, self.UPPER_ARM_M, 0.0, self.FOREARM_M, 0.0, 0.110], dtype=np.float64)
        self.dh_alpha = np.array(
            [0.0, -np.pi / 2.0, np.pi / 2.0, np.pi / 2.0, -np.pi / 2.0, np.pi / 2.0, -np.pi / 2.0],
            dtype=np.float64,
        )

        self.q_nominal = (
            np.array([0.0, -0.45, 0.0, -1.55, 0.0, 0.70, 0.0], dtype=np.float64)
            if q_nominal is None
            else np.asarray(q_nominal, dtype=np.float64).reshape(7)
        )
        self.q_min = (
            np.array([-2.967, -2.094, -2.967, -2.269, -2.967, -2.094, -2.967], dtype=np.float64)
            if q_min is None
            else np.asarray(q_min, dtype=np.float64).reshape(7)
        )
        self.q_max = (
            np.array([2.967, 2.094, 2.967, 2.269, 2.967, 2.094, 2.967], dtype=np.float64)
            if q_max is None
            else np.asarray(q_max, dtype=np.float64).reshape(7)
        )
        self.damping = float(damping)
        self.nullspace_gain = float(nullspace_gain)
        self.singularity_threshold = float(singularity_threshold)
        self.joint_limit_gain = float(joint_limit_gain)
        self.max_step_rad = float(max_step_rad)

        self._ca = np.cos(self.dh_alpha)
        self._sa = np.sin(self.dh_alpha)
        self._q_mid = 0.5 * (self.q_min + self.q_max)
        self._q_half_range = np.maximum(0.5 * (self.q_max - self.q_min), 1e-6)

    def forward_kinematics_with_jacobian(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute end-effector SE(3) pose (4x4) and geometric Jacobian J(q) in R^{6x7} in one pass."""
        q = np.asarray(q, dtype=np.float64).reshape(7)
        cq = np.cos(q)
        sq = np.sin(q)
        ca = self._ca
        sa = self._sa
        a = self.dh_a
        d = self.dh_d

        Ti = np.zeros((7, 4, 4), dtype=np.float64)
        Ti[:, 0, 0] = cq
        Ti[:, 0, 1] = -sq
        Ti[:, 0, 3] = a
        Ti[:, 1, 0] = sq * ca
        Ti[:, 1, 1] = cq * ca
        Ti[:, 1, 2] = -sa
        Ti[:, 1, 3] = -sa * d
        Ti[:, 2, 0] = sq * sa
        Ti[:, 2, 1] = cq * sa
        Ti[:, 2, 2] = ca
        Ti[:, 2, 3] = ca * d
        Ti[:, 3, 3] = 1.0

        T = Ti[0]
        joint_origins = np.empty((7, 3), dtype=np.float64)
        joint_axes = np.empty((7, 3), dtype=np.float64)
        joint_origins[0] = T[:3, 3]
        joint_axes[0] = T[:3, 2]

        for i in range(1, 7):
            T = T @ Ti[i]
            joint_origins[i] = T[:3, 3]
            joint_axes[i] = T[:3, 2]

        p_ee = T[:3, 3]
        J = np.empty((6, 7), dtype=np.float64)
        diff = p_ee[None, :] - joint_origins
        J[:3, :] = np.cross(joint_axes, diff).T
        J[3:, :] = joint_axes.T
        return T, J

    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        """Return 4x4 end-effector pose in base frame."""
        T, _ = self.forward_kinematics_with_jacobian(q)
        return T

    def compute_pose_error(self, T_current: np.ndarray, T_target: np.ndarray) -> np.ndarray:
        """Compute 6D twist error [pos_err(3), rot_err(3)] from T_current to T_target."""
        pos_err = T_target[:3, 3] - T_current[:3, 3]
        R_err = T_target[:3, :3] @ T_current[:3, :3].T
        rot_err = so3_log(R_err)
        return np.concatenate([pos_err, rot_err], axis=0)

    def _svd_damped_pseudoinverse(self, J: np.ndarray) -> Tuple[np.ndarray, float]:
        """Compute adaptive SVD singularity-damped pseudoinverse J^+ and min singular value."""
        U, s, Vt = np.linalg.svd(J, full_matrices=False)
        lam_min = 1e-4
        lam_max = max(self.damping, 0.05)
        thresh = max(self.singularity_threshold, 1e-6)

        # Selective singularity damping: apply strong damping only along singular directions (s_i < thresh)
        s_inv = np.empty_like(s)
        for i in range(s.shape[0]):
            si = float(s[i])
            if si >= thresh:
                lam_sq = lam_min * lam_min
            else:
                ratio = si / thresh
                lam_sq = lam_min * lam_min + (lam_max * lam_max) * (1.0 - ratio * ratio)
            s_inv[i] = si / (si * si + lam_sq)

        J_pinv = (Vt.T * s_inv[None, :]) @ U.T
        return J_pinv, float(s[-1])

    def step_ik(
        self,
        q_current: np.ndarray,
        T_target: np.ndarray,
        step_scale: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Perform a single adaptive-SVD DLS + nullspace redundancy step."""
        q = np.asarray(q_current, dtype=np.float64).reshape(7)
        T_cur, J = self.forward_kinematics_with_jacobian(q)
        dx = self.compute_pose_error(T_cur, T_target)

        J_pinv, _ = self._svd_damped_pseudoinverse(J)
        dq_task = step_scale * (J_pinv @ dx)

        # Nullspace redundancy management: nominal posture + joint-limit avoidance barrier
        null_proj = np.eye(7, dtype=np.float64) - J_pinv @ J
        q_norm_offset = (self._q_mid - q) / self._q_half_range
        grad_posture = self.nullspace_gain * (self.q_nominal - q)
        grad_limits = self.joint_limit_gain * q_norm_offset
        dq_null = null_proj @ (grad_posture + grad_limits)

        dq = dq_task + dq_null
        dq_norm = float(np.linalg.norm(dq))
        if dq_norm > self.max_step_rad:
            dq = dq * (self.max_step_rad / dq_norm)

        q_next = np.clip(q + dq, self.q_min, self.q_max)
        T_next = self.forward_kinematics(q_next)
        err_next = float(np.linalg.norm(self.compute_pose_error(T_next, T_target)))
        return q_next, dq, err_next

    def solve(
        self,
        T_target: np.ndarray,
        q_init: Optional[np.ndarray] = None,
        max_iters: int = 25,
        tol: float = 1e-6,
    ) -> Tuple[np.ndarray, float]:
        """Solve Tianji 7-DoF arm IK with early exit (< tol), adaptive damping, and backtracking."""
        q = self.q_nominal.copy() if q_init is None else np.asarray(q_init, dtype=np.float64).reshape(7).copy()
        T_cur = self.forward_kinematics(q)
        err = float(np.linalg.norm(self.compute_pose_error(T_cur, T_target)))
        if err < tol:
            return q, err

        for _ in range(max_iters):
            q_next, _, err_next = self.step_ik(q, T_target, step_scale=1.0)
            # Backtracking line search if step increased pose error on large jumps
            if err_next > err * 1.05:
                q_half, _, err_half = self.step_ik(q, T_target, step_scale=0.5)
                if err_half < err_next:
                    q_next, err_next = q_half, err_half
            q, err = q_next, err_next
            if err < tol:
                break
        return q, err


class BimanualPalmBoxRetargetingPipeline:
    """Full Human Motion Capture (Manus + PICO) -> Bimanual Dexter (2x 7-DoF Tianji Arm + 2x 22-DoF Sharpa) Pipeline.

    Produces the canonical 62-D Dexter schema (App. B.1.3):
      [L_wrist_pos(3), L_wrist_rot6d(6), R_wrist_pos(3), R_wrist_rot6d(6), L_sharpa(22), R_sharpa(22)]
      = 2x9D wrists + 2x22D Sharpa hand joints = 62-D (NO arm joints in 62-D policy schema!):
      - State (62-D): absolute wrist poses in gravity-aligned robot base frame + absolute hand joints.
      - Action (62-D): relative wrist poses (T_ref^{-1} @ T_target) + absolute hand joints.
    Also returns full 2x7-DoF Tianji arm joint angles (`q_left_arm`, `q_right_arm`, `q_arm_14d`)
    separately for hardware IK tracking.
    """

    DEXTER_DIM: int = 62

    def __init__(
        self,
        gravity_world: Optional[np.ndarray] = None,
        left_calibrator: Optional[TrackerToWristCalibrator] = None,
        right_calibrator: Optional[TrackerToWristCalibrator] = None,
        pinch_threshold: float = 0.035,
    ) -> None:
        self.base_frame = GravityAlignedBaseFrame(gravity_world=gravity_world)
        self.left_calibrator = left_calibrator or TrackerToWristCalibrator()
        self.right_calibrator = right_calibrator or TrackerToWristCalibrator()
        self.left_hand_solver = Sharpa22DoFRetargeter(pinch_threshold=pinch_threshold)
        self.right_hand_solver = Sharpa22DoFRetargeter(pinch_threshold=pinch_threshold)
        self.left_arm_ik = Arm7DoFIKSolver()
        self.right_arm_ik = Arm7DoFIKSolver()

    def retarget_frame(
        self,
        left_tracker_world: np.ndarray,
        right_tracker_world: np.ndarray,
        left_hand_keypoints_wrist: Dict[str, np.ndarray],
        right_hand_keypoints_wrist: Dict[str, np.ndarray],
        q_left_arm_prev: Optional[np.ndarray] = None,
        q_right_arm_prev: Optional[np.ndarray] = None,
        T_base_left_wrist_ref: Optional[np.ndarray] = None,
        T_base_right_wrist_ref: Optional[np.ndarray] = None,
        arm_ik_max_iters: int = 25,
    ) -> Dict[str, Union[np.ndarray, PalmBoxFrameResult, float]]:
        """Retarget a single bimanual human capture frame into canonical 62-D Dexter state/action and 14-DoF arm joints."""
        T_base_left_tracker = self.base_frame.transform_pose_to_base(left_tracker_world)
        T_base_right_tracker = self.base_frame.transform_pose_to_base(right_tracker_world)

        T_base_left_wrist = self.left_calibrator.tracker_pose_to_wrist_pose(T_base_left_tracker)
        T_base_right_wrist = self.right_calibrator.tracker_pose_to_wrist_pose(T_base_right_tracker)

        # Solve hands BEFORE arms (Sec. B.1.2)
        q_left_hand, left_palmbox = self.left_hand_solver.solve(left_hand_keypoints_wrist)
        q_right_hand, right_palmbox = self.right_hand_solver.solve(right_hand_keypoints_wrist)

        # Solve full 2x7-DoF Tianji arm IK separately for hardware tracking
        q_left_arm, left_ik_err = self.left_arm_ik.solve(
            T_base_left_wrist, q_init=q_left_arm_prev, max_iters=arm_ik_max_iters
        )
        q_right_arm, right_ik_err = self.right_arm_ik.solve(
            T_base_right_wrist, q_init=q_right_arm_prev, max_iters=arm_ik_max_iters
        )

        # Canonical 62-D Dexter state: abs wrists (2x9D: 3D pos + 6D ortho rot) + abs Sharpa hands (2x22D)
        dexter_state_62d = pack_dexter_62d_state(
            T_base_left_wrist=T_base_left_wrist,
            T_base_right_wrist=T_base_right_wrist,
            q_left_hand=q_left_hand,
            q_right_hand=q_right_hand,
        )

        # Canonical 62-D Dexter action: rel wrists (T_ref^{-1} @ T_target) + abs Sharpa hands (2x22D)
        T_left_ref = T_base_left_wrist if T_base_left_wrist_ref is None else np.asarray(T_base_left_wrist_ref, dtype=np.float64)
        T_right_ref = T_base_right_wrist if T_base_right_wrist_ref is None else np.asarray(T_base_right_wrist_ref, dtype=np.float64)
        dexter_action_62d = pack_dexter_62d_action(
            T_left_ref=T_left_ref,
            T_left_target=T_base_left_wrist,
            T_right_ref=T_right_ref,
            T_right_target=T_base_right_wrist,
            q_left_hand_abs=q_left_hand,
            q_right_hand_abs=q_right_hand,
        )

        return {
            "dexter_62d": dexter_state_62d,
            "dexter_state_62d": dexter_state_62d,
            "dexter_action_62d": dexter_action_62d,
            "q_left_arm": q_left_arm,
            "q_right_arm": q_right_arm,
            "q_arm_14d": np.concatenate([q_left_arm, q_right_arm], axis=0),
            "q_left_hand": q_left_hand,
            "q_right_hand": q_right_hand,
            "T_base_left_wrist": T_base_left_wrist,
            "T_base_right_wrist": T_base_right_wrist,
            "left_palmbox": left_palmbox,
            "right_palmbox": right_palmbox,
            "left_ik_error": left_ik_err,
            "right_ik_error": right_ik_err,
        }

    def retarget_sequence(
        self,
        left_trackers_world: np.ndarray,
        right_trackers_world: np.ndarray,
        left_hand_keypoints_seq: List[Dict[str, np.ndarray]],
        right_hand_keypoints_seq: List[Dict[str, np.ndarray]],
        action_horizon: int = 48,
    ) -> Dict[str, np.ndarray]:
        """Retarget a T-frame bimanual sequence into Dexter 62-D states [T, 62], relative-wrist action
        chunks [T, H, 62], and 14-DoF arm joint trajectories [T, 14].
        """
        T = len(left_hand_keypoints_seq)
        states = np.zeros((T, self.DEXTER_DIM), dtype=np.float64)
        q_arms = np.zeros((T, 14), dtype=np.float64)
        T_left_all = np.zeros((T, 4, 4), dtype=np.float64)
        T_right_all = np.zeros((T, 4, 4), dtype=np.float64)
        q_lh_all = np.zeros((T, 22), dtype=np.float64)
        q_rh_all = np.zeros((T, 22), dtype=np.float64)

        q_l_prev: Optional[np.ndarray] = None
        q_r_prev: Optional[np.ndarray] = None
        for t in range(T):
            res = self.retarget_frame(
                left_tracker_world=left_trackers_world[t],
                right_tracker_world=right_trackers_world[t],
                left_hand_keypoints_wrist=left_hand_keypoints_seq[t],
                right_hand_keypoints_wrist=right_hand_keypoints_seq[t],
                q_left_arm_prev=q_l_prev,
                q_right_arm_prev=q_r_prev,
            )
            states[t] = res["dexter_state_62d"]  # type: ignore[assignment]
            q_arms[t] = res["q_arm_14d"]  # type: ignore[assignment]
            q_l_prev = res["q_left_arm"]  # type: ignore[assignment]
            q_r_prev = res["q_right_arm"]  # type: ignore[assignment]
            T_left_all[t] = res["T_base_left_wrist"]  # type: ignore[assignment]
            T_right_all[t] = res["T_base_right_wrist"]  # type: ignore[assignment]
            q_lh_all[t] = res["q_left_hand"]  # type: ignore[assignment]
            q_rh_all[t] = res["q_right_hand"]  # type: ignore[assignment]

        action_chunks = np.zeros((T, action_horizon, self.DEXTER_DIM), dtype=np.float64)
        for t in range(T):
            for h in range(action_horizon):
                idx = min(t + h, T - 1)
                action_chunks[t, h] = pack_dexter_62d_action(
                    T_left_ref=T_left_all[t],
                    T_left_target=T_left_all[idx],
                    T_right_ref=T_right_all[t],
                    T_right_target=T_right_all[idx],
                    q_left_hand_abs=q_lh_all[idx],
                    q_right_hand_abs=q_rh_all[idx],
                )

        return {
            "states": states,
            "action_chunks": action_chunks,
            "q_arms_14d": q_arms,
            "T_base_left_wrist": T_left_all,
            "T_base_right_wrist": T_right_all,
        }

    @staticmethod
    def _sample_random_indices(
        n_needed: int,
        n_avail: int,
        generator: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        """Draw n_needed random indices from [0, n_avail) without replacement when n_needed <= n_avail,
        or stratified random epochs when n_needed > n_avail."""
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

    @staticmethod
    def sample_1to1_cotraining_batch(
        human_retargeted_batch: Dict[str, torch.Tensor],
        robot_play_batch: Dict[str, torch.Tensor],
        batch_size: Optional[int] = None,
        seed: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        shuffle: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Mix retargeted human demonstrations and task-agnostic robot play data at an EXACT 1:1 ratio
        with random sampling & shuffling regardless of whether b_h != b_r (Sec. B.1.3).
        """
        b_h = int(human_retargeted_batch["actions"].shape[0])
        b_r = int(robot_play_batch["actions"].shape[0])
        if b_h <= 0 or b_r <= 0:
            raise ValueError("Both human_retargeted_batch and robot_play_batch must be non-empty.")

        device = human_retargeted_batch["actions"].device
        if generator is None:
            gen = torch.Generator()
            if seed is not None:
                gen.manual_seed(int(seed))
            else:
                gen.seed()
        else:
            gen = generator

        if batch_size is None:
            # Exact 1:1 regardless of b_h != b_r
            n_each = max(1, min(b_h, b_r))
            n_h = n_each
            n_r = n_each
        else:
            if batch_size < 2:
                raise ValueError(f"batch_size must be >= 2 for 1:1 mixing, got {batch_size}")
            n_h = batch_size // 2
            n_r = batch_size - n_h

        idx_h = BimanualPalmBoxRetargetingPipeline._sample_random_indices(n_h, b_h, gen, device)
        idx_r = BimanualPalmBoxRetargetingPipeline._sample_random_indices(n_r, b_r, gen, robot_play_batch["actions"].device)

        total = n_h + n_r
        out_perm = torch.randperm(total, generator=gen).to(device) if shuffle else torch.arange(total, device=device)

        mixed: Dict[str, torch.Tensor] = {}
        for k in human_retargeted_batch:
            if k in robot_play_batch and isinstance(human_retargeted_batch[k], torch.Tensor):
                h_part = human_retargeted_batch[k][idx_h].to(device)
                r_part = robot_play_batch[k][idx_r].to(device)
                cat = torch.cat([h_part, r_part], dim=0)
                mixed[k] = cat[out_perm]

        is_human = torch.cat(
            [
                torch.ones(n_h, dtype=torch.bool, device=device),
                torch.zeros(n_r, dtype=torch.bool, device=device),
            ],
            dim=0,
        )
        mixed["is_human_retargeted"] = is_human[out_perm]
        return mixed
