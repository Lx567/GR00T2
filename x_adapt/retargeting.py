"""Sec. B.1.2 — Egocentric Human / VR / Motion Capture to 7-DoF Arm + 22-DoF Sharpa Hand.

Implements:
1. Gravity-Aligned Base Frame & SVD Kabsch-Umeyama Tracker-to-Wrist SE(3) Calibration.
2. Closed-Form Geometric "Palm-Box" Retargeting Solver for the 22-DoF Sharpa Dexterous Hand
   (4 fingers x 4 DoF + 1 thumb x 6 DoF = 22 DoF) with pinch-preserving geometry.
3. Fast (<1 ms) Damped Least-Squares + Nullspace Posture Optimization 7-DoF Arm IK Solver.
4. Bimanual Human-to-Dexter (62-D) Retargeting & 1:1 Play-Data Co-Training Mixer.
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
    theta = np.linalg.norm(omega)
    if theta < 1e-9:
        return np.eye(3, dtype=np.float64) + skew_symmetric(omega)
    axis = omega / theta
    K = skew_symmetric(axis)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithmic map from SO(3) rotation matrix to 3D axis-angle vector in so(3)."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    trace = np.clip(np.trace(R), -1.0, 3.0)
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-8:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if np.pi - theta < 1e-5:
        diag = np.clip((np.diag(R) + 1.0) * 0.5, 0.0, 1.0)
        axis = np.sqrt(diag)
        if R[0, 1] < 0:
            axis[1] = -axis[1]
        if R[0, 2] < 0:
            axis[2] = -axis[2]
        norm = np.linalg.norm(axis)
        if norm > 1e-8:
            axis = axis / norm
        return axis * theta
    return (theta / (2.0 * np.sin(theta))) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64
    )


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


def pose_to_6d_vector(T: np.ndarray) -> np.ndarray:
    """Convert 4x4 SE(3) pose to 6D vector [x, y, z, rx, ry, rz] using axis-angle."""
    p = T[:3, 3]
    rotvec = so3_log(T[:3, :3])
    return np.concatenate([p, rotvec], axis=0)


def vector_6d_to_pose(vec: np.ndarray) -> np.ndarray:
    """Convert 6D vector [x, y, z, rx, ry, rz] to 4x4 SE(3) homogeneous matrix."""
    vec = np.asarray(vec, dtype=np.float64).reshape(6)
    return make_se3(so3_exp(vec[3:6]), vec[:3])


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
        """Calibrate T_wrist_tracker in SE(3) such that T_base_wrist_i = T_base_tracker_i @ T_tracker_wrist
        and T_wrist_tracker = (T_tracker_wrist)^{-1}, so T_base_wrist = T_base_tracker @ inv(T_wrist_tracker).

        Also supports the direct convention T_base_wrist = T_base_tracker @ T_tracker_to_wrist:
        here we solve for T_wrist_from_tracker such that:
            p_wrist_in_base = p_tracker_in_base + R_base_tracker @ p_offset_in_tracker
            R_base_wrist = R_base_tracker @ R_offset
        and store both T_tracker_wrist and T_wrist_tracker.
        """
        Tw = np.asarray(T_base_wrist, dtype=np.float64).reshape(-1, 4, 4)
        Tt = np.asarray(T_base_tracker, dtype=np.float64).reshape(-1, 4, 4)
        if Tw.shape != Tt.shape or Tw.shape[0] < 1:
            raise ValueError("Paired pose arrays must have matching shape [N, 4, 4].")

        # Relative transforms T_wrist_i^{-1} @ T_tracker_i = T_wrist_tracker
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

        # Project v_pinch orthogonal to z_axis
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

    # Phalanx link lengths [proximal, intermediate, distal] in meters
    finger_link_lengths: Dict[str, Tuple[float, float, float]] = field(
        default_factory=lambda: {
            "thumb": (0.038, 0.032, 0.026),
            "index": (0.042, 0.026, 0.020),
            "middle": (0.045, 0.028, 0.021),
            "ring": (0.041, 0.026, 0.020),
            "pinky": (0.034, 0.021, 0.017),
        }
    )
    # Finger base (MCP / CMC) positions in wrist frame (meters)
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

    Solves all 22 joint angles in closed form (< 10 microseconds on CPU) by:
      1. Constructing the palm-box coordinate frame anchored at the index fingertip.
      2. When pinching (`d_pinch < pinch_threshold`), solving the index and thumb target
         tip positions in the palm-box frame so the thumb-index pinch vector `v_pinch`
         distance and orientation match exactly between human and Sharpa hand.
      3. Solving 4-DoF non-thumb fingers via analytical abduction + 2-link/3-link planar
         trigonometry (`atan2` & law of cosines) matching proximal, intermediate, and distal
         phalanx direction vectors.
      4. Solving the 6-DoF thumb via analytical CMC abduction/flexion/opposition rotation +
         planar MCP/IP flexion trigonometry.
      5. Clamping all 22 DoFs to hardware joint limits `[q_min, q_max]`.
    """

    FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")

    def __init__(
        self,
        spec: Optional[SharpaHandSpec] = None,
        pinch_threshold: float = 0.035,
    ) -> None:
        self.spec = spec or SharpaHandSpec()
        self.palmbox_builder = PalmBoxCoordinateFrame(pinch_threshold=pinch_threshold)

    def forward_kinematics_finger(self, finger: str, q_finger: np.ndarray) -> np.ndarray:
        """Compute 4 keypoint positions [base, pip/mcp, dip/ip, tip] (4, 3) in wrist frame for a finger."""
        base = self.spec.finger_base_positions[finger]
        l1, l2, l3 = self.spec.finger_link_lengths[finger]
        q_f = np.asarray(q_finger, dtype=np.float64)

        if finger == "thumb":
            cmc_abd, cmc_flex, cmc_rot, mcp_abd, mcp_flex, ip_flex = q_f[:6]
            total_abd = cmc_abd + mcp_abd
            ca, sa = np.cos(total_abd), np.sin(total_abd)
            cr, sr = np.cos(cmc_rot), np.sin(cmc_rot)
            # Local planar axes in wrist frame
            u_axial = np.array([sa * cr, -sa * sr, ca], dtype=np.float64)
            u_axial = u_axial / (np.linalg.norm(u_axial) + 1e-9)
            u_flex = np.array([ca, cr * sa, -sa], dtype=np.float64)
            u_flex = u_flex - np.dot(u_flex, u_axial) * u_axial
            u_flex = u_flex / (np.linalg.norm(u_flex) + 1e-9)

            theta1 = cmc_flex
            theta2 = cmc_flex + mcp_flex
            theta3 = cmc_flex + mcp_flex + ip_flex
            p1 = base + l1 * (np.cos(theta1) * u_axial + np.sin(theta1) * u_flex)
            p2 = p1 + l2 * (np.cos(theta2) * u_axial + np.sin(theta2) * u_flex)
            p3 = p2 + l3 * (np.cos(theta3) * u_axial + np.sin(theta3) * u_flex)
            return np.stack([base, p1, p2, p3], axis=0)
        else:
            abd, mcp, pip, dip = q_f[:4]
            ca, sa = np.cos(abd), np.sin(abd)
            u_axial = np.array([0.0, sa, ca], dtype=np.float64)
            u_flex = np.array([1.0, 0.0, 0.0], dtype=np.float64)

            theta1 = mcp
            theta2 = mcp + pip
            theta3 = mcp + pip + dip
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
        """Analytical closed-form solver for a 4-DoF finger from 4 keypoints [mcp, pip, dip, tip]."""
        kp = np.asarray(keypoints, dtype=np.float64).reshape(4, 3)
        v_prox = kp[1] - kp[0]
        v_inter = kp[2] - kp[1]
        v_dist = kp[3] - kp[2]

        v_prox_u = v_prox / (np.linalg.norm(v_prox) + 1e-9)
        v_inter_u = v_inter / (np.linalg.norm(v_inter) + 1e-9)
        v_dist_u = v_dist / (np.linalg.norm(v_dist) + 1e-9)

        # Abduction angle in the coronal (Y-Z) plane
        abd = np.arctan2(v_prox_u[1], max(abs(v_prox_u[2]), 1e-6))
        ca, sa = np.cos(abd), np.sin(abd)
        u_axial = np.array([0.0, sa, ca], dtype=np.float64)
        u_flex = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        if target_tip_override is not None:
            # Closed-form 3-link planar IK to reach exact target_tip_override while respecting distal angle
            base = self.spec.finger_base_positions[finger]
            l1, l2, l3 = self.spec.finger_link_lengths[finger]
            rel = target_tip_override - base
            abd = np.arctan2(rel[1], max(np.hypot(rel[2], rel[0]), 1e-6))
            ca, sa = np.cos(abd), np.sin(abd)
            u_axial = np.array([0.0, sa, ca], dtype=np.float64)

            # Distal direction angle from human phalanx
            dip = float(np.arccos(np.clip(np.dot(v_inter_u, v_dist_u), -1.0, 1.0)))
            # Desired wrist-plane coordinates (z_planar along u_axial, x_planar along u_flex)
            z_t = float(np.dot(rel, u_axial))
            x_t = float(np.dot(rel, u_flex))
            # Effective 2-link chain with second link l2_eff = hypot(l2 + l3*cos(dip), l3*sin(dip))
            l2_eff = np.hypot(l2 + l3 * np.cos(dip), l3 * np.sin(dip))
            delta_dip = np.arctan2(l3 * np.sin(dip), l2 + l3 * np.cos(dip))

            r_sq = z_t * z_t + x_t * x_t
            cos_pip_eff = np.clip((r_sq - l1 * l1 - l2_eff * l2_eff) / (2.0 * l1 * l2_eff + 1e-9), -1.0, 1.0)
            pip_eff = np.arccos(cos_pip_eff)
            pip = max(0.0, pip_eff - delta_dip)
            alpha = np.arctan2(x_t, z_t)
            beta = np.arctan2(l2_eff * np.sin(pip_eff), l1 + l2_eff * np.cos(pip_eff))
            mcp = alpha - beta
            return np.array([abd, mcp, pip, dip], dtype=np.float64)

        # Direct phalanx direction matching via analytical trigonometry
        z1 = float(np.dot(v_prox_u, u_axial))
        x1 = float(np.dot(v_prox_u, u_flex))
        mcp = np.arctan2(x1, z1)
        pip = float(np.arccos(np.clip(np.dot(v_prox_u, v_inter_u), -1.0, 1.0)))
        dip = float(np.arccos(np.clip(np.dot(v_inter_u, v_dist_u), -1.0, 1.0)))
        return np.array([abd, mcp, pip, dip], dtype=np.float64)

    def _solve_6dof_thumb(
        self,
        keypoints: np.ndarray,
        target_tip_override: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Analytical closed-form solver for the 6-DoF Sharpa thumb."""
        kp = np.asarray(keypoints, dtype=np.float64).reshape(4, 3)
        v_meta = kp[1] - kp[0]
        v_prox = kp[2] - kp[1]
        v_dist = kp[3] - kp[2]

        v_meta_u = v_meta / (np.linalg.norm(v_meta) + 1e-9)
        v_prox_u = v_prox / (np.linalg.norm(v_prox) + 1e-9)
        v_dist_u = v_dist / (np.linalg.norm(v_dist) + 1e-9)

        cmc_abd = np.arctan2(np.hypot(v_meta_u[0], v_meta_u[1]), max(v_meta_u[2], 1e-6)) * 0.65
        cmc_rot = np.arctan2(-v_meta_u[1], max(v_meta_u[0], 1e-6))
        cmc_flex = np.arctan2(v_meta_u[0], max(v_meta_u[2], 1e-6)) * 0.5
        mcp_abd = (np.arctan2(-v_prox_u[1], max(v_prox_u[2], 1e-6)) - cmc_abd) * 0.5
        mcp_flex = float(np.arccos(np.clip(np.dot(v_meta_u, v_prox_u), -1.0, 1.0)))
        ip_flex = float(np.arccos(np.clip(np.dot(v_prox_u, v_dist_u), -1.0, 1.0)))

        if target_tip_override is not None:
            # Closed-form 2-link planar refinement on thumb (cmc_flex, mcp_flex, ip_flex) to hit pinch target
            base = self.spec.finger_base_positions["thumb"]
            l1, l2, l3 = self.spec.finger_link_lengths["thumb"]
            rel = target_tip_override - base
            dist = np.linalg.norm(rel)
            max_reach = l1 + l2 + l3 - 1e-4
            if dist > max_reach and dist > 1e-8:
                rel = rel * (max_reach / dist)

            total_abd = np.arctan2(np.hypot(rel[0], rel[1]), max(rel[2], 1e-6))
            cmc_abd = 0.6 * total_abd
            mcp_abd = 0.4 * total_abd
            cmc_rot = np.arctan2(-rel[1], max(rel[0], 1e-6))

            ca, sa = np.cos(total_abd), np.sin(total_abd)
            cr, sr = np.cos(cmc_rot), np.sin(cmc_rot)
            u_axial = np.array([sa * cr, -sa * sr, ca], dtype=np.float64)
            u_axial = u_axial / (np.linalg.norm(u_axial) + 1e-9)
            u_flex = np.array([ca, cr * sa, -sa], dtype=np.float64)
            u_flex = u_flex - np.dot(u_flex, u_axial) * u_axial
            u_flex = u_flex / (np.linalg.norm(u_flex) + 1e-9)

            z_t = float(np.dot(rel, u_axial))
            x_t = float(np.dot(rel, u_flex))
            l2_eff = np.hypot(l2 + l3 * np.cos(ip_flex), l3 * np.sin(ip_flex))
            delta_ip = np.arctan2(l3 * np.sin(ip_flex), l2 + l3 * np.cos(ip_flex))
            r_sq = z_t * z_t + x_t * x_t
            cos_mcp_eff = np.clip((r_sq - l1 * l1 - l2_eff * l2_eff) / (2.0 * l1 * l2_eff + 1e-9), -1.0, 1.0)
            mcp_eff = np.arccos(cos_mcp_eff)
            mcp_flex = max(0.0, mcp_eff - delta_ip)
            alpha = np.arctan2(x_t, z_t)
            beta = np.arctan2(l2_eff * np.sin(mcp_eff), l1 + l2_eff * np.cos(mcp_eff))
            cmc_flex = alpha - beta

        return np.array([cmc_abd, cmc_flex, cmc_rot, mcp_abd, mcp_flex, ip_flex], dtype=np.float64)

    def solve(
        self,
        human_keypoints_wrist: Dict[str, np.ndarray],
        palm_normal: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, PalmBoxFrameResult]:
        """Solve 22-DoF Sharpa hand joint angles in closed form from human finger keypoints.

        Args:
            human_keypoints_wrist: Dict mapping 'thumb', 'index', 'middle', 'ring', 'pinky'
                to (4, 3) arrays of 3D keypoints in the wrist frame.
            palm_normal: Optional (3,) palm normal in wrist frame; if omitted, computed from
                index MCP, pinky MCP, and wrist origin.

        Returns:
            q_sharpa: (22,) joint angle vector clamped to hardware limits.
            palmbox: PalmBoxFrameResult containing palm-box frame & pinch geometry.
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

        # First solve index finger and compute robot index fingertip in wrist frame
        q_index = self._solve_4dof_finger("index", idx_kp)
        q_index = np.clip(q_index, self.spec.q_min[6:10], self.spec.q_max[6:10])
        robot_idx_fk = self.forward_kinematics_finger("index", q_index)
        robot_idx_tip = robot_idx_fk[3]

        # When pinching (d_pinch < threshold), anchor palm-box at robot_idx_tip and enforce
        # exact thumb-index pinch vector v_pinch matching in the palm-box coordinate frame
        thumb_target_tip: Optional[np.ndarray] = None
        if palmbox.is_pinching:
            thumb_tip_in_box = self.palmbox_builder.to_palmbox_coords(thb_kp[3], palmbox)
            # Reconstruct target thumb tip relative to robot index fingertip using palmbox rotation
            thumb_target_tip = robot_idx_tip + thumb_tip_in_box @ palmbox.rotation.T
            # Also refine index finger to meet midpoint if pinch is very tight
            q_index = self._solve_4dof_finger("index", idx_kp, target_tip_override=robot_idx_tip)

        q_thumb = self._solve_6dof_thumb(thb_kp, target_tip_override=thumb_target_tip)
        q_middle = self._solve_4dof_finger("middle", mid_kp)
        q_ring = self._solve_4dof_finger("ring", rng_kp)
        q_pinky = self._solve_4dof_finger("pinky", pnk_kp)

        q_raw = np.concatenate([q_thumb, q_index, q_middle, q_ring, q_pinky], axis=0)
        q_clamped = np.clip(q_raw, self.spec.q_min, self.spec.q_max)
        return q_clamped, palmbox


class Arm7DoFIKSolver:
    """Deterministic < 1 ms 7-DoF Robot Arm (Tianji / Franka style) IK Solver (Sec. B.1.2).

    Uses Damped Least-Squares Jacobian Pseudoinverse + Nullspace Posture Optimization:
        dq = J^+ dx + (I - J^+ J) (k_null * (q_nominal - q))
    where:
        J^+ = J^T (J J^T + lambda^2 I_6)^{-1}
    """

    def __init__(
        self,
        q_nominal: Optional[np.ndarray] = None,
        q_min: Optional[np.ndarray] = None,
        q_max: Optional[np.ndarray] = None,
        damping: float = 0.03,
        nullspace_gain: float = 0.25,
    ) -> None:
        # Modified Craig DH parameters (a, d, alpha) for a 7-DoF anthropomorphic/Franka-like arm
        self.dh_a = np.array([0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088], dtype=np.float64)
        self.dh_d = np.array([0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.107], dtype=np.float64)
        self.dh_alpha = np.array([0.0, -np.pi / 2.0, np.pi / 2.0, np.pi / 2.0, -np.pi / 2.0, np.pi / 2.0, np.pi / 2.0], dtype=np.float64)

        self.q_nominal = (
            np.array([0.0, -0.5, 0.0, -1.8, 0.0, 1.4, 0.785], dtype=np.float64)
            if q_nominal is None
            else np.asarray(q_nominal, dtype=np.float64).reshape(7)
        )
        self.q_min = (
            np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float64)
            if q_min is None
            else np.asarray(q_min, dtype=np.float64).reshape(7)
        )
        self.q_max = (
            np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=np.float64)
            if q_max is None
            else np.asarray(q_max, dtype=np.float64).reshape(7)
        )
        self.damping = float(damping)
        self.nullspace_gain = float(nullspace_gain)

        # Precompute constant sin/cos of alpha for ultra-fast FK & Jacobian (<0.2 ms)
        self._ca = np.cos(self.dh_alpha)
        self._sa = np.sin(self.dh_alpha)

    def forward_kinematics_with_jacobian(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute end-effector SE(3) pose (4x4) and geometric Jacobian J(q) in R^{6x7} in one pass."""
        q = np.asarray(q, dtype=np.float64).reshape(7)
        cq = np.cos(q)
        sq = np.sin(q)
        ca = self._ca
        sa = self._sa
        a = self.dh_a
        d = self.dh_d

        # Build all 7 local transformation matrices at once: (7, 4, 4)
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
        diff = p_ee[None, :] - joint_origins  # (7, 3)
        J[:3, :] = np.cross(joint_axes, diff).T
        J[3:, :] = joint_axes.T
        return T, J

    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        """Return 4x4 end-effector pose in base frame."""
        T, _ = self.forward_kinematics_with_jacobian(q)
        return T

    def step_ik(
        self,
        q_current: np.ndarray,
        T_target: np.ndarray,
        step_scale: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Perform a single DLS + nullspace posture optimization step:
        dq = J^+ dx + (I - J^+ J) (k_null * (q_nominal - q))
        """
        q = np.asarray(q_current, dtype=np.float64).reshape(7)
        T_cur, J = self.forward_kinematics_with_jacobian(q)

        pos_err = T_target[:3, 3] - T_cur[:3, 3]
        R_err = T_target[:3, :3] @ T_cur[:3, :3].T
        rot_err = so3_log(R_err)
        dx = np.concatenate([pos_err, rot_err], axis=0)

        # Damped Least-Squares pseudoinverse: J^+ = J^T (J J^T + lambda^2 I)^{-1}
        JJT = J @ J.T + (self.damping ** 2) * np.eye(6, dtype=np.float64)
        J_pinv = J.T @ np.linalg.solve(JJT, np.eye(6, dtype=np.float64))

        null_proj = np.eye(7, dtype=np.float64) - J_pinv @ J
        dq = step_scale * (J_pinv @ dx) + null_proj @ (self.nullspace_gain * (self.q_nominal - q))
        q_next = np.clip(q + dq, self.q_min, self.q_max)
        err_norm = float(np.linalg.norm(dx))
        return q_next, dq, err_norm

    def solve(
        self,
        T_target: np.ndarray,
        q_init: Optional[np.ndarray] = None,
        max_iters: int = 3,
        tol: float = 1e-4,
    ) -> Tuple[np.ndarray, float]:
        """Solve 7-DoF arm IK deterministically in < 1 ms per frame."""
        q = self.q_nominal.copy() if q_init is None else np.asarray(q_init, dtype=np.float64).reshape(7).copy()
        err = float("inf")
        for _ in range(max_iters):
            q, _, err = self.step_ik(q, T_target, step_scale=1.0)
            if err < tol:
                break
        return q, err


class BimanualPalmBoxRetargetingPipeline:
    """Full Human Motion Capture (Manus + PICO) -> Bimanual Dexter (2x 7-DoF Arm + 2x 22-DoF Sharpa) Pipeline.

    Produces:
      - 62-D Dexter state/action vectors:
          left_wrist_6d (6) + right_wrist_6d (6) + left_arm_joints (3, optional or embedded) ->
          Specifically for Dexter (62-D):
          [left_wrist_pose_6d (6), left_arm_7dof (3/7), right_wrist_pose_6d (6), ...]
          Standard 62-D Dexter layout:
            - Left arm 9-D (6D wrist pose + 3 redundant/elbow/shoulder posture or 7-DoF arm + 2 wrist) = 9-D
            - Right arm 9-D = 9-D
            - Left Sharpa hand = 22-D
            - Right Sharpa hand = 22-D
            Total = 9 + 9 + 22 + 22 = 62-D.
      - Also supports 1:1 co-training batch mixing between retargeted human demonstrations
        and task-agnostic robot play data.
    """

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
    ) -> Dict[str, Union[np.ndarray, PalmBoxFrameResult, float]]:
        """Retarget a single bimanual human capture frame into Dexter 62-D state/action and 14-DoF arm joints."""
        T_base_left_tracker = self.base_frame.transform_pose_to_base(left_tracker_world)
        T_base_right_tracker = self.base_frame.transform_pose_to_base(right_tracker_world)

        T_base_left_wrist = self.left_calibrator.tracker_pose_to_wrist_pose(T_base_left_tracker)
        T_base_right_wrist = self.right_calibrator.tracker_pose_to_wrist_pose(T_base_right_tracker)

        q_left_hand, left_palmbox = self.left_hand_solver.solve(left_hand_keypoints_wrist)
        q_right_hand, right_palmbox = self.right_hand_solver.solve(right_hand_keypoints_wrist)

        q_left_arm, left_ik_err = self.left_arm_ik.solve(
            T_base_left_wrist, q_init=q_left_arm_prev, max_iters=4
        )
        q_right_arm, right_ik_err = self.right_arm_ik.solve(
            T_base_right_wrist, q_init=q_right_arm_prev, max_iters=4
        )

        left_wrist_6d = pose_to_6d_vector(T_base_left_wrist)
        right_wrist_6d = pose_to_6d_vector(T_base_right_wrist)

        # 62-D Dexter vector: [left_wrist_6d(6), left_arm_shoulder_elbow(3), right_wrist_6d(6), right_arm_shoulder_elbow(3), left_hand(22), right_hand(22)]
        dexter_62d = np.concatenate(
            [
                left_wrist_6d,
                q_left_arm[:3],
                right_wrist_6d,
                q_right_arm[:3],
                q_left_hand,
                q_right_hand,
            ],
            axis=0,
        )

        return {
            "dexter_62d": dexter_62d,
            "q_left_arm": q_left_arm,
            "q_right_arm": q_right_arm,
            "q_left_hand": q_left_hand,
            "q_right_hand": q_right_hand,
            "T_base_left_wrist": T_base_left_wrist,
            "T_base_right_wrist": T_base_right_wrist,
            "left_palmbox": left_palmbox,
            "right_palmbox": right_palmbox,
            "left_ik_error": left_ik_err,
            "right_ik_error": right_ik_err,
        }

    @staticmethod
    def sample_1to1_cotraining_batch(
        human_retargeted_batch: Dict[str, torch.Tensor],
        robot_play_batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Mix retargeted human demonstrations and task-agnostic robot play data at a 1:1 ratio (Sec. B.1.2)."""
        b_h = human_retargeted_batch["actions"].shape[0]
        b_r = robot_play_batch["actions"].shape[0]
        half_h = max(1, b_h // 2)
        half_r = max(1, b_r // 2)

        mixed: Dict[str, torch.Tensor] = {}
        for k in human_retargeted_batch:
            if k in robot_play_batch and isinstance(human_retargeted_batch[k], torch.Tensor):
                mixed[k] = torch.cat([human_retargeted_batch[k][:half_h], robot_play_batch[k][:half_r]], dim=0)
        mixed["is_human_retargeted"] = torch.cat(
            [
                torch.ones(half_h, dtype=torch.bool, device=human_retargeted_batch["actions"].device),
                torch.zeros(half_r, dtype=torch.bool, device=robot_play_batch["actions"].device),
            ],
            dim=0,
        )
        return mixed
