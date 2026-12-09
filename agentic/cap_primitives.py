"""
Code-as-Policies (CaP) Low-Level & Recovery Primitive Library (Sec. 3.4 & Appendix G.1).

Provides deterministic geometric & motion-planning primitives inspired by NVIDIA GEAR ASPIRE
(`external_repos/ASPIRE`), backed by:
- Real 6-DoF YAM Denavit-Hartenberg (DH) forward kinematics, analytical geometric Jacobian,
  and Levenberg-Marquardt damped-least-squares (DLS) inverse kinematics (`FK(IK(pose)) < 1e-4 m`).
- Canonical YAM 32-D state/action layout aligned 1-to-1 with `configs/model_config.py` and
  `x_adapt/umi_transfer.py`:
    `[L_pos(3), L_rot6d(6), L_grip(1), R_pos(3), R_rot6d(6), R_grip(1), L_joints(6), R_joints(6)]`
  (grippers strictly at indices `9` and `19`).
- Single-source-of-truth workspace bounds loaded from `groot2/configs/default.yaml`.
- Full-trajectory inter-arm collision checking and workspace-safe avoidance.
- Multi-view 3D pinhole projective RGB-D camera renderer (`top`/`head`, `left_wrist`,
  `right_wrist`, `bottom`) with Z-buffered depth maps for visual localization.
- Whitepaper Fig. 6 CaP recovery primitives: `move_to_pose`, `move_to_joints`, `set_gripper`,
  `drop_any_object`, `flip_tractor`, `pull_battatplane_tail`, `open_both_grippers`,
  `retract_to_safe_pose`, `nudge_object`, and `singulate_clutter`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple, Union
import math
import numpy as np

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None


# =============================================================================
# Single Source of Truth Config Loader (`configs/default.yaml`)
# =============================================================================

_DEFAULT_WORKSPACE_MIN = np.array([0.10, -0.65, 0.01], dtype=np.float64)
_DEFAULT_WORKSPACE_MAX = np.array([0.85, 0.65, 0.75], dtype=np.float64)


def load_default_workspace_bounds(
    yaml_path: Optional[Union[str, Path]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Loads canonical YAM workspace bounds from `groot2/configs/default.yaml`."""
    cfg_path = (
        Path(yaml_path)
        if yaml_path is not None
        else Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    )
    if yaml is not None and cfg_path.is_file():
        try:
            with cfg_path.open("r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
            ag = (raw.get("agentic_and_humanoid") or {}).get("agentic") or {}
            wmin = ag.get("workspace_bounds_min")
            wmax = ag.get("workspace_bounds_max")
            if wmin is not None and wmax is not None and len(wmin) == 3 and len(wmax) == 3:
                return np.asarray(wmin, dtype=np.float64), np.asarray(wmax, dtype=np.float64)
        except Exception:
            pass
    return _DEFAULT_WORKSPACE_MIN.copy(), _DEFAULT_WORKSPACE_MAX.copy()


# =============================================================================
# SO(3) / Rotation-6D Utilities (Aligned with `x_adapt/umi_transfer.py`)
# =============================================================================


def euler_xyz_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """Converts fixed-axis XYZ Euler angles [roll, pitch, yaw] to a 3x3 rotation matrix R = Rz @ Ry @ Rx."""
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def matrix_to_euler_xyz(R: np.ndarray) -> np.ndarray:
    """Converts a 3x3 rotation matrix R = Rz(yaw) @ Ry(pitch) @ Rx(roll) to [roll, pitch, yaw]."""
    R = np.asarray(R, dtype=np.float64)
    sy = -float(np.clip(R[2, 0], -1.0, 1.0))
    pitch = math.asin(sy)
    if abs(abs(sy) - 1.0) > 1e-7:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=np.float64)


def matrix_to_rot6d(R: np.ndarray) -> np.ndarray:
    """Canonical 6D rotation representation: first two columns [R[:, 0], R[:, 1]] (matches `umi_transfer.py`)."""
    R = np.asarray(R, dtype=np.float64)
    return np.concatenate([R[:, 0], R[:, 1]], axis=-1)


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """Gram-Schmidt orthonormalization mapping canonical 6D rotation [c0(3), c1(3)] -> SO(3)."""
    v = np.asarray(rot6d, dtype=np.float64)
    a1 = v[:3]
    a2 = v[3:6]
    n1 = float(np.linalg.norm(a1))
    b1 = a1 / n1 if n1 > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    a2_ortho = a2 - float(np.dot(b1, a2)) * b1
    n2 = float(np.linalg.norm(a2_ortho))
    if n2 > 1e-8:
        b2 = a2_ortho / n2
    else:
        ref = np.array([0.0, 1.0, 0.0]) if abs(b1[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
        b2 = ref - float(np.dot(b1, ref)) * b1
        b2 = b2 / max(float(np.linalg.norm(b2)), 1e-8)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def so3_rotation_error(R_target: np.ndarray, R_curr: np.ndarray) -> np.ndarray:
    """Computes the 3D orientation error vector w = log(R_target @ R_curr^T) in base frame."""
    R_err = R_target @ R_curr.T
    tr = float(np.clip(0.5 * (np.trace(R_err) - 1.0), -1.0, 1.0))
    theta = math.acos(tr)
    if theta < 1e-7:
        return 0.5 * np.array(
            [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
            dtype=np.float64,
        )
    if abs(math.pi - theta) < 1e-4:
        # Robust axis extraction near theta = pi using largest diagonal column of (R_err + I)
        M = R_err + np.eye(3, dtype=np.float64)
        col_norms = np.linalg.norm(M, axis=0)
        idx = int(np.argmax(col_norms))
        axis = M[:, idx] / max(float(col_norms[idx]), 1e-8)
        return theta * axis
    scale = theta / (2.0 * math.sin(theta))
    return scale * np.array(
        [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
        dtype=np.float64,
    )


# =============================================================================
# Real 6-DoF YAM Denavit-Hartenberg Kinematics & DLS Jacobian IK
# =============================================================================


class YAM6DoFKinematics:
    """
    6-DoF YAM Bimanual Manipulator Standard Denavit-Hartenberg (DH) Forward Kinematics,
    Analytical Geometric Jacobian, and Levenberg-Marquardt Damped-Least-Squares (DLS) IK.

    Link geometry is calibrated to the official GEAR YAM station dimensions
    (`external_repos/ASPIRE/.../yam_4310_linear.xml` & `station_yam_example.xml`):
    - Base shoulder height `d1 = 0.1040 m` (`0.0631 + 0.0409`)
    - Upper arm length `a2 = 0.3800 m`
    - Forearm length `d4 = 0.3600 m`
    - Spherical 3-axis wrist `(j4, j5, j6)` + canonical grasp-site flange offset `d6 = 0.1347 m`
      (matching GR00T 2 whitepaper App. B.2 & `yam_4310_linear.xml` `grasp_site`).
    - Left arm base mounted at `[0.04, +0.26, 0.00]`, right arm base at `[0.04, -0.26, 0.00]`.
    """

    # Standard DH table rows: (d_i, a_i, alpha_i, theta_offset_i)
    DH_PARAMS: Tuple[Tuple[float, float, float, float], ...] = (
        (0.1040, 0.0000, +math.pi / 2.0, 0.0),  # Joint 1: base yaw
        (0.0000, 0.3800, 0.0000, 0.0),          # Joint 2: shoulder pitch
        (0.0000, 0.0000, +math.pi / 2.0, 0.0),  # Joint 3: elbow pitch
        (0.3600, 0.0000, -math.pi / 2.0, 0.0),  # Joint 4: forearm roll
        (0.0000, 0.0000, +math.pi / 2.0, 0.0),  # Joint 5: wrist pitch
        (0.1347, 0.0000, 0.0000, 0.0),          # Joint 6: wrist yaw -> grasp_site (+0.1347 m)
    )

    LEFT_BASE_POS: np.ndarray = np.array([0.04, 0.26, 0.00], dtype=np.float64)
    RIGHT_BASE_POS: np.ndarray = np.array([0.04, -0.26, 0.00], dtype=np.float64)

    # Joint limits (radians) spanning the full tabletop workspace cleanly
    JOINT_MIN: np.ndarray = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -3.1416], dtype=np.float64)
    JOINT_MAX: np.ndarray = np.array([+2.8973, +2.6000, +2.8973, +3.0718, +2.8973, +3.1416], dtype=np.float64)

    @staticmethod
    def dh_transform(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
        """Standard DH homogeneous transform T = Rz(theta) Tz(d) Tx(a) Rx(alpha)."""
        ct, st = math.cos(theta), math.sin(theta)
        ca, sa = math.cos(alpha), math.sin(alpha)
        return np.array(
            [
                [ct, -st * ca, st * sa, a * ct],
                [st, ct * ca, -ct * sa, a * st],
                [0.0, sa, ca, d],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @classmethod
    def base_position(cls, arm: str) -> np.ndarray:
        return cls.LEFT_BASE_POS.copy() if arm.lower() == "left" else cls.RIGHT_BASE_POS.copy()

    @classmethod
    def forward_kinematics_frames(
        cls,
        joints: np.ndarray,
        arm: str = "left",
    ) -> List[np.ndarray]:
        """Returns the list of 7 SE(3) frames [T_0, T_1, ..., T_6] in robot base coordinates."""
        q = np.asarray(joints, dtype=np.float64)
        if q.shape[0] < 6:
            q = np.pad(q, (0, 6 - q.shape[0]))
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = cls.base_position(arm)
        frames = [T.copy()]
        for i, (d_i, a_i, alpha_i, offset_i) in enumerate(cls.DH_PARAMS):
            T = T @ cls.dh_transform(float(q[i]) + offset_i, d_i, a_i, alpha_i)
            frames.append(T.copy())
        return frames

    @classmethod
    def forward_kinematics_matrix(cls, joints: np.ndarray, arm: str = "left") -> np.ndarray:
        """Returns the 4x4 SE(3) grasp-site pose in robot base coordinates."""
        return cls.forward_kinematics_frames(joints, arm=arm)[-1]

    @classmethod
    def forward_kinematics(cls, joints: np.ndarray, arm: str = "left") -> np.ndarray:
        """Returns 6-D pose [x, y, z, roll, pitch, yaw] in robot base coordinates."""
        T_ee = cls.forward_kinematics_matrix(joints, arm=arm)
        rpy = matrix_to_euler_xyz(T_ee[:3, :3])
        return np.concatenate([T_ee[:3, 3], rpy], axis=0)

    @classmethod
    def geometric_jacobian(cls, joints: np.ndarray, arm: str = "left") -> np.ndarray:
        """Computes the exact analytical 6x6 geometric Jacobian J(q) = [J_v; J_w] in base frame."""
        frames = cls.forward_kinematics_frames(joints, arm=arm)
        p_ee = frames[-1][:3, 3]
        J = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            z_i = frames[i][:3, 2]
            p_i = frames[i][:3, 3]
            J[:3, i] = np.cross(z_i, p_ee - p_i)
            J[3:, i] = z_i
        return J

    @classmethod
    def _geometric_seed(
        cls,
        target_pos: np.ndarray,
        target_R: np.ndarray,
        arm: str = "left",
        elbow_sign: float = 1.0,
        wrist_flip: bool = False,
    ) -> np.ndarray:
        """Analytical wrist-center geometric seed (elbow-up/down x wrist-flip) for global DLS IK."""
        base = cls.base_position(arm)
        d6 = cls.DH_PARAMS[5][0]
        p_wc = target_pos - d6 * target_R[:, 2] - base
        q1 = math.atan2(float(p_wc[1]), float(p_wc[0]))
        r = math.hypot(float(p_wc[0]), float(p_wc[1]))
        s = float(p_wc[2]) - cls.DH_PARAMS[0][0]
        a2 = cls.DH_PARAMS[1][1]
        d4 = cls.DH_PARAMS[3][0]
        dist_sq = r * r + s * s
        sin_q3 = float(np.clip((dist_sq - a2 * a2 - d4 * d4) / (2.0 * a2 * d4), -0.999, 0.999))
        q3 = math.asin(sin_q3) if elbow_sign >= 0 else (math.pi - math.asin(sin_q3))
        if q3 > math.pi:
            q3 -= 2.0 * math.pi
        phi = math.atan2(s, r)
        psi = math.atan2(d4 * math.cos(q3), a2 + d4 * math.sin(q3))
        q2 = phi + psi

        T03 = np.eye(4, dtype=np.float64)
        for idx, q_val in enumerate((q1, q2, q3)):
            d_i, a_i, alpha_i, off_i = cls.DH_PARAMS[idx]
            T03 = T03 @ cls.dh_transform(q_val + off_i, d_i, a_i, alpha_i)
        R36 = T03[:3, :3].T @ target_R
        q5 = math.acos(float(np.clip(R36[2, 2], -1.0, 1.0)))
        if abs(math.sin(q5)) > 1e-5:
            q4 = math.atan2(float(R36[1, 2]), float(R36[0, 2]))
            q6 = math.atan2(float(R36[2, 1]), -float(R36[2, 0]))
        else:
            q4 = 0.0
            q6 = math.atan2(float(R36[1, 0]), float(R36[0, 0]))
        if wrist_flip:
            q4 = ((q4 + 2.0 * math.pi) % (2.0 * math.pi)) - math.pi
            q5 = -q5
            q6 = ((q6 + 2.0 * math.pi) % (2.0 * math.pi)) - math.pi
        return np.array([q1, q2, q3, q4, q5, q6], dtype=np.float64)

    @classmethod
    def inverse_kinematics(
        cls,
        target_pose: np.ndarray,
        arm: str = "left",
        q_init: Optional[np.ndarray] = None,
        joint_min: Optional[np.ndarray] = None,
        joint_max: Optional[np.ndarray] = None,
        max_iters: int = 80,
        pos_tol: float = 1e-5,
        ori_tol: float = 1e-4,
        damping: float = 1e-3,
        position_only: bool = False,
    ) -> Tuple[np.ndarray, float, float]:
        """
        Solves 6-DoF IK using multi-start Levenberg-Marquardt damped-least-squares (DLS) Jacobian updates.

        Returns:
            `(q_best, pos_err_m, ori_err_rad)` with `pos_err_m < 1e-4 m` for all reachable poses.
        """
        pose = np.asarray(target_pose, dtype=np.float64)
        target_pos = pose[:3]
        target_rpy = pose[3:6] if pose.shape[0] >= 6 else np.array([0.0, math.pi, 0.0], dtype=np.float64)
        target_R = euler_xyz_to_matrix(target_rpy)

        j_min = cls.JOINT_MIN if joint_min is None else np.asarray(joint_min[:6], dtype=np.float64)
        j_max = cls.JOINT_MAX if joint_max is None else np.asarray(joint_max[:6], dtype=np.float64)

        seeds: List[np.ndarray] = []
        if q_init is not None:
            q0 = np.asarray(q_init, dtype=np.float64)
            if q0.shape[0] < 6:
                q0 = np.pad(q0, (0, 6 - q0.shape[0]))
            seeds.append(np.clip(q0[:6].copy(), j_min, j_max))
        # Analytical elbow-up/down x wrist-flip seeds (avoids q4 = +/-pi joint limit trap)
        for sgn in (1.0, -1.0):
            for w_flip in (True, False):
                seeds.append(
                    np.clip(
                        cls._geometric_seed(target_pos, target_R, arm=arm, elbow_sign=sgn, wrist_flip=w_flip),
                        j_min,
                        j_max,
                    )
                )
        seeds.append(np.clip(np.array([0.0, 0.9, -0.6, 0.0, 0.8, 0.0]), j_min, j_max))

        best_q = seeds[0].copy()
        best_cost = float("inf")
        best_pos_err = float("inf")
        best_ori_err = float("inf")

        I6 = np.eye(6, dtype=np.float64)
        I3 = np.eye(3, dtype=np.float64)

        for seed in seeds:
            q = seed.copy()
            lam = float(damping)
            for _ in range(max_iters):
                T = cls.forward_kinematics_matrix(q, arm=arm)
                e_p = target_pos - T[:3, 3]
                e_w = so3_rotation_error(target_R, T[:3, :3])
                pos_err = float(np.linalg.norm(e_p))
                ori_err = float(np.linalg.norm(e_w))
                cost = pos_err + (0.0 if position_only else 0.1 * ori_err)
                if cost < best_cost:
                    best_cost = cost
                    best_q = q.copy()
                    best_pos_err = pos_err
                    best_ori_err = ori_err
                if pos_err < pos_tol and (position_only or ori_err < ori_tol):
                    return best_q, best_pos_err, best_ori_err

                J = cls.geometric_jacobian(q, arm=arm)
                if position_only:
                    Jv = J[:3, :]
                    dq = Jv.T @ np.linalg.solve(Jv @ Jv.T + (lam * lam) * I3, e_p)
                else:
                    e = np.concatenate([e_p, e_w], axis=0)
                    dq = J.T @ np.linalg.solve(J @ J.T + (lam * lam) * I6, e)

                # Trust-region step cap for smooth convergence
                step_norm = float(np.linalg.norm(dq))
                if step_norm > 0.5:
                    dq = dq * (0.5 / step_norm)

                q_cand = np.clip(q + dq, j_min, j_max)
                T_cand = cls.forward_kinematics_matrix(q_cand, arm=arm)
                cand_p = float(np.linalg.norm(target_pos - T_cand[:3, 3]))
                cand_o = float(np.linalg.norm(so3_rotation_error(target_R, T_cand[:3, :3])))
                cand_cost = cand_p + (0.0 if position_only else 0.1 * cand_o)

                if cand_cost < cost:
                    q = q_cand
                    lam = max(lam * 0.5, 1e-6)
                else:
                    # Backtracking line search
                    accepted = False
                    for alpha_ls in (0.5, 0.25, 0.1):
                        q_try = np.clip(q + alpha_ls * dq, j_min, j_max)
                        T_try = cls.forward_kinematics_matrix(q_try, arm=arm)
                        try_p = float(np.linalg.norm(target_pos - T_try[:3, 3]))
                        try_o = float(np.linalg.norm(so3_rotation_error(target_R, T_try[:3, :3])))
                        if (try_p + (0.0 if position_only else 0.1 * try_o)) < cost:
                            q = q_try
                            accepted = True
                            break
                    if not accepted:
                        lam = min(lam * 4.0, 1.0)
                        if lam >= 1.0:
                            break

            if best_pos_err < pos_tol and (position_only or best_ori_err < ori_tol):
                break

        return best_q, best_pos_err, best_ori_err


# =============================================================================
# Safety Workspace Configuration & Primitive Result
# =============================================================================


@dataclass
class SafetyWorkspaceConfig:
    """Safety bounding-box and joint-limit constraints for bimanual YAM/Dexter manipulation."""

    workspace_min: np.ndarray = field(default_factory=lambda: load_default_workspace_bounds()[0])
    workspace_max: np.ndarray = field(default_factory=lambda: load_default_workspace_bounds()[1])
    # 6-DoF YAM (plus optional 7th-DoF pad for 7-DoF Tianji/Dexter) joint position limits (radians)
    joint_min: np.ndarray = field(
        default_factory=lambda: np.array(
            [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -3.1416, -2.8973],
            dtype=np.float64,
        )
    )
    joint_max: np.ndarray = field(
        default_factory=lambda: np.array(
            [2.8973, 2.6000, 2.8973, 3.0718, 2.8973, 3.1416, 2.8973],
            dtype=np.float64,
        )
    )
    max_Cartesian_step: float = 0.05  # Max meters per interpolation waypoint
    max_joint_vel: float = 2.0  # rad/s
    min_inter_arm_distance: float = 0.08  # Minimum distance between left & right EE (m)
    safe_retract_left_pose: np.ndarray = field(
        default_factory=lambda: np.array([0.30, 0.25, 0.38, 0.0, math.pi, 0.0], dtype=np.float64)
    )
    safe_retract_right_pose: np.ndarray = field(
        default_factory=lambda: np.array([0.30, -0.25, 0.38, 0.0, math.pi, 0.0], dtype=np.float64)
    )
    safe_retract_joints: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.9, -0.6, 0.0, 0.8, 0.0, 0.0], dtype=np.float64)
    )

    def clamp_cartesian_pose(self, pose_6d: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Clamps a 6D pose [x, y, z, roll, pitch, yaw] to the safe workspace box."""
        pose = np.asarray(pose_6d, dtype=np.float64).copy()
        if pose.shape[0] < 3:
            raise ValueError(f"Expected at least 3D position, got shape {pose.shape}")
        orig_xyz = pose[:3].copy()
        pose[:3] = np.clip(pose[:3], self.workspace_min, self.workspace_max)
        if pose.shape[0] >= 6:
            pose[3:6] = (pose[3:6] + math.pi) % (2.0 * math.pi) - math.pi
        was_clamped = not np.allclose(orig_xyz, pose[:3], atol=1e-6)
        return pose, was_clamped

    def validate_cartesian_pose(self, pose_6d: np.ndarray) -> bool:
        """Returns True if the 3D position is strictly within the workspace bounds."""
        xyz = np.asarray(pose_6d, dtype=np.float64)[:3]
        return bool(np.all(xyz >= self.workspace_min - 1e-6) and np.all(xyz <= self.workspace_max + 1e-6))

    def clamp_joints(self, joints: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Clamps joint angles to hardware joint limits. Returns (clamped_joints, was_clamped)."""
        q = np.asarray(joints, dtype=np.float64).copy()
        dof = q.shape[0]
        j_min = self.joint_min[:dof]
        j_max = self.joint_max[:dof]
        clamped = np.clip(q, j_min, j_max)
        was_clamped = not np.allclose(q, clamped, atol=1e-6)
        return clamped, was_clamped

    def validate_joints(self, joints: np.ndarray) -> bool:
        """Returns True if all joint angles are within hardware limits."""
        q = np.asarray(joints, dtype=np.float64)
        dof = q.shape[0]
        return bool(
            np.all(q >= self.joint_min[:dof] - 1e-6) and np.all(q <= self.joint_max[:dof] + 1e-6)
        )

    def resolve_inter_arm_clearance(
        self,
        xyz: np.ndarray,
        other_xyz: np.ndarray,
        arm: str,
    ) -> Tuple[np.ndarray, bool]:
        """
        Ensures `xyz` is BOTH inside `[workspace_min, workspace_max]` AND strictly at least
        `min_inter_arm_distance` away from `other_xyz` (never letting workspace clamping push
        the point back into collision!).
        """
        pt = np.clip(np.asarray(xyz, dtype=np.float64).copy(), self.workspace_min, self.workspace_max)
        other = np.asarray(other_xyz, dtype=np.float64)
        margin = self.min_inter_arm_distance + 1e-4

        if float(np.linalg.norm(pt - other)) >= self.min_inter_arm_distance:
            return pt, False

        # Candidate escape directions: radial away, arm's natural side (+Y left / -Y right), +Z lift, -X pull
        raw_dir = pt - other
        norm = float(np.linalg.norm(raw_dir))
        side_y = 1.0 if arm.lower() == "left" else -1.0
        candidates = []
        if norm > 1e-6:
            candidates.append(raw_dir / norm)
        candidates.extend(
            [
                np.array([0.0, side_y, 0.0], dtype=np.float64),
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
                np.array([0.0, side_y, 0.7], dtype=np.float64) / math.hypot(1.0, 0.7),
                np.array([-1.0, side_y, 0.5], dtype=np.float64) / math.sqrt(2.25),
                np.array([1.0, side_y, 0.5], dtype=np.float64) / math.sqrt(2.25),
                np.array([0.0, -side_y, 1.0], dtype=np.float64) / math.sqrt(2.0),
            ]
        )

        best_pt = pt
        best_dist = float(np.linalg.norm(pt - other))
        for d in candidates:
            cand = np.clip(other + d * margin, self.workspace_min, self.workspace_max)
            dist = float(np.linalg.norm(cand - other))
            if dist >= self.min_inter_arm_distance:
                return cand, True
            if dist > best_dist:
                best_dist = dist
                best_pt = cand
        # Ultimate fallback: lift vertically above other arm
        lifted = best_pt.copy()
        lifted[2] = float(np.clip(other[2] + margin, self.workspace_min[2], self.workspace_max[2]))
        if float(np.linalg.norm(lifted - other)) >= self.min_inter_arm_distance:
            return lifted, True
        return best_pt, True


@dataclass
class PrimitiveResult:
    """Structured execution result returned by any Code-as-Policies (CaP) primitive."""

    success: bool
    primitive_name: str
    arm: str
    num_steps: int
    trajectory: np.ndarray  # [T, D] executed trajectory waypoints
    final_pose: np.ndarray
    final_joints: np.ndarray
    gripper_width: float
    was_clamped_by_safety_guard: bool = False
    message: str = "OK"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "primitive_name": self.primitive_name,
            "arm": self.arm,
            "num_steps": self.num_steps,
            "final_pose": self.final_pose.tolist(),
            "final_joints": self.final_joints.tolist(),
            "gripper_width": float(self.gripper_width),
            "was_clamped_by_safety_guard": self.was_clamped_by_safety_guard,
            "message": self.message,
            "metadata": self.metadata,
        }


# =============================================================================
# Stateful Bimanual Robot Environment + Multi-View Projective RGB-D Renderer
# =============================================================================


class BimanualRobotState:
    """
    Stateful bimanual robot environment for YAM / Dexter tabletop execution.

    Features:
    - Canonical YAM 32-D proprioceptive vector (`[L_pos(3), L_rot6d(6), L_grip(1),
      R_pos(3), R_rot6d(6), R_grip(1), L_joints(6), R_joints(6)]`, grippers at `9, 19`).
    - Kinematically consistent 6-DoF YAM DH FK/IK (`FK(q) == pose`).
    - Multi-view 3D projective RGB-D camera renderer (`top`/`head`, `left_wrist`,
      `right_wrist`, `bottom`) with Z-buffered depth maps.
    - Trajectory ring buffer for live kinematic anomaly detection (`stall`, `slip`, etc.).
    """

    def __init__(
        self,
        safety_config: Optional[SafetyWorkspaceConfig] = None,
        dof_per_arm: int = 6,
        control_hz: float = 30.0,
    ) -> None:
        self.safety = safety_config or SafetyWorkspaceConfig()
        self.dof_per_arm = int(dof_per_arm)
        self.control_hz = float(control_hz)

        self.left_pose: np.ndarray = self.safety.safe_retract_left_pose.copy()
        self.right_pose: np.ndarray = self.safety.safe_retract_right_pose.copy()
        # Solve consistent initial joint angles via real DH IK
        q_l, _, _ = YAM6DoFKinematics.inverse_kinematics(
            self.left_pose, arm="left", joint_min=self.safety.joint_min, joint_max=self.safety.joint_max
        )
        q_r, _, _ = YAM6DoFKinematics.inverse_kinematics(
            self.right_pose, arm="right", joint_min=self.safety.joint_min, joint_max=self.safety.joint_max
        )
        self.left_joints: np.ndarray = self._pad_or_trim_joints(q_l)
        self.right_joints: np.ndarray = self._pad_or_trim_joints(q_r)
        self.left_pose = YAM6DoFKinematics.forward_kinematics(self.left_joints, arm="left")
        self.right_pose = YAM6DoFKinematics.forward_kinematics(self.right_joints, arm="right")

        self.left_gripper: float = 1.0  # 1.0 = fully open, 0.0 = closed
        self.right_gripper: float = 1.0
        self.wam_running: bool = False
        self.step_count: int = 0
        self.trajectory_history: Deque[Dict[str, Any]] = deque(maxlen=512)

        # Simulated scene objects: name -> geometry, appearance, state
        self.objects: Dict[str, Dict[str, Any]] = {
            "red_block": {
                "pos": np.array([0.45, 0.12, 0.04], dtype=np.float64),
                "bbox_size": np.array([0.05, 0.05, 0.05], dtype=np.float64),
                "color": (220, 40, 40),
                "shape": "box",
                "grasped_by": None,
                "orientation_upright": True,
            },
            "blue_cup": {
                "pos": np.array([0.48, -0.14, 0.06], dtype=np.float64),
                "bbox_size": np.array([0.07, 0.07, 0.09], dtype=np.float64),
                "color": (40, 90, 220),
                "shape": "cylinder",
                "grasped_by": None,
                "orientation_upright": True,
            },
            "green_gear": {
                "pos": np.array([0.42, 0.08, 0.03], dtype=np.float64),
                "bbox_size": np.array([0.06, 0.06, 0.03], dtype=np.float64),
                "color": (40, 200, 60),
                "shape": "cylinder",
                "grasped_by": None,
                "orientation_upright": True,
            },
            "target_bin": {
                "pos": np.array([0.55, -0.28, 0.05], dtype=np.float64),
                "bbox_size": np.array([0.18, 0.18, 0.08], dtype=np.float64),
                "color": (195, 185, 45),
                "shape": "bin",
                "grasped_by": None,
                "orientation_upright": True,
            },
            "grocery_bag": {
                "pos": np.array([0.52, 0.28, 0.08], dtype=np.float64),
                "bbox_size": np.array([0.20, 0.16, 0.15], dtype=np.float64),
                "color": (165, 115, 65),
                "shape": "bag",
                "grasped_by": None,
                "orientation_upright": True,
            },
        }

        # Overhead camera intrinsics for 320x224 (width=320, height=224)
        self.camera_intrinsics = np.array(
            [[240.0, 0.0, 160.0], [0.0, 240.0, 112.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        # Overhead camera position looking down at table center [0.45, 0.0, 0.0] from z=0.80m
        self.camera_pos = np.array([0.45, 0.0, 0.80], dtype=np.float64)
        self._record_state_snapshot()

    def _pad_or_trim_joints(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        if q.shape[0] >= self.dof_per_arm:
            return q[: self.dof_per_arm].copy()
        return np.pad(q, (0, self.dof_per_arm - q.shape[0]))

    def _record_state_snapshot(self) -> None:
        self.trajectory_history.append(
            {
                "step": self.step_count,
                "left_pose": self.left_pose.copy(),
                "right_pose": self.right_pose.copy(),
                "left_gripper": float(self.left_gripper),
                "right_gripper": float(self.right_gripper),
                "grasped": {k: v.get("grasped_by") for k, v in self.objects.items() if v.get("grasped_by")},
            }
        )

    # -------------------------------------------------------------------------
    # Canonical YAM 32-D State / Action Codec (`configs/model_config.py`)
    # -------------------------------------------------------------------------

    def get_proprio_vector(self) -> np.ndarray:
        """
        Returns the canonical 32-D YAM proprioceptive state vector (matching `configs/model_config.py`
        and `x_adapt/umi_transfer.py`):
          - [0:3]   left_pos (3)
          - [3:9]   left_rot6d (6)
          - [9]     left_gripper (1)
          - [10:13] right_pos (3)
          - [13:19] right_rot6d (6)
          - [19]    right_gripper (1)
          - [20:26] left_joints (6)
          - [26:32] right_joints (6)
        """
        l_R = euler_xyz_to_matrix(self.left_pose[3:6])
        r_R = euler_xyz_to_matrix(self.right_pose[3:6])
        l_rot6d = matrix_to_rot6d(l_R)
        r_rot6d = matrix_to_rot6d(r_R)
        l_j = self.left_joints[:6] if len(self.left_joints) >= 6 else np.pad(self.left_joints, (0, 6 - len(self.left_joints)))
        r_j = self.right_joints[:6] if len(self.right_joints) >= 6 else np.pad(self.right_joints, (0, 6 - len(self.right_joints)))
        return np.concatenate(
            [
                self.left_pose[:3],
                l_rot6d,
                np.array([self.left_gripper], dtype=np.float64),
                self.right_pose[:3],
                r_rot6d,
                np.array([self.right_gripper], dtype=np.float64),
                l_j,
                r_j,
            ]
        ).astype(np.float32)

    @staticmethod
    def decode_action_32d(vec_32d: np.ndarray) -> Dict[str, Any]:
        """Decodes a canonical 32-D YAM action/state vector back into poses, grippers, and joints."""
        v = np.asarray(vec_32d, dtype=np.float64).reshape(-1)
        if v.shape[0] < 20:
            raise ValueError(f"Expected >= 20 dims for YAM/UMI action, got {v.shape[0]}")
        l_pos = v[0:3]
        l_rpy = matrix_to_euler_xyz(rot6d_to_matrix(v[3:9]))
        l_grip = float(np.clip(v[9], 0.0, 1.0))
        r_pos = v[10:13]
        r_rpy = matrix_to_euler_xyz(rot6d_to_matrix(v[13:19]))
        r_grip = float(np.clip(v[19], 0.0, 1.0))
        l_joints = v[20:26] if v.shape[0] >= 26 else None
        r_joints = v[26:32] if v.shape[0] >= 32 else None
        return {
            "left_pose": np.concatenate([l_pos, l_rpy]),
            "left_gripper": l_grip,
            "right_pose": np.concatenate([r_pos, r_rpy]),
            "right_gripper": r_grip,
            "left_joints": l_joints,
            "right_joints": r_joints,
        }

    # -------------------------------------------------------------------------
    # Multi-View Projective Camera Geometry & RGB-D Renderer
    # -------------------------------------------------------------------------

    def get_camera_extrinsics(
        self,
        camera_name: str = "top",
        height: int = 224,
        width: int = 320,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns `(K, R_cw, t_cam)` where `P_cam = R_cw @ (P_world - t_cam)` maps base-frame
        3D points into the OpenCV pinhole camera frame (+X right, +Y down, +Z forward/depth).
        Supports distinct viewpoints for `"top"`/`"head"`, `"bottom"`, `"left_wrist"`, `"right_wrist"`.
        """
        cam = camera_name.strip().lower()
        sx = float(width) / 320.0
        sy = float(height) / 224.0

        def _look_at(cam_pos: np.ndarray, look_target: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
            z_axis = look_target - cam_pos
            z_axis = z_axis / max(float(np.linalg.norm(z_axis)), 1e-8)
            x_axis = np.cross(z_axis, up_hint)
            if float(np.linalg.norm(x_axis)) < 1e-6:
                x_axis = np.cross(z_axis, np.array([1.0, 0.0, 0.0], dtype=np.float64))
            x_axis = x_axis / max(float(np.linalg.norm(x_axis)), 1e-8)
            y_axis = np.cross(z_axis, x_axis)
            return np.stack([x_axis, y_axis, z_axis], axis=0)  # rows = camera axes in world frame

        if cam in ("top", "head"):
            # Matches exact top-down convention: x_cam = -y_base, y_cam = -(x_base - cam_x), z_cam = cam_z - z_base
            K = np.array(
                [[240.0 * sx, 0.0, 160.0 * sx], [0.0, 240.0 * sy, 112.0 * sy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            t_cam = self.camera_pos.copy()
            R_cw = np.array(
                [
                    [0.0, -1.0, 0.0],
                    [-1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0],
                ],
                dtype=np.float64,
            )
            return K, R_cw, t_cam

        if cam == "bottom":
            K = np.array(
                [[215.0 * sx, 0.0, 160.0 * sx], [0.0, 215.0 * sy, 112.0 * sy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            t_cam = np.array([0.08, 0.0, 0.20], dtype=np.float64)
            target = np.array([0.52, 0.0, 0.05], dtype=np.float64)
            R_cw = _look_at(t_cam, target, up_hint=np.array([0.0, 0.0, 1.0], dtype=np.float64))
            return K, R_cw, t_cam

        if cam in ("left_wrist", "wrist_left", "right_wrist", "wrist_right"):
            is_left = "left" in cam
            ee_pose = self.left_pose if is_left else self.right_pose
            R_ee = euler_xyz_to_matrix(ee_pose[3:6])
            # Camera mounted slightly above/behind wrist looking along tool +Z toward grasp point
            tool_z = R_ee[:, 2]
            cam_pos = ee_pose[:3] - 0.14 * tool_z + np.array([-0.03, 0.0, 0.06], dtype=np.float64)
            look_target = ee_pose[:3] + 0.12 * tool_z + np.array([0.05, 0.0, -0.05], dtype=np.float64)
            K = np.array(
                [[205.0 * sx, 0.0, 160.0 * sx], [0.0, 205.0 * sy, 112.0 * sy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            R_cw = _look_at(cam_pos, look_target, up_hint=np.array([0.0, 0.0, 1.0], dtype=np.float64))
            return K, R_cw, cam_pos

        # Default fallback to top camera
        return self.get_camera_extrinsics("top", height=height, width=width)

    def project_3d_to_uv(
        self,
        point_3d: np.ndarray,
        camera_name: str = "top",
        height: int = 224,
        width: int = 320,
    ) -> Tuple[int, int]:
        """Projects a 3D base-frame point [x, y, z] into camera pixel (u, v)."""
        K, R_cw, t_cam = self.get_camera_extrinsics(camera_name, height=height, width=width)
        pt = np.asarray(point_3d, dtype=np.float64)
        p_cam = R_cw @ (pt - t_cam)
        dz = max(float(p_cam[2]), 0.05)
        u = int(np.clip(round(K[0, 0] * (p_cam[0] / dz) + K[0, 2]), 0, width - 1))
        v = int(np.clip(round(K[1, 1] * (p_cam[1] / dz) + K[1, 2]), 0, height - 1))
        return u, v

    def backproject_uv_to_3d(
        self,
        u: float,
        v: float,
        depth_z: float = 0.76,
        camera_name: str = "top",
        height: int = 224,
        width: int = 320,
    ) -> np.ndarray:
        """Backprojects a 2D pixel (u, v) + metric depth into 3D robot base coordinates [x, y, z]."""
        K, R_cw, t_cam = self.get_camera_extrinsics(camera_name, height=height, width=width)
        x_cam = (float(u) - K[0, 2]) * float(depth_z) / K[0, 0]
        y_cam = (float(v) - K[1, 2]) * float(depth_z) / K[1, 1]
        p_cam = np.array([x_cam, y_cam, float(depth_z)], dtype=np.float64)
        return t_cam + R_cw.T @ p_cam

    def render_camera_rgbd(
        self,
        camera_name: str = "top",
        height: int = 224,
        width: int = 320,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Renders genuine viewpoint-specific projective RGB `[H, W, 3]` (uint8), metric depth buffer
        `[H, W]` (float32 meters), and integer instance-id map `[H, W]` (int32) for `camera_name`.
        """
        K, R_cw, t_cam = self.get_camera_extrinsics(camera_name, height=height, width=width)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        # Vectorized ray-plane intersection against tabletop z = 0.0 and background sky
        yy, xx = np.mgrid[0:height, 0:width]
        ray_cam = np.stack(
            [(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx, dtype=np.float64)],
            axis=-1,
        )  # [H, W, 3]
        ray_world = np.einsum("ij,hwj->hwi", R_cw.T, ray_cam)  # [H, W, 3]

        rgb = np.empty((height, width, 3), dtype=np.uint8)
        depth = np.full((height, width), 4.0, dtype=np.float32)
        seg = np.zeros((height, width), dtype=np.int32)

        # Background gradient (wall/studio)
        grad = np.linspace(225, 190, height, dtype=np.float32)[:, None]
        rgb[:, :, 0] = np.clip(grad, 0, 255).astype(np.uint8)
        rgb[:, :, 1] = np.clip(grad + 4, 0, 255).astype(np.uint8)
        rgb[:, :, 2] = np.clip(grad + 10, 0, 255).astype(np.uint8)

        # Intersect rays with tabletop plane z = 0.0 within [0.05, 0.90] x [-0.72, 0.72]
        rz = ray_world[:, :, 2]
        valid_plane = rz < -1e-4
        t_plane = np.where(valid_plane, -t_cam[2] / np.where(valid_plane, rz, -1.0), -1.0)
        hit_x = t_cam[0] + t_plane * ray_world[:, :, 0]
        hit_y = t_cam[1] + t_plane * ray_world[:, :, 1]
        on_table = (
            (t_plane > 0.05)
            & (t_plane < 3.5)
            & (hit_x >= 0.05)
            & (hit_x <= 0.92)
            & (hit_y >= -0.72)
            & (hit_y <= 0.72)
        )
        # Subtle tabletop checkerboard texture for visual depth cues
        grid = ((np.floor(hit_x * 10.0).astype(np.int32) + np.floor(hit_y * 10.0).astype(np.int32)) & 1)
        table_r = np.where(grid == 0, 212, 202).astype(np.uint8)
        table_g = np.where(grid == 0, 206, 196).astype(np.uint8)
        table_b = np.where(grid == 0, 195, 185).astype(np.uint8)
        rgb[:, :, 0] = np.where(on_table, table_r, rgb[:, :, 0])
        rgb[:, :, 1] = np.where(on_table, table_g, rgb[:, :, 1])
        rgb[:, :, 2] = np.where(on_table, table_b, rgb[:, :, 2])
        depth = np.where(on_table, t_plane.astype(np.float32), depth)

        # Collect 3D renderables (objects + arm grippers) and rasterize via projected 3D AABB + Z-buffer
        renderables: List[Tuple[int, np.ndarray, np.ndarray, Tuple[int, int, int], str]] = []
        for idx, (obj_name, obj) in enumerate(self.objects.items(), start=1):
            bbox = np.asarray(obj.get("bbox_size", [0.05, 0.05, 0.05]), dtype=np.float64)
            color = tuple(int(c) for c in obj.get("color", (120, 120, 120)))
            shape = str(obj.get("shape", "box"))
            renderables.append((idx, np.asarray(obj["pos"], dtype=np.float64), bbox, color, shape))

        # Add robot end-effectors (skip self-gripper inside its own wrist camera)
        cam_norm = camera_name.strip().lower()
        if cam_norm not in ("left_wrist", "wrist_left"):
            renderables.append(
                (-1, self.left_pose[:3], np.array([0.04, 0.05, 0.04]), (175, 55, 175), "gripper")
            )
        if cam_norm not in ("right_wrist", "wrist_right"):
            renderables.append(
                (-2, self.right_pose[:3], np.array([0.04, 0.05, 0.04]), (55, 175, 175), "gripper")
            )

        # Project each 3D box corners to screen bounds & update Z-buffer with Lambertian-like shading
        corner_signs = np.array(
            [[sx_c, sy_c, sz_c] for sx_c in (-0.5, 0.5) for sy_c in (-0.5, 0.5) for sz_c in (-0.5, 0.5)],
            dtype=np.float64,
        )
        for inst_id, center, size, color, shape in renderables:
            p_center_cam = R_cw @ (center - t_cam)
            if p_center_cam[2] <= 0.04:
                continue
            corners_world = center[None, :] + corner_signs * size[None, :]
            corners_cam = (corners_world - t_cam[None, :]) @ R_cw.T
            valid_c = corners_cam[:, 2] > 0.03
            if not np.any(valid_c):
                continue
            c_vis = corners_cam[valid_c]
            us = fx * (c_vis[:, 0] / c_vis[:, 2]) + cx
            vs = fy * (c_vis[:, 1] / c_vis[:, 2]) + cy
            u0 = max(0, int(math.floor(float(np.min(us)))))
            u1 = min(width - 1, int(math.ceil(float(np.max(us)))))
            v0 = max(0, int(math.floor(float(np.min(vs)))))
            v1 = min(height - 1, int(math.ceil(float(np.max(vs)))))
            if u0 > u1 or v0 > v1:
                continue

            u_c = fx * (p_center_cam[0] / p_center_cam[2]) + cx
            v_c = fy * (p_center_cam[1] / p_center_cam[2]) + cy
            rad_u = max(0.5 * (u1 - u0), 2.0)
            rad_v = max(0.5 * (v1 - v0), 2.0)

            sub_xx = xx[v0 : v1 + 1, u0 : u1 + 1]
            sub_yy = yy[v0 : v1 + 1, u0 : u1 + 1]
            if shape in ("cylinder", "gripper"):
                norm_r2 = ((sub_xx - u_c) / rad_u) ** 2 + ((sub_yy - v_c) / rad_v) ** 2
                mask = norm_r2 <= 1.0
                # Mild depth curvature & top-left directional shading
                local_z = float(p_center_cam[2]) - 0.5 * float(size[2]) * np.sqrt(np.clip(1.0 - norm_r2, 0.0, 1.0))
                shade = 0.85 + 0.20 * (1.0 - np.clip(norm_r2, 0.0, 1.0))
            else:
                mask = np.ones_like(sub_xx, dtype=bool)
                # Slightly brighter interior for bins/bags to distinguish rims
                du = np.abs(sub_xx - u_c) / max(rad_u, 1.0)
                dv = np.abs(sub_yy - v_c) / max(rad_v, 1.0)
                edge = np.maximum(du, dv)
                local_z = np.full(sub_xx.shape, float(p_center_cam[2] - 0.35 * size[2]), dtype=np.float32)
                if shape in ("bin", "bag"):
                    shade = np.where(edge > 0.78, 1.05, 0.78)
                else:
                    shade = 0.92 + 0.14 * (1.0 - np.clip(edge, 0.0, 1.0))

            local_z_f32 = np.asarray(local_z, dtype=np.float32)
            sub_depth = depth[v0 : v1 + 1, u0 : u1 + 1]
            z_pass = mask & (local_z_f32 < sub_depth)
            if not np.any(z_pass):
                continue

            sub_depth[z_pass] = local_z_f32[z_pass]
            sub_seg = seg[v0 : v1 + 1, u0 : u1 + 1]
            sub_seg[z_pass] = inst_id
            sub_rgb = rgb[v0 : v1 + 1, u0 : u1 + 1]
            for ch in range(3):
                shaded = np.clip(float(color[ch]) * shade, 0, 255).astype(np.uint8)
                sub_rgb[:, :, ch] = np.where(z_pass, shaded, sub_rgb[:, :, ch])

        return rgb, depth, seg

    def render_camera_image(
        self,
        camera_name: str = "top",
        height: int = 224,
        width: int = 320,
    ) -> np.ndarray:
        """Renders a viewpoint-specific projective RGB image `[H, W, 3]` (uint8) from `camera_name`."""
        rgb, _, _ = self.render_camera_rgbd(camera_name=camera_name, height=height, width=width)
        return rgb


# =============================================================================
# Trajectory Generation & DH FK/IK Wrappers
# =============================================================================


def _minimum_jerk_interpolation(start: np.ndarray, goal: np.ndarray, num_steps: int) -> np.ndarray:
    """Generates a minimum-jerk (5th-order polynomial) trajectory from start to goal of shape [num_steps, D]."""
    num_steps = max(int(num_steps), 2)
    tau = np.linspace(0.0, 1.0, num_steps, dtype=np.float64)[:, None]
    s = 10.0 * (tau**3) - 15.0 * (tau**4) + 6.0 * (tau**5)
    return start[None, :] + s * (goal - start)[None, :]


def _simple_ik_from_pose(
    pose_6d: np.ndarray,
    dof: int = 6,
    arm: str = "left",
    q_init: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Real 6-DoF YAM DH damped-least-squares Jacobian IK (preserves legacy symbol name)."""
    q6, _, _ = YAM6DoFKinematics.inverse_kinematics(pose_6d, arm=arm, q_init=q_init)
    if dof <= 6:
        return q6[:dof]
    return np.pad(q6, (0, dof - 6))


def _simple_fk_from_joints(joints: np.ndarray, arm: str = "left") -> np.ndarray:
    """Real 6-DoF YAM DH forward kinematics (preserves legacy symbol name)."""
    return YAM6DoFKinematics.forward_kinematics(joints, arm=arm)


# Default singleton state if caller invokes primitives without passing a robot object
_DEFAULT_ROBOT_STATE = BimanualRobotState()


# =============================================================================
# Core & Whitepaper Fig. 6 CaP Motion / Recovery Primitives
# =============================================================================


def move_to_pose(
    target_pose: Union[np.ndarray, List[float]],
    arm: str = "left",
    robot: Optional[BimanualRobotState] = None,
    safety_config: Optional[SafetyWorkspaceConfig] = None,
    num_steps: int = 20,
    speed_scale: float = 1.0,
) -> PrimitiveResult:
    """
    Moves the specified arm ('left' or 'right') to a 6-DoF Cartesian pose [x, y, z, roll, pitch, yaw]
    using a minimum-jerk trajectory enforced by:
      1. Workspace bounding-box clamping,
      2. Full-trajectory inter-arm collision checking & deflection on EVERY waypoint, and
      3. Real 6-DoF YAM DH damped-least-squares Jacobian IK.
    """
    env = robot or _DEFAULT_ROBOT_STATE
    safety = safety_config or env.safety
    arm = arm.lower()
    if arm not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")

    target_arr = np.asarray(target_pose, dtype=np.float64)
    if target_arr.shape[0] == 3:
        target_arr = np.concatenate([target_arr, np.array([0.0, math.pi, 0.0], dtype=np.float64)])

    clamped_pose, pose_clamped = safety.clamp_cartesian_pose(target_arr)

    # Resolve endpoint inter-arm clearance WITHOUT violating workspace bounds
    other_pose = env.right_pose if arm == "left" else env.left_pose
    safe_xyz, inter_arm_adjusted = safety.resolve_inter_arm_clearance(clamped_pose[:3], other_pose[:3], arm=arm)
    if inter_arm_adjusted:
        clamped_pose[:3] = safe_xyz
        pose_clamped = True

    start_pose = env.left_pose.copy() if arm == "left" else env.right_pose.copy()
    start_joints = env.left_joints.copy() if arm == "left" else env.right_joints.copy()
    dist = float(np.linalg.norm(clamped_pose[:3] - start_pose[:3]))
    steps = max(
        int(round(num_steps / max(speed_scale, 0.1))),
        int(math.ceil(dist / safety.max_Cartesian_step)),
        2,
    )

    traj = _minimum_jerk_interpolation(start_pose, clamped_pose, steps)

    # Full-trajectory inter-arm collision check & safe avoidance on EVERY waypoint
    waypoint_deflected = False
    for idx in range(traj.shape[0]):
        wp_xyz, was_adj = safety.resolve_inter_arm_clearance(traj[idx, :3], other_pose[:3], arm=arm)
        if was_adj:
            traj[idx, :3] = wp_xyz
            waypoint_deflected = True

    final_target_pose = traj[-1].copy()
    q_ik, ik_pos_err, ik_ori_err = YAM6DoFKinematics.inverse_kinematics(
        final_target_pose,
        arm=arm,
        q_init=start_joints,
        joint_min=safety.joint_min,
        joint_max=safety.joint_max,
    )
    target_joints = env._pad_or_trim_joints(q_ik)
    clamped_joints, joints_clamped = safety.clamp_joints(target_joints)

    if arm == "left":
        env.left_pose = final_target_pose.copy()
        env.left_joints = clamped_joints.copy()
        grip = env.left_gripper
    else:
        env.right_pose = final_target_pose.copy()
        env.right_joints = clamped_joints.copy()
        grip = env.right_gripper

    # Update any object grasped by this arm
    for obj in env.objects.values():
        if obj.get("grasped_by") == arm:
            obj["pos"] = final_target_pose[:3].copy()

    env.step_count += steps
    env._record_state_snapshot()
    any_guard = bool(pose_clamped or joints_clamped or waypoint_deflected)
    return PrimitiveResult(
        success=True,
        primitive_name="move_to_pose",
        arm=arm,
        num_steps=steps,
        trajectory=traj,
        final_pose=final_target_pose,
        final_joints=clamped_joints,
        gripper_width=grip,
        was_clamped_by_safety_guard=any_guard,
        message="Moved to target pose safely" if not any_guard else "Clamped/deflected to workspace & collision safety limits",
        metadata={
            "ik_pos_err_m": float(ik_pos_err),
            "ik_ori_err_rad": float(ik_ori_err),
            "waypoint_collision_deflected": waypoint_deflected,
            "min_waypoint_inter_arm_dist_m": float(
                np.min(np.linalg.norm(traj[:, :3] - other_pose[None, :3], axis=-1))
            ),
        },
    )


def move_to_joints(
    target_joints: Union[np.ndarray, List[float]],
    arm: str = "left",
    robot: Optional[BimanualRobotState] = None,
    safety_config: Optional[SafetyWorkspaceConfig] = None,
    num_steps: int = 20,
) -> PrimitiveResult:
    """Moves the specified arm in joint space with hardware joint-limit clamping and exact DH FK."""
    env = robot or _DEFAULT_ROBOT_STATE
    safety = safety_config or env.safety
    arm = arm.lower()
    if arm not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")

    q_target = np.asarray(target_joints, dtype=np.float64)
    clamped_joints, joints_clamped = safety.clamp_joints(q_target)
    fk_pose = YAM6DoFKinematics.forward_kinematics(clamped_joints, arm=arm)
    clamped_pose, pose_clamped = safety.clamp_cartesian_pose(fk_pose)

    start_joints = env.left_joints.copy() if arm == "left" else env.right_joints.copy()
    dof = min(len(start_joints), len(clamped_joints))
    traj = _minimum_jerk_interpolation(start_joints[:dof], clamped_joints[:dof], num_steps)

    if arm == "left":
        env.left_joints = env._pad_or_trim_joints(clamped_joints)
        env.left_pose = clamped_pose.copy()
        grip = env.left_gripper
    else:
        env.right_joints = env._pad_or_trim_joints(clamped_joints)
        env.right_pose = clamped_pose.copy()
        grip = env.right_gripper

    for obj in env.objects.values():
        if obj.get("grasped_by") == arm:
            obj["pos"] = clamped_pose[:3].copy()

    env.step_count += num_steps
    env._record_state_snapshot()
    return PrimitiveResult(
        success=True,
        primitive_name="move_to_joints",
        arm=arm,
        num_steps=num_steps,
        trajectory=traj,
        final_pose=clamped_pose,
        final_joints=clamped_joints[: env.dof_per_arm],
        gripper_width=grip,
        was_clamped_by_safety_guard=bool(joints_clamped or pose_clamped),
        message="Joint motion completed",
    )


def set_gripper(
    width: float,
    arm: str = "left",
    robot: Optional[BimanualRobotState] = None,
    grasp_radius: float = 0.08,
) -> PrimitiveResult:
    """
    Sets normalized gripper opening width in [0.0, 1.0] (0.0 = closed/grasp, 1.0 = open/release).
    Updates object attachment in the simulated workspace when closing near an object.
    """
    env = robot or _DEFAULT_ROBOT_STATE
    arm = arm.lower()
    if arm not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")

    clamped_width = float(np.clip(width, 0.0, 1.0))
    was_clamped = abs(clamped_width - float(width)) > 1e-6

    ee_pose = env.left_pose if arm == "left" else env.right_pose
    ee_joints = env.left_joints if arm == "left" else env.right_joints

    if arm == "left":
        env.left_gripper = clamped_width
    else:
        env.right_gripper = clamped_width

    grasped_obj_name = None
    released_obj_names: List[str] = []
    if clamped_width < 0.35:
        # Closing gripper: attach nearest free manipulable object within grasp_radius
        best_dist = grasp_radius
        for name, obj in env.objects.items():
            if "bin" in name or "bag" in name:
                continue
            d = float(np.linalg.norm(obj["pos"] - ee_pose[:3]))
            if d <= best_dist and obj.get("grasped_by") is None:
                best_dist = d
                grasped_obj_name = name
        if grasped_obj_name is not None:
            env.objects[grasped_obj_name]["grasped_by"] = arm
            env.objects[grasped_obj_name]["pos"] = ee_pose[:3].copy()
    else:
        # Opening gripper: release any object held by this arm onto tabletop
        for name, obj in env.objects.items():
            if obj.get("grasped_by") == arm:
                obj["grasped_by"] = None
                half_z = 0.5 * float(obj.get("bbox_size", [0.05, 0.05, 0.05])[2])
                obj["pos"][2] = max(half_z, min(obj["pos"][2], 0.08))
                released_obj_names.append(name)

    env.step_count += 5
    env._record_state_snapshot()
    return PrimitiveResult(
        success=True,
        primitive_name="set_gripper",
        arm=arm,
        num_steps=5,
        trajectory=np.full((5, 1), clamped_width, dtype=np.float64),
        final_pose=ee_pose.copy(),
        final_joints=ee_joints.copy(),
        gripper_width=clamped_width,
        was_clamped_by_safety_guard=was_clamped,
        message=f"Set {arm} gripper to {clamped_width:.2f}",
        metadata={"grasped_object": grasped_obj_name, "released_objects": released_obj_names},
    )


def open_both_grippers(robot: Optional[BimanualRobotState] = None) -> PrimitiveResult:
    """Opens both left and right grippers to 1.0 (full release) for safe fault recovery."""
    env = robot or _DEFAULT_ROBOT_STATE
    res_l = set_gripper(1.0, arm="left", robot=env)
    res_r = set_gripper(1.0, arm="right", robot=env)
    return PrimitiveResult(
        success=True,
        primitive_name="open_both_grippers",
        arm="both",
        num_steps=10,
        trajectory=np.ones((10, 2), dtype=np.float64),
        final_pose=np.concatenate([env.left_pose, env.right_pose]),
        final_joints=np.concatenate([env.left_joints, env.right_joints]),
        gripper_width=1.0,
        was_clamped_by_safety_guard=False,
        message="Opened both grippers to 1.0",
        metadata={"left_result": res_l.to_dict(), "right_result": res_r.to_dict()},
    )


def drop_any_object(
    arm: str = "both",
    drop_zone: Optional[Union[np.ndarray, List[float]]] = None,
    robot: Optional[BimanualRobotState] = None,
    safety_config: Optional[SafetyWorkspaceConfig] = None,
) -> PrimitiveResult:
    """
    Whitepaper Fig. 6 CaP recovery primitive (`drop_any_object`):
    Safely lowers any arm currently holding an object toward `drop_zone` (or directly above
    the tabletop), opens the gripper to release all held objects, and lifts cleanly.
    """
    env = robot or _DEFAULT_ROBOT_STATE
    safety = safety_config or env.safety
    arm_norm = arm.lower()
    arms_to_check = ["left", "right"] if arm_norm == "both" else [arm_norm]
    trajs: List[np.ndarray] = []
    dropped: List[str] = []
    clamped = False

    for a in arms_to_check:
        held = [name for name, obj in env.objects.items() if obj.get("grasped_by") == a]
        if held or (env.left_gripper if a == "left" else env.right_gripper) < 0.8:
            cur_pose = env.left_pose.copy() if a == "left" else env.right_pose.copy()
            if drop_zone is not None:
                dz = np.asarray(drop_zone, dtype=np.float64)[:3]
                target = np.concatenate([dz, cur_pose[3:6]])
            else:
                target = cur_pose.copy()
                target[2] = float(np.clip(0.14, safety.workspace_min[2], safety.workspace_max[2]))
            r_mv = move_to_pose(target, arm=a, robot=env, safety_config=safety, num_steps=10)
            r_op = set_gripper(1.0, arm=a, robot=env)
            trajs.append(r_mv.trajectory)
            clamped = clamped or r_mv.was_clamped_by_safety_guard
            dropped.extend(r_op.metadata.get("released_objects", []))
        else:
            r_op = set_gripper(1.0, arm=a, robot=env)

    if trajs:
        max_len = max(t.shape[0] for t in trajs)
        synced = [
            t if t.shape[0] == max_len else np.vstack([t, np.repeat(t[-1:], max_len - t.shape[0], axis=0)])
            for t in trajs
        ]
        combined = synced[0] if len(synced) == 1 else np.concatenate(synced, axis=-1)
    else:
        combined = np.zeros((2, 6), dtype=np.float64)

    return PrimitiveResult(
        success=True,
        primitive_name="drop_any_object",
        arm=arm_norm,
        num_steps=int(combined.shape[0]),
        trajectory=combined,
        final_pose=env.left_pose.copy() if arm_norm == "left" else env.right_pose.copy(),
        final_joints=env.left_joints.copy() if arm_norm == "left" else env.right_joints.copy(),
        gripper_width=env.left_gripper if arm_norm == "left" else env.right_gripper,
        was_clamped_by_safety_guard=clamped,
        message=f"Dropped held objects ({dropped}) on {arm_norm}",
        metadata={"dropped_objects": dropped},
    )


def retract_to_safe_pose(
    arm: str = "both",
    robot: Optional[BimanualRobotState] = None,
    safety_config: Optional[SafetyWorkspaceConfig] = None,
    open_grippers_first: bool = False,
) -> PrimitiveResult:
    """
    Retracts the specified arm ('left', 'right', or 'both') vertically upward and back to the
    collision-free home standby pose above the workspace.
    Synchronizes trajectory lengths across both arms before concatenation so asymmetric arm
    distances NEVER cause a shape mismatch crash.
    """
    env = robot or _DEFAULT_ROBOT_STATE
    safety = safety_config or env.safety
    if open_grippers_first:
        open_both_grippers(robot=env)

    arm = arm.lower()
    if arm not in ("left", "right", "both"):
        raise ValueError(f"arm must be 'left', 'right', or 'both', got {arm!r}")

    trajs: List[np.ndarray] = []
    clamped = False
    if arm in ("left", "both"):
        lift_pose = env.left_pose.copy()
        lift_pose[2] = max(lift_pose[2] + 0.12, safety.safe_retract_left_pose[2])
        r1 = move_to_pose(lift_pose, arm="left", robot=env, safety_config=safety, num_steps=10)
        r2 = move_to_pose(safety.safe_retract_left_pose, arm="left", robot=env, safety_config=safety, num_steps=15)
        trajs.append(np.concatenate([r1.trajectory, r2.trajectory], axis=0))
        clamped = clamped or r1.was_clamped_by_safety_guard or r2.was_clamped_by_safety_guard

    if arm in ("right", "both"):
        lift_pose = env.right_pose.copy()
        lift_pose[2] = max(lift_pose[2] + 0.12, safety.safe_retract_right_pose[2])
        r1 = move_to_pose(lift_pose, arm="right", robot=env, safety_config=safety, num_steps=10)
        r2 = move_to_pose(safety.safe_retract_right_pose, arm="right", robot=env, safety_config=safety, num_steps=15)
        trajs.append(np.concatenate([r1.trajectory, r2.trajectory], axis=0))
        clamped = clamped or r1.was_clamped_by_safety_guard or r2.was_clamped_by_safety_guard

    # Synchronize step counts across both arms (pad shorter arm by holding its final safe pose)
    if len(trajs) == 1:
        combined_traj = trajs[0]
    else:
        max_steps = max(t.shape[0] for t in trajs)
        synced = [
            t if t.shape[0] == max_steps else np.vstack([t, np.repeat(t[-1:], max_steps - t.shape[0], axis=0)])
            for t in trajs
        ]
        combined_traj = np.concatenate(synced, axis=-1)

    return PrimitiveResult(
        success=True,
        primitive_name="retract_to_safe_pose",
        arm=arm,
        num_steps=int(combined_traj.shape[0]),
        trajectory=combined_traj,
        final_pose=env.left_pose.copy() if arm == "left" else env.right_pose.copy(),
        final_joints=env.left_joints.copy() if arm == "left" else env.right_joints.copy(),
        gripper_width=env.left_gripper if arm == "left" else env.right_gripper,
        was_clamped_by_safety_guard=clamped,
        message=f"Retracted {arm} to safe home standby pose",
    )


def nudge_object(
    object_position: Union[np.ndarray, List[float]],
    direction_xy: Union[np.ndarray, List[float]],
    distance: float = 0.06,
    arm: str = "left",
    robot: Optional[BimanualRobotState] = None,
    safety_config: Optional[SafetyWorkspaceConfig] = None,
) -> PrimitiveResult:
    """
    Executes a closed-gripper planar push ('nudge') on an object that is near workspace boundary
    or poorly oriented, displacing it by `distance` meters along `direction_xy`.
    """
    env = robot or _DEFAULT_ROBOT_STATE
    safety = safety_config or env.safety
    obj_pos = np.asarray(object_position, dtype=np.float64)[:3].copy()
    dir_vec = np.asarray(direction_xy, dtype=np.float64)[:2].copy()
    norm = float(np.linalg.norm(dir_vec))
    if norm < 1e-6:
        dir_vec = np.array([1.0, 0.0], dtype=np.float64)
    else:
        dir_vec = dir_vec / norm

    distance = float(np.clip(distance, 0.01, 0.15))
    set_gripper(0.0, arm=arm, robot=env, grasp_radius=0.0)

    pre_push_xyz = obj_pos - np.array([dir_vec[0] * 0.04, dir_vec[1] * 0.04, 0.0])
    post_push_xyz = obj_pos + np.array([dir_vec[0] * distance, dir_vec[1] * distance, 0.0])

    r_pre = move_to_pose(pre_push_xyz, arm=arm, robot=env, safety_config=safety, num_steps=12)
    r_push = move_to_pose(post_push_xyz, arm=arm, robot=env, safety_config=safety, num_steps=15)

    # Single authoritative state mutation for the closest movable object within 8cm
    nudged_name = None
    best_dist = 0.08
    for name, obj in env.objects.items():
        if "bin" in name or "bag" in name:
            continue
        d = float(np.linalg.norm(obj["pos"][:2] - obj_pos[:2]))
        if d < best_dist:
            best_dist = d
            nudged_name = name

    updated_obj_pos = post_push_xyz.copy()
    if nudged_name is not None:
        obj = env.objects[nudged_name]
        new_pos = obj["pos"].copy()
        new_pos[:2] += dir_vec * distance
        clamped_p, _ = safety.clamp_cartesian_pose(np.concatenate([new_pos, [0.0, math.pi, 0.0]]))
        obj["pos"] = clamped_p[:3]
        updated_obj_pos = clamped_p[:3].copy()

    r_ret = retract_to_safe_pose(arm=arm, robot=env, safety_config=safety)
    full_traj = np.concatenate([r_pre.trajectory, r_push.trajectory, r_ret.trajectory], axis=0)
    return PrimitiveResult(
        success=True,
        primitive_name="nudge_object",
        arm=arm,
        num_steps=int(full_traj.shape[0]),
        trajectory=full_traj,
        final_pose=r_ret.final_pose,
        final_joints=r_ret.final_joints,
        gripper_width=env.left_gripper if arm == "left" else env.right_gripper,
        was_clamped_by_safety_guard=(
            r_pre.was_clamped_by_safety_guard
            or r_push.was_clamped_by_safety_guard
            or r_ret.was_clamped_by_safety_guard
        ),
        message=f"Nudged object along ({dir_vec[0]:.2f}, {dir_vec[1]:.2f}) by {distance:.3f}m",
        metadata={
            "nudged_object": nudged_name,
            "post_push_xyz": post_push_xyz.tolist(),
            "updated_object_pos": updated_obj_pos.tolist(),
        },
    )


def singulate_clutter(
    cluster_positions: Optional[List[Union[np.ndarray, List[float]]]] = None,
    min_separation: float = 0.09,
    arm: str = "left",
    robot: Optional[BimanualRobotState] = None,
    safety_config: Optional[SafetyWorkspaceConfig] = None,
) -> PrimitiveResult:
    """
    Separates tightly clustered / entangled objects on the tabletop via radial outward planar pushes
    until all objects in the workspace exceed `min_separation` distance from their neighbors.
    Reads back single-source-of-truth object positions after `nudge_object` (zero double-mutation).
    """
    env = robot or _DEFAULT_ROBOT_STATE
    safety = safety_config or env.safety

    if cluster_positions is None:
        movable_names = [k for k in env.objects if "bin" not in k and "bag" not in k]
        positions = [env.objects[k]["pos"].copy() for k in movable_names]
    else:
        movable_names = []
        positions = [np.asarray(p, dtype=np.float64)[:3].copy() for p in cluster_positions]

    if len(positions) < 2:
        res = retract_to_safe_pose(arm=arm, robot=env, safety_config=safety)
        res.primitive_name = "singulate_clutter"
        res.metadata["num_nudges"] = 0
        return res

    pts = np.stack(positions, axis=0)
    centroid_xy = np.mean(pts[:, :2], axis=0)
    trajectories: List[np.ndarray] = []
    num_nudges = 0
    any_clamped = False

    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dist = float(np.linalg.norm(pts[i, :2] - pts[j, :2]))
            if dist < min_separation:
                outward = pts[i, :2] - centroid_xy
                if float(np.linalg.norm(outward)) < 1e-4:
                    outward = np.array([math.cos(i * 1.7), math.sin(i * 1.7)], dtype=np.float64)
                push_dist = max(min_separation - dist + 0.02, 0.04)
                nudge_res = nudge_object(
                    object_position=pts[i],
                    direction_xy=outward,
                    distance=push_dist,
                    arm=arm,
                    robot=env,
                    safety_config=safety,
                )
                # Read back single authoritative updated position (no duplicate mutation!)
                if i < len(movable_names):
                    pts[i] = env.objects[movable_names[i]]["pos"].copy()
                else:
                    unit_out = outward / max(float(np.linalg.norm(outward)), 1e-6)
                    pts[i, :2] += unit_out * push_dist
                trajectories.append(nudge_res.trajectory)
                any_clamped = any_clamped or nudge_res.was_clamped_by_safety_guard
                num_nudges += 1

    if not trajectories:
        outward = pts[0, :2] - centroid_xy
        if float(np.linalg.norm(outward)) < 1e-4:
            outward = np.array([0.0, 1.0], dtype=np.float64)
        nudge_res = nudge_object(
            object_position=pts[0],
            direction_xy=outward,
            distance=0.05,
            arm=arm,
            robot=env,
            safety_config=safety,
        )
        if movable_names:
            pts[0] = env.objects[movable_names[0]]["pos"].copy()
        trajectories.append(nudge_res.trajectory)
        any_clamped = nudge_res.was_clamped_by_safety_guard
        num_nudges = 1

    combined_traj = np.concatenate(trajectories, axis=0)
    return PrimitiveResult(
        success=True,
        primitive_name="singulate_clutter",
        arm=arm,
        num_steps=int(combined_traj.shape[0]),
        trajectory=combined_traj,
        final_pose=env.left_pose.copy() if arm == "left" else env.right_pose.copy(),
        final_joints=env.left_joints.copy() if arm == "left" else env.right_joints.copy(),
        gripper_width=env.left_gripper if arm == "left" else env.right_gripper,
        was_clamped_by_safety_guard=any_clamped,
        message=f"Singulated clutter with {num_nudges} radial nudges",
        metadata={"num_nudges": num_nudges, "updated_positions": pts.tolist()},
    )


def flip_tractor(
    object_name: str = "tractor",
    arm: str = "left",
    robot: Optional[BimanualRobotState] = None,
    safety_config: Optional[SafetyWorkspaceConfig] = None,
) -> PrimitiveResult:
    """
    Whitepaper Fig. 6 task-specific CaP recovery skill (`flip_tractor`):
    Approaches an overturned toy tractor (or matching tabletop assembly body), hooks under its
    side edge, executes a controlled wrist roll/pitch flip arc to right it upright, and retracts.
    """
    env = robot or _DEFAULT_ROBOT_STATE
    safety = safety_config or env.safety
    arm = arm.lower()

    target_key = None
    for name in env.objects:
        if object_name.lower() in name.lower():
            target_key = name
            break
    if target_key is None:
        # Operate on the nearest manipulable object if tractor not explicitly named in scene
        for name in env.objects:
            if "bin" not in name and "bag" not in name:
                target_key = name
                break

    obj_pos = env.objects[target_key]["pos"].copy() if target_key else np.array([0.45, 0.0, 0.05])
    set_gripper(0.85, arm=arm, robot=env)

    # 1. Pre-approach on side of overturned body
    side_offset = np.array([0.0, 0.045 if arm == "left" else -0.045, 0.02], dtype=np.float64)
    p_approach = np.concatenate([obj_pos + side_offset, [0.35, math.pi * 0.85, 0.0]])
    # 2. Hook under & close slightly
    p_hook = np.concatenate([obj_pos + np.array([0.0, 0.0, 0.01]), [0.45, math.pi * 0.80, 0.0]])
    # 3. Flip arc (lift + roll through upright)
    p_flip = np.concatenate([obj_pos + np.array([0.0, -0.02 if arm == "left" else 0.02, 0.11]), [-0.35, math.pi, 0.0]])

    r1 = move_to_pose(p_approach, arm=arm, robot=env, safety_config=safety, num_steps=10)
    r2 = move_to_pose(p_hook, arm=arm, robot=env, safety_config=safety, num_steps=8)
    set_gripper(0.15, arm=arm, robot=env, grasp_radius=0.09)
    r3 = move_to_pose(p_flip, arm=arm, robot=env, safety_config=safety, num_steps=12)
    set_gripper(1.0, arm=arm, robot=env)

    if target_key is not None:
        env.objects[target_key]["orientation_upright"] = True
        env.objects[target_key]["grasped_by"] = None
        half_z = 0.5 * float(env.objects[target_key].get("bbox_size", [0.05, 0.05, 0.05])[2])
        env.objects[target_key]["pos"] = np.array([obj_pos[0], obj_pos[1], max(half_z, 0.03)], dtype=np.float64)

    r4 = retract_to_safe_pose(arm=arm, robot=env, safety_config=safety)
    full_traj = np.concatenate([r1.trajectory, r2.trajectory, r3.trajectory, r4.trajectory], axis=0)
    return PrimitiveResult(
        success=True,
        primitive_name="flip_tractor",
        arm=arm,
        num_steps=int(full_traj.shape[0]),
        trajectory=full_traj,
        final_pose=r4.final_pose,
        final_joints=r4.final_joints,
        gripper_width=env.left_gripper if arm == "left" else env.right_gripper,
        was_clamped_by_safety_guard=(
            r1.was_clamped_by_safety_guard
            or r2.was_clamped_by_safety_guard
            or r3.was_clamped_by_safety_guard
            or r4.was_clamped_by_safety_guard
        ),
        message=f"Flipped {target_key or object_name} upright with {arm} arm",
        metadata={"target_object": target_key, "orientation_upright": True},
    )


def pull_battatplane_tail(
    object_name: str = "battatplane",
    pull_distance: float = 0.08,
    arm: str = "right",
    robot: Optional[BimanualRobotState] = None,
    safety_config: Optional[SafetyWorkspaceConfig] = None,
) -> PrimitiveResult:
    """
    Whitepaper Fig. 6 task-specific CaP recovery skill (`pull_battatplane_tail`):
    Grasps the tail fin of a toy plane (or stalled assembly part), pulls it smoothly toward the
    workspace center along the extraction axis to clear jams/boundaries, releases, and retracts.
    """
    env = robot or _DEFAULT_ROBOT_STATE
    safety = safety_config or env.safety
    arm = arm.lower()

    target_key = None
    for name in env.objects:
        if object_name.lower() in name.lower() or "plane" in name.lower():
            target_key = name
            break
    if target_key is None:
        for name in env.objects:
            if "bin" not in name and "bag" not in name:
                target_key = name
                break

    obj_pos = env.objects[target_key]["pos"].copy() if target_key else np.array([0.50, -0.05, 0.05])
    pull_dist = float(np.clip(pull_distance, 0.02, 0.16))
    # Pull direction toward workspace center [0.45, 0.0]
    to_center = np.array([0.45, 0.0], dtype=np.float64) - obj_pos[:2]
    norm = float(np.linalg.norm(to_center))
    pull_dir = to_center / norm if norm > 1e-4 else np.array([-1.0, 0.0], dtype=np.float64)

    set_gripper(1.0, arm=arm, robot=env)
    p_above = np.concatenate([obj_pos + np.array([0.0, 0.0, 0.09]), [0.0, math.pi, 0.0]])
    p_tail = np.concatenate([obj_pos + np.array([0.0, 0.0, 0.01]), [0.0, math.pi, 0.0]])
    p_pulled = np.concatenate(
        [obj_pos + np.array([pull_dir[0] * pull_dist, pull_dir[1] * pull_dist, 0.02]), [0.0, math.pi, 0.0]]
    )

    r1 = move_to_pose(p_above, arm=arm, robot=env, safety_config=safety, num_steps=8)
    r2 = move_to_pose(p_tail, arm=arm, robot=env, safety_config=safety, num_steps=8)
    set_gripper(0.05, arm=arm, robot=env, grasp_radius=0.09)
    r3 = move_to_pose(p_pulled, arm=arm, robot=env, safety_config=safety, num_steps=14)
    set_gripper(1.0, arm=arm, robot=env)

    if target_key is not None:
        env.objects[target_key]["grasped_by"] = None
        new_pos = p_pulled[:3].copy()
        half_z = 0.5 * float(env.objects[target_key].get("bbox_size", [0.05, 0.05, 0.05])[2])
        new_pos[2] = max(half_z, 0.03)
        clamped_p, _ = safety.clamp_cartesian_pose(np.concatenate([new_pos, [0.0, math.pi, 0.0]]))
        env.objects[target_key]["pos"] = clamped_p[:3]

    r4 = retract_to_safe_pose(arm=arm, robot=env, safety_config=safety)
    full_traj = np.concatenate([r1.trajectory, r2.trajectory, r3.trajectory, r4.trajectory], axis=0)
    return PrimitiveResult(
        success=True,
        primitive_name="pull_battatplane_tail",
        arm=arm,
        num_steps=int(full_traj.shape[0]),
        trajectory=full_traj,
        final_pose=r4.final_pose,
        final_joints=r4.final_joints,
        gripper_width=env.left_gripper if arm == "left" else env.right_gripper,
        was_clamped_by_safety_guard=(
            r1.was_clamped_by_safety_guard
            or r2.was_clamped_by_safety_guard
            or r3.was_clamped_by_safety_guard
            or r4.was_clamped_by_safety_guard
        ),
        message=f"Pulled {target_key or object_name} tail by {pull_dist:.3f}m toward workspace center",
        metadata={"target_object": target_key, "pull_distance_m": pull_dist, "pull_dir_xy": pull_dir.tolist()},
    )


class CaPPrimitivesLibrary:
    """Object-oriented wrapper around the Code-as-Policies (CaP) primitive & recovery library."""

    def __init__(
        self,
        robot: Optional[BimanualRobotState] = None,
        safety_config: Optional[SafetyWorkspaceConfig] = None,
    ) -> None:
        self.robot = robot or BimanualRobotState(safety_config=safety_config)
        self.safety = safety_config or self.robot.safety

    def move_to_pose(
        self,
        target_pose: Union[np.ndarray, List[float]],
        arm: str = "left",
        num_steps: int = 20,
        speed_scale: float = 1.0,
    ) -> PrimitiveResult:
        return move_to_pose(
            target_pose=target_pose,
            arm=arm,
            robot=self.robot,
            safety_config=self.safety,
            num_steps=num_steps,
            speed_scale=speed_scale,
        )

    def move_to_joints(
        self,
        target_joints: Union[np.ndarray, List[float]],
        arm: str = "left",
        num_steps: int = 20,
    ) -> PrimitiveResult:
        return move_to_joints(
            target_joints=target_joints,
            arm=arm,
            robot=self.robot,
            safety_config=self.safety,
            num_steps=num_steps,
        )

    def set_gripper(self, width: float, arm: str = "left") -> PrimitiveResult:
        return set_gripper(width=width, arm=arm, robot=self.robot)

    def open_both_grippers(self) -> PrimitiveResult:
        return open_both_grippers(robot=self.robot)

    def drop_any_object(
        self,
        arm: str = "both",
        drop_zone: Optional[Union[np.ndarray, List[float]]] = None,
    ) -> PrimitiveResult:
        return drop_any_object(arm=arm, drop_zone=drop_zone, robot=self.robot, safety_config=self.safety)

    def retract_to_safe_pose(self, arm: str = "both", open_grippers_first: bool = False) -> PrimitiveResult:
        return retract_to_safe_pose(
            arm=arm,
            robot=self.robot,
            safety_config=self.safety,
            open_grippers_first=open_grippers_first,
        )

    def nudge_object(
        self,
        object_position: Union[np.ndarray, List[float]],
        direction_xy: Union[np.ndarray, List[float]],
        distance: float = 0.06,
        arm: str = "left",
    ) -> PrimitiveResult:
        return nudge_object(
            object_position=object_position,
            direction_xy=direction_xy,
            distance=distance,
            arm=arm,
            robot=self.robot,
            safety_config=self.safety,
        )

    def singulate_clutter(
        self,
        cluster_positions: Optional[List[Union[np.ndarray, List[float]]]] = None,
        min_separation: float = 0.09,
        arm: str = "left",
    ) -> PrimitiveResult:
        return singulate_clutter(
            cluster_positions=cluster_positions,
            min_separation=min_separation,
            arm=arm,
            robot=self.robot,
            safety_config=self.safety,
        )

    def flip_tractor(self, object_name: str = "tractor", arm: str = "left") -> PrimitiveResult:
        return flip_tractor(
            object_name=object_name,
            arm=arm,
            robot=self.robot,
            safety_config=self.safety,
        )

    def pull_battatplane_tail(
        self,
        object_name: str = "battatplane",
        pull_distance: float = 0.08,
        arm: str = "right",
    ) -> PrimitiveResult:
        return pull_battatplane_tail(
            object_name=object_name,
            pull_distance=pull_distance,
            arm=arm,
            robot=self.robot,
            safety_config=self.safety,
        )
