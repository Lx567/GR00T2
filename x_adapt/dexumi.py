"""Sec. B.3, B.4, E.6 — DexUMI Force-Compliant Exoskeleton & WAM-Native Inpainting.

Implements:
1. Eq. (1) — Fingertip Force EMA & Jacobian Torque Projection:
     f_i,t <- EMA(f_i,t),  f_i,t = 0 if ||f_i,t|| < 0.1 N
     tau_t = B^T sum_{i=1}^5 J_i(q_t)^T f_{i,t}
2. Eq. (2) — Adaptive Compliance Policy (ACP) Stiffness Modulation:
     K_eff = s_acp(tau_t) * k_p
     s_acp decreases linearly from 1.0 to s_min = 0.3 as ||tau_t|| increases from
     tau_low = 0.1 N*m to tau_high = 0.4 N*m.
3. Eq. (3) — Virtual Position Target Encoding:
     a_t = q_t + Delta_q_t,  where Delta_q_t = clip(K_eff^{-1} tau_t, -1.0 rad, +1.0 rad)
   Supports both Torque Prediction Mode and ACP Virtual Target Mode.
4. Eq. (9) — WAM-Native Inpainting via Feathered Green-Mask Corruption (Sec. B.3.3):
     x_tilde = x + alpha * (c(x) - x),  alpha = G_sigma * M_t in [0, 1]
   with HSV segmentation, morphological opening/closing, 5-frame (+/-2) temporal majority
   voting, width-scaled Gaussian feathering (sigma = 6 px at W = 640 px), and HSV/luminance
   corruption c(x).
5. DexUMI (16-DoF XHAND1) -> Dexter (22-DoF Sharpa) Transfer (Sec. B.4):
   - 31 deg wrist camera pitch homography reprojection.
   - FK-to-IK fingertip pose retargeting from 16-DoF XHAND1 to 22-DoF Sharpa.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from groot2.x_adapt.retargeting import Sharpa22DoFRetargeter, SharpaHandSpec


@dataclass
class XHAND1KinematicSpec:
    """Kinematic specification for the 16-DoF XHAND1 dexterous hand (Sec. B.3 & B.4).

    DoF layout (16 active DoFs, plus passive coupled DIP joints -> 20 total kinematic joints):
      - Thumb  (4 active DoF, indices 0..3):  [cmc_abd, cmc_flex, mcp_flex, ip_flex]
      - Index  (3 active DoF, indices 4..6):  [mcp_abd, mcp_flex, pip_flex] (+ coupled dip_flex = 0.75 * pip_flex)
      - Middle (3 active DoF, indices 7..9):  [mcp_abd, mcp_flex, pip_flex] (+ coupled dip_flex = 0.75 * pip_flex)
      - Ring   (3 active DoF, indices 10..12): [mcp_abd, mcp_flex, pip_flex] (+ coupled dip_flex = 0.75 * pip_flex)
      - Pinky  (3 active DoF, indices 13..15): [mcp_abd, mcp_flex, pip_flex] (+ coupled dip_flex = 0.75 * pip_flex)
    """

    num_active_dof: int = 16
    num_full_dof: int = 20
    dip_coupling_ratio: float = 0.75
    finger_link_lengths: Dict[str, Tuple[float, float, float]] = field(
        default_factory=lambda: {
            "thumb": (0.036, 0.030, 0.025),
            "index": (0.040, 0.025, 0.019),
            "middle": (0.043, 0.027, 0.020),
            "ring": (0.039, 0.025, 0.019),
            "pinky": (0.033, 0.020, 0.016),
        }
    )
    finger_base_positions: Dict[str, np.ndarray] = field(
        default_factory=lambda: {
            "thumb": np.array([0.026, -0.021, 0.030], dtype=np.float64),
            "index": np.array([0.030, -0.011, 0.080], dtype=np.float64),
            "middle": np.array([0.032, 0.004, 0.083], dtype=np.float64),
            "ring": (np.array([0.029, 0.018, 0.078], dtype=np.float64)),
            "pinky": (np.array([0.025, 0.031, 0.070], dtype=np.float64)),
        }
    )


class XHAND1Kinematics:
    """Analytical forward kinematics and 3D fingertip geometric Jacobians J_i(q) for 16-DoF XHAND1."""

    FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")

    def __init__(self, spec: Optional[XHAND1KinematicSpec] = None) -> None:
        self.spec = spec or XHAND1KinematicSpec()
        self.B_matrix = self._build_active_selection_matrix()

    def _build_active_selection_matrix(self) -> np.ndarray:
        """Build active-joint selection/coupling matrix B in R^{20 x 16} (or identity R^{16 x 16}).

        Maps 16 active joint velocities dq_active to 20 full joint velocities dq_full = B @ dq_active,
        so active joint torques are tau_active = B^T @ tau_full (Eq. 1).
        """
        B = np.zeros((20, 16), dtype=np.float64)
        # Thumb: 4 active -> 4 full (indices 0..3)
        for j in range(4):
            B[j, j] = 1.0
        # 4 non-thumb fingers: each has 3 active DoFs (abd, mcp, pip) and 1 coupled dip = ratio * pip
        c = self.spec.dip_coupling_ratio
        for f_idx in range(4):
            full_base = 4 + f_idx * 4
            act_base = 4 + f_idx * 3
            B[full_base + 0, act_base + 0] = 1.0  # mcp_abd
            B[full_base + 1, act_base + 1] = 1.0  # mcp_flex
            B[full_base + 2, act_base + 2] = 1.0  # pip_flex
            B[full_base + 3, act_base + 2] = c    # coupled dip_flex
        return B

    def expand_active_to_full_joints(self, q_active: np.ndarray) -> np.ndarray:
        """Expand 16-DoF active joint angles to 20-DoF full joint angles via B."""
        q_a = np.asarray(q_active, dtype=np.float64).reshape(16)
        return self.B_matrix @ q_a

    def forward_kinematics_finger(self, finger: str, q_full: np.ndarray) -> np.ndarray:
        """Compute 4 keypoints [base, joint1, joint2, tip] (4, 3) in wrist frame for one finger."""
        q_f = np.asarray(q_full, dtype=np.float64).reshape(20)
        base = self.spec.finger_base_positions[finger]
        l1, l2, l3 = self.spec.finger_link_lengths[finger]

        f_idx = self.FINGER_NAMES.index(finger)
        offset = f_idx * 4
        abd, j1, j2, j3 = q_f[offset : offset + 4]

        ca, sa = np.cos(abd), np.sin(abd)
        if finger == "thumb":
            u_axial = np.array([0.3 * sa, -sa, ca], dtype=np.float64)
            u_axial = u_axial / (np.linalg.norm(u_axial) + 1e-9)
            u_flex = np.array([ca, 0.3 * sa, -0.3 * sa], dtype=np.float64)
            u_flex = u_flex - np.dot(u_flex, u_axial) * u_axial
            u_flex = u_flex / (np.linalg.norm(u_flex) + 1e-9)
        else:
            u_axial = np.array([0.0, sa, ca], dtype=np.float64)
            u_flex = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        t1 = j1
        t2 = j1 + j2
        t3 = j1 + j2 + j3
        p1 = base + l1 * (np.cos(t1) * u_axial + np.sin(t1) * u_flex)
        p2 = p1 + l2 * (np.cos(t2) * u_axial + np.sin(t2) * u_flex)
        p3 = p2 + l3 * (np.cos(t3) * u_axial + np.sin(t3) * u_flex)
        return np.stack([base, p1, p2, p3], axis=0)

    def forward_kinematics(self, q_active: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute all 5 finger keypoint chains {finger: (4, 3)} from 16-DoF active joint vector."""
        q_full = self.expand_active_to_full_joints(q_active)
        return {f: self.forward_kinematics_finger(f, q_full) for f in self.FINGER_NAMES}

    def compute_fingertip_jacobians(self, q_active: np.ndarray) -> List[np.ndarray]:
        """Compute the 5 fingertip linear Jacobians J_i(q_t) in R^{3 x 20} (full joint space)."""
        q_full = self.expand_active_to_full_joints(q_active)
        jacobians: List[np.ndarray] = []

        for f_idx, finger in enumerate(self.FINGER_NAMES):
            J_i = np.zeros((3, 20), dtype=np.float64)
            l1, l2, l3 = self.spec.finger_link_lengths[finger]
            offset = f_idx * 4
            abd, j1, j2, j3 = q_full[offset : offset + 4]

            ca, sa = np.cos(abd), np.sin(abd)
            if finger == "thumb":
                u_axial = np.array([0.3 * sa, -sa, ca], dtype=np.float64)
                u_axial = u_axial / (np.linalg.norm(u_axial) + 1e-9)
                u_flex = np.array([ca, 0.3 * sa, -0.3 * sa], dtype=np.float64)
                u_flex = u_flex - np.dot(u_flex, u_axial) * u_axial
                u_flex = u_flex / (np.linalg.norm(u_flex) + 1e-9)
                du_axial_dabd = np.array([0.3 * ca, -ca, -sa], dtype=np.float64)
                du_flex_dabd = np.array([-sa, 0.3 * ca, -0.3 * ca], dtype=np.float64)
            else:
                u_axial = np.array([0.0, sa, ca], dtype=np.float64)
                u_flex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                du_axial_dabd = np.array([0.0, ca, -sa], dtype=np.float64)
                du_flex_dabd = np.zeros(3, dtype=np.float64)

            t1 = j1
            t2 = j1 + j2
            t3 = j1 + j2 + j3
            c1, s1 = np.cos(t1), np.sin(t1)
            c2, s2 = np.cos(t2), np.sin(t2)
            c3, s3 = np.cos(t3), np.sin(t3)

            axial_len = l1 * c1 + l2 * c2 + l3 * c3
            flex_len = l1 * s1 + l2 * s2 + l3 * s3

            dp_dabd = axial_len * du_axial_dabd + flex_len * du_flex_dabd
            dp_dt3 = l3 * (-s3 * u_axial + c3 * u_flex)
            dp_dt2 = l2 * (-s2 * u_axial + c2 * u_flex) + dp_dt3
            dp_dt1 = l1 * (-s1 * u_axial + c1 * u_flex) + dp_dt2

            J_i[:, offset + 0] = dp_dabd
            J_i[:, offset + 1] = dp_dt1
            J_i[:, offset + 2] = dp_dt2
            J_i[:, offset + 3] = dp_dt3
            jacobians.append(J_i)

        return jacobians


class FingertipForceTorqueProjector:
    """Eq. (1) — Fingertip Force EMA Filtering, 0.1 N Deadband, and Jacobian Torque Projection.

    Mathematical equations (Sec. B.3.2, Eq. 1):
      1. Exponential Moving Average (EMA) filter on raw 3D fingertip contact forces f_{i,t} in R^3:
             f_ema_{i,t} = alpha_ema * f_{i,t} + (1 - alpha_ema) * f_ema_{i,t-1}
      2. Deadband thresholding at 0.1 N:
             f_tilde_{i,t} = f_ema_{i,t}  if ||f_ema_{i,t}||_2 >= 0.1 N  else  0
      3. Active joint torque projection via fingertip Jacobians J_i(q_t) and selection matrix B:
             tau_t = B^T sum_{i=1}^5 J_i(q_t)^T f_tilde_{i,t}
    """

    DEADBAND_NEWTONS: float = 0.1

    def __init__(
        self,
        kinematics: Optional[XHAND1Kinematics] = None,
        ema_alpha: float = 0.4,
        deadband_newtons: float = DEADBAND_NEWTONS,
    ) -> None:
        self.kinematics = kinematics or XHAND1Kinematics()
        self.ema_alpha = float(ema_alpha)
        self.deadband_newtons = float(deadband_newtons)
        self._ema_state: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Reset internal EMA filter state."""
        self._ema_state = None

    def filter_forces(self, raw_forces: np.ndarray) -> np.ndarray:
        """Apply EMA filter and 0.1 N deadband to 5 fingertip 3D force vectors (shape [5, 3] or [T, 5, 3])."""
        forces = np.asarray(raw_forces, dtype=np.float64)
        if forces.ndim == 2:
            if self._ema_state is None:
                self._ema_state = forces.copy()
            else:
                self._ema_state = self.ema_alpha * forces + (1.0 - self.ema_alpha) * self._ema_state
            filtered = self._ema_state.copy()
            norms = np.linalg.norm(filtered, axis=-1, keepdims=True)
            filtered = np.where(norms < self.deadband_newtons, 0.0, filtered)
            return filtered

        # Sequence [T, 5, 3]
        T = forces.shape[0]
        out = np.zeros_like(forces)
        for t in range(T):
            out[t] = self.filter_forces(forces[t])
        return out

    def project_torques(
        self,
        q_active: np.ndarray,
        raw_forces: np.ndarray,
        jacobians_override: Optional[List[np.ndarray]] = None,
        B_override: Optional[np.ndarray] = None,
        apply_ema: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute Eq. (1): tau_t = B^T sum_{i=1}^5 J_i(q_t)^T f_{i,t}.

        Returns:
            tau_t: (16,) active joint torque vector in N*m.
            filtered_forces: (5, 3) EMA-filtered and deadband-thresholded fingertip forces in N.
        """
        if apply_ema:
            f_filt = self.filter_forces(raw_forces)
        else:
            f_raw = np.asarray(raw_forces, dtype=np.float64).reshape(5, 3)
            norms = np.linalg.norm(f_raw, axis=-1, keepdims=True)
            f_filt = np.where(norms < self.deadband_newtons, 0.0, f_raw)

        jacobians = jacobians_override if jacobians_override is not None else self.kinematics.compute_fingertip_jacobians(q_active)
        B = B_override if B_override is not None else self.kinematics.B_matrix

        tau_full = np.zeros(jacobians[0].shape[1], dtype=np.float64)
        for i in range(5):
            tau_full += jacobians[i].T @ f_filt[i]

        tau_t = B.T @ tau_full
        return tau_t, f_filt


class AdaptiveCompliancePolicy:
    """Eq. (2) & Eq. (3) — Adaptive Compliance Policy (ACP) Stiffness Modulation & Virtual Target Encoding.

    Equations (Sec. B.3.2):
      - Eq. (2) Stiffness Modulation:
          K_eff = s_acp(tau_t) * k_p
        where s_acp(tau_t) decreases linearly from 1.0 down to s_min = 0.3 as ||tau_t||
        increases from tau_low = 0.1 N*m to tau_high = 0.4 N*m:
          s_acp(tau_t) = clip(1.0 - (1.0 - s_min) * (||tau_t|| - tau_low) / (tau_high - tau_low), s_min, 1.0)
      - Eq. (3) Virtual Position Target Encoding:
          a_t = q_t + Delta_q_t,   Delta_q_t = clip(K_eff^{-1} tau_t, -1.0 rad, +1.0 rad)
    """

    S_MIN: float = 0.3
    TAU_LOW: float = 0.1
    TAU_HIGH: float = 0.4
    DELTA_Q_CLIP_RAD: float = 1.0

    def __init__(
        self,
        k_p: Union[float, np.ndarray] = 1.5,
        k_d: Union[float, np.ndarray] = 0.05,
        s_min: float = S_MIN,
        tau_low: float = TAU_LOW,
        tau_high: float = TAU_HIGH,
        delta_q_clip: float = DELTA_Q_CLIP_RAD,
        mode: Literal["virtual_target", "torque_prediction"] = "virtual_target",
    ) -> None:
        self.k_p = k_p
        self.k_d = k_d
        self.s_min = float(s_min)
        self.tau_low = float(tau_low)
        self.tau_high = float(tau_high)
        self.delta_q_clip = float(delta_q_clip)
        self.mode = mode

    def compute_s_acp(
        self,
        tau_t: Union[np.ndarray, torch.Tensor, float],
        per_joint: bool = False,
    ) -> Union[np.ndarray, torch.Tensor, float]:
        """Compute linear stiffness scaling factor s_acp(tau_t) in [0.3, 1.0] (Eq. 2)."""
        span = max(self.tau_high - self.tau_low, 1e-8)

        if isinstance(tau_t, torch.Tensor):
            tau_mag = tau_t.abs() if per_joint else torch.linalg.norm(tau_t, dim=-1, keepdim=True)
            frac = (tau_mag - self.tau_low) / span
            s_acp = 1.0 - (1.0 - self.s_min) * frac
            return torch.clamp(s_acp, min=self.s_min, max=1.0)

        tau_arr = np.asarray(tau_t, dtype=np.float64)
        if tau_arr.ndim == 0:
            tau_mag = np.abs(tau_arr)
        elif per_joint:
            tau_mag = np.abs(tau_arr)
        else:
            tau_mag = np.linalg.norm(tau_arr, axis=-1, keepdims=True)

        frac = (tau_mag - self.tau_low) / span
        s_acp = 1.0 - (1.0 - self.s_min) * frac
        s_clamped = np.clip(s_acp, self.s_min, 1.0)
        if tau_arr.ndim == 0:
            return float(s_clamped)
        return s_clamped

    def compute_effective_stiffness(
        self,
        tau_t: Union[np.ndarray, torch.Tensor],
        per_joint: bool = False,
    ) -> Union[np.ndarray, torch.Tensor]:
        """Compute K_eff = s_acp(tau_t) * k_p (Eq. 2)."""
        s_acp = self.compute_s_acp(tau_t, per_joint=per_joint)
        if isinstance(tau_t, torch.Tensor):
            kp = torch.as_tensor(self.k_p, dtype=tau_t.dtype, device=tau_t.device)
            return s_acp * kp
        return s_acp * np.asarray(self.k_p, dtype=np.float64)

    def encode_virtual_position_target(
        self,
        q_t: Union[np.ndarray, torch.Tensor],
        tau_t: Union[np.ndarray, torch.Tensor],
        per_joint_stiffness: bool = False,
    ) -> Tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
        """Compute Eq. (3): a_t = q_t + Delta_q_t, where Delta_q_t = clip(K_eff^{-1} tau_t, -1.0, +1.0).

        Returns:
            a_t: Virtual position target (same shape as q_t).
            delta_q_t: Clipped virtual joint displacement in [-1.0, +1.0] rad.
            K_eff: Effective stiffness used.
        """
        K_eff = self.compute_effective_stiffness(tau_t, per_joint=per_joint_stiffness)
        if isinstance(q_t, torch.Tensor):
            tau_tensor = torch.as_tensor(tau_t, dtype=q_t.dtype, device=q_t.device)
            delta_q = torch.clamp(tau_tensor / K_eff.clamp_min(1e-6), -self.delta_q_clip, self.delta_q_clip)
            a_t = q_t + delta_q
            return a_t, delta_q, K_eff

        q_arr = np.asarray(q_t, dtype=np.float64)
        tau_arr = np.asarray(tau_t, dtype=np.float64)
        k_safe = np.maximum(np.asarray(K_eff, dtype=np.float64), 1e-6)
        delta_q = np.clip(tau_arr / k_safe, -self.delta_q_clip, self.delta_q_clip)
        a_t = q_arr + delta_q
        return a_t, delta_q, K_eff

    def format_policy_action(
        self,
        q_t: np.ndarray,
        tau_t: np.ndarray,
        mode: Optional[Literal["virtual_target", "torque_prediction"]] = None,
    ) -> Dict[str, np.ndarray]:
        """Format action target for either Torque Prediction Mode or ACP Virtual Target Mode."""
        active_mode = mode or self.mode
        a_t, delta_q_t, K_eff = self.encode_virtual_position_target(q_t, tau_t)
        if active_mode == "torque_prediction":
            return {
                "mode": np.array(["torque_prediction"]),
                "q_target": np.asarray(q_t, dtype=np.float64),
                "tau_target": np.asarray(tau_t, dtype=np.float64),
                "K_eff": np.asarray(K_eff, dtype=np.float64),
                "action_vector": np.concatenate([np.asarray(q_t, dtype=np.float64), np.asarray(tau_t, dtype=np.float64)], axis=-1),
            }
        return {
            "mode": np.array(["virtual_target"]),
            "a_virtual_target": np.asarray(a_t, dtype=np.float64),
            "delta_q": np.asarray(delta_q_t, dtype=np.float64),
            "K_eff": np.asarray(K_eff, dtype=np.float64),
            "action_vector": np.asarray(a_t, dtype=np.float64),
        }

    def compute_hardware_motor_torque(
        self,
        q_measured: np.ndarray,
        dq_measured: np.ndarray,
        policy_output: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """Execute low-level joint Impedance / PD controller for either mode."""
        q_m = np.asarray(q_measured, dtype=np.float64)
        dq_m = np.asarray(dq_measured, dtype=np.float64)
        kd = np.asarray(self.k_d, dtype=np.float64)

        if "a_virtual_target" in policy_output:
            a_t = policy_output["a_virtual_target"]
            K_eff = policy_output["K_eff"]
            return K_eff * (a_t - q_m) - kd * dq_m

        q_des = policy_output["q_target"]
        tau_ff = policy_output["tau_target"]
        K_eff = policy_output["K_eff"]
        return K_eff * (q_des - q_m) - kd * dq_m + tau_ff


class WAMNativeGreenScreenInpainter:
    """Eq. (9) — WAM-Native Inpainting via Feathered Green-Mask Corruption (Sec. B.3.3).

    Eliminates expensive physical robot replay + SAM2 + ProPainter video inpainting by:
      1. Segmenting green-screen DexUMI exoskeleton regions in HSV space:
           H in [h_low, h_high] (default [0.22, 0.46] in normalized [0, 1] hue, i.e. 80-165 deg),
           S >= s_min, V >= v_min.
      2. Applying morphological opening (erosion -> dilation) and closing (dilation -> erosion)
         to remove speckle noise and fill small holes.
      3. Applying +/- 2-frame (5-frame window) temporal majority voting across video sequences
         to obtain clean binary mask M_t in {0, 1}.
      4. Blurring M_t with a 2D Gaussian kernel G_sigma (sigma = 6 px at 640 px width, scaled
         proportionally as sigma = 6.0 * (W / 640.0)) to produce soft feathering weights:
           alpha = G_sigma * M_t in [0, 1].
      5. Corrupting the input frame via Eq. (9):
           x_tilde = x + alpha * (c(x) - x)
         where c(x) rotates HSV hue out of the green band (+U[0.30, 0.70] mod 1.0),
         scales saturation by U[0.1, 1.2], scales value by U[0.2, 1.15], and adds spatial
         luminance noise, while supervising GR00T 2's future video target with clean frames.
    """

    REF_SIGMA_AT_640: float = 6.0
    REF_WIDTH: float = 640.0

    def __init__(
        self,
        hue_range: Tuple[float, float] = (0.22, 0.46),
        sat_min: float = 0.25,
        val_min: float = 0.18,
        morph_kernel_size: int = 3,
        temporal_window: int = 5,
    ) -> None:
        self.hue_range = hue_range
        self.sat_min = float(sat_min)
        self.val_min = float(val_min)
        self.morph_kernel_size = int(morph_kernel_size)
        self.temporal_window = int(temporal_window)

    @staticmethod
    def rgb_to_hsv_torch(rgb: torch.Tensor) -> torch.Tensor:
        """Differentiable/vectorized RGB in [0, 1] (..., 3, H, W) -> HSV in [0, 1] (..., 3, H, W)."""
        r, g, b = rgb[..., 0, :, :], rgb[..., 1, :, :], rgb[..., 2, :, :]
        maxc = torch.maximum(torch.maximum(r, g), b)
        minc = torch.minimum(torch.minimum(r, g), b)
        v = maxc
        deltac = maxc - minc
        s = torch.where(maxc > 1e-6, deltac / maxc.clamp_min(1e-6), torch.zeros_like(maxc))

        safe_delta = deltac.clamp_min(1e-6)
        rc = (maxc - r) / safe_delta
        gc = (maxc - g) / safe_delta
        bc = (maxc - b) / safe_delta

        h = torch.zeros_like(maxc)
        mask_r = (r == maxc) & (deltac > 1e-6)
        mask_g = (g == maxc) & (deltac > 1e-6) & (~mask_r)
        mask_b = (b == maxc) & (deltac > 1e-6) & (~mask_r) & (~mask_g)

        h = torch.where(mask_r, bc - gc, h)
        h = torch.where(mask_g, 2.0 + rc - bc, h)
        h = torch.where(mask_b, 4.0 + gc - rc, h)
        h = torch.remainder(h / 6.0, 1.0)
        return torch.stack([h, s, v], dim=-3)

    @staticmethod
    def hsv_to_rgb_torch(hsv: torch.Tensor) -> torch.Tensor:
        """Vectorized HSV in [0, 1] (..., 3, H, W) -> RGB in [0, 1] (..., 3, H, W)."""
        h, s, v = hsv[..., 0, :, :], hsv[..., 1, :, :], hsv[..., 2, :, :]
        h6 = torch.remainder(h, 1.0) * 6.0
        i = torch.floor(h6).to(torch.int64)
        f = h6 - i.to(hsv.dtype)
        p = v * (1.0 - s)
        q = v * (1.0 - s * f)
        t = v * (1.0 - s * (1.0 - f))
        i_mod = torch.remainder(i, 6)

        r = torch.zeros_like(v)
        g = torch.zeros_like(v)
        b = torch.zeros_like(v)

        for sector, (rv, gv, bv) in enumerate(
            [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
        ):
            m = i_mod == sector
            r = torch.where(m, rv, r)
            g = torch.where(m, gv, g)
            b = torch.where(m, bv, b)

        return torch.stack([r, g, b], dim=-3).clamp(0.0, 1.0)

    def _morphological_open_close(self, mask: torch.Tensor) -> torch.Tensor:
        """Apply morphological opening followed by closing using max_pool2d on [N, 1, H, W]."""
        k = self.morph_kernel_size
        if k <= 1:
            return mask
        pad = k // 2
        # Opening = erosion (-max_pool(-x)) then dilation (max_pool(x))
        eroded = -F.max_pool2d(-mask, kernel_size=k, stride=1, padding=pad)
        opened = F.max_pool2d(eroded, kernel_size=k, stride=1, padding=pad)
        # Closing = dilation then erosion
        dilated = F.max_pool2d(opened, kernel_size=k, stride=1, padding=pad)
        closed = -F.max_pool2d(-dilated, kernel_size=k, stride=1, padding=pad)
        return closed

    def _temporal_majority_vote(self, mask_seq: torch.Tensor) -> torch.Tensor:
        """Apply +/- 2-frame (5-frame window) temporal majority voting on [T, 1, H, W]."""
        T = mask_seq.shape[0]
        if T <= 1 or self.temporal_window <= 1:
            return mask_seq
        radius = self.temporal_window // 2  # 2 for 5-frame window
        voted = torch.zeros_like(mask_seq)
        for t in range(T):
            t_start = max(0, t - radius)
            t_end = min(T, t + radius + 1)
            window = mask_seq[t_start:t_end]
            voted[t] = (window.mean(dim=0) >= 0.5).to(mask_seq.dtype)
        return voted

    def compute_sigma_for_width(self, width: int) -> float:
        """Compute width-proportional Gaussian feathering sigma (6 px at 640 px width)."""
        return max(0.5, self.REF_SIGMA_AT_640 * (float(width) / self.REF_WIDTH))

    def _gaussian_feather(self, mask: torch.Tensor, width: int) -> torch.Tensor:
        """Blur binary mask M_t [N, 1, H, W] with separable 2D Gaussian G_sigma -> alpha in [0, 1]."""
        sigma = self.compute_sigma_for_width(width)
        radius = max(1, int(np.ceil(3.0 * sigma)))
        coords = torch.arange(-radius, radius + 1, dtype=mask.dtype, device=mask.device)
        kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
        kernel_1d = kernel_1d / kernel_1d.sum()

        k_h = kernel_1d.view(1, 1, -1, 1)
        k_w = kernel_1d.view(1, 1, 1, -1)

        padded_h = F.pad(mask, (0, 0, radius, radius), mode="reflect")
        blurred_h = F.conv2d(padded_h, k_h)
        padded_w = F.pad(blurred_h, (radius, radius, 0, 0), mode="reflect")
        alpha = F.conv2d(padded_w, k_w)
        return alpha.clamp(0.0, 1.0)

    def segment_and_feather(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute binary mask M_t and soft feathering weights alpha = G_sigma * M_t in [0, 1].

        Args:
            frames: RGB video tensor in [0, 1] of shape [T, 3, H, W] or [B, T, 3, H, W] or [3, H, W].

        Returns:
            binary_mask: M_t in {0, 1} of shape [..., 1, H, W]
            alpha: Feathered weights in [0, 1] of shape [..., 1, H, W]
        """
        orig_ndim = frames.ndim
        if orig_ndim == 3:
            frames = frames.unsqueeze(0).unsqueeze(0)  # [1, 1, 3, H, W]
        elif orig_ndim == 4:
            frames = frames.unsqueeze(0)  # [1, T, 3, H, W]

        B, T, C, H, W = frames.shape
        flat = frames.reshape(B * T, C, H, W)
        hsv = self.rgb_to_hsv_torch(flat)
        hue, sat, val = hsv[:, 0:1], hsv[:, 1:2], hsv[:, 2:3]

        raw_mask = (
            (hue >= self.hue_range[0])
            & (hue <= self.hue_range[1])
            & (sat >= self.sat_min)
            & (val >= self.val_min)
        ).to(frames.dtype)

        cleaned = self._morphological_open_close(raw_mask)
        cleaned_bt = cleaned.view(B, T, 1, H, W)
        voted_list = [self._temporal_majority_vote(cleaned_bt[b]) for b in range(B)]
        binary_mask = torch.stack(voted_list, dim=0).view(B * T, 1, H, W)

        alpha = self._gaussian_feather(binary_mask, width=W)

        binary_mask = binary_mask.view(B, T, 1, H, W)
        alpha = alpha.view(B, T, 1, H, W)
        if orig_ndim == 3:
            return binary_mask[0, 0], alpha[0, 0]
        if orig_ndim == 4:
            return binary_mask[0], alpha[0]
        return binary_mask, alpha

    def color_corrupt_c(
        self,
        x: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Apply HSV + spatial luminance corruption c(x) for Eq. (9):
        - Rotate HSV hue out of the green band (+U[0.30, 0.70] mod 1.0)
        - Scale saturation by U[0.1, 1.2]
        - Scale value by U[0.2, 1.15]
        - Add spatial luminance noise
        """
        orig_shape = x.shape
        flat = x.reshape(-1, 3, orig_shape[-2], orig_shape[-1])
        N, _, H, W = flat.shape
        device = flat.device
        dtype = flat.dtype

        hsv = self.rgb_to_hsv_torch(flat)
        hue_shift = torch.empty((N, 1, 1, 1), device=device, dtype=dtype).uniform_(0.30, 0.70, generator=generator)
        sat_scale = torch.empty((N, 1, 1, 1), device=device, dtype=dtype).uniform_(0.10, 1.20, generator=generator)
        val_scale = torch.empty((N, 1, 1, 1), device=device, dtype=dtype).uniform_(0.20, 1.15, generator=generator)

        # Low-frequency + pixel spatial luminance noise
        lum_noise_coarse = torch.empty((N, 1, max(1, H // 8), max(1, W // 8)), device=device, dtype=dtype).normal_(
            mean=0.0, std=0.08, generator=generator
        )
        lum_noise = F.interpolate(lum_noise_coarse, size=(H, W), mode="bilinear", align_corners=False)

        h_new = torch.remainder(hsv[:, 0:1] + hue_shift, 1.0)
        s_new = (hsv[:, 1:2] * sat_scale).clamp(0.0, 1.0)
        v_new = (hsv[:, 2:3] * val_scale + lum_noise).clamp(0.0, 1.0)

        c_rgb = self.hsv_to_rgb_torch(torch.cat([h_new, s_new, v_new], dim=1))
        return c_rgb.view(orig_shape)

    def corrupt_frames(
        self,
        x: Union[torch.Tensor, np.ndarray],
        clean_target_frames: Optional[Union[torch.Tensor, np.ndarray]] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Union[torch.Tensor, np.ndarray]]:
        """Apply Eq. (9): x_tilde = x + alpha * (c(x) - x).

        Args:
            x: Input RGB frames in [0, 1] (float) or [0, 255] (uint8), shape [T, 3, H, W],
               [B, T, 3, H, W], [3, H, W], or channels-last NumPy [..., H, W, 3].
            clean_target_frames: Optional clean robot/background frames used as future video
               prediction targets in GR00T 2 Flow Matching training.

        Returns:
            Dict with 'x_tilde', 'alpha', 'binary_mask', 'c_x', and 'future_video_target'.
        """
        is_numpy = isinstance(x, np.ndarray)
        if is_numpy:
            arr = np.asarray(x)
            is_uint8 = arr.dtype == np.uint8
            arr_f = arr.astype(np.float32) / (255.0 if is_uint8 else 1.0)
            tensor = torch.from_numpy(arr_f)
            # Convert channels-last [..., H, W, 3] to channels-first [..., 3, H, W]
            tensor = torch.movedim(tensor, -1, -3)
        else:
            tensor = x
            is_uint8 = tensor.dtype == torch.uint8
            tensor = tensor.float() / (255.0 if is_uint8 else 1.0)

        binary_mask, alpha = self.segment_and_feather(tensor)
        c_x = self.color_corrupt_c(tensor, generator=generator)

        # Eq. (9): x_tilde = x + alpha * (c(x) - x)
        x_tilde = (tensor + alpha * (c_x - tensor)).clamp(0.0, 1.0)

        if clean_target_frames is not None:
            if isinstance(clean_target_frames, np.ndarray):
                t_clean = torch.from_numpy(clean_target_frames.astype(np.float32))
                if is_uint8:
                    t_clean = t_clean / 255.0
                future_target = torch.movedim(t_clean, -1, -3)
            else:
                future_target = clean_target_frames.float() / (255.0 if clean_target_frames.dtype == torch.uint8 else 1.0)
        else:
            future_target = tensor.clone()

        if is_numpy:
            x_tilde_np = torch.movedim(x_tilde, -3, -1).numpy()
            alpha_np = torch.movedim(alpha, -3, -1).numpy()
            mask_np = torch.movedim(binary_mask, -3, -1).numpy()
            cx_np = torch.movedim(c_x, -3, -1).numpy()
            target_np = torch.movedim(future_target, -3, -1).numpy()
            if is_uint8:
                x_tilde_np = np.clip(np.round(x_tilde_np * 255.0), 0, 255).astype(np.uint8)
            return {
                "x_tilde": x_tilde_np,
                "alpha": alpha_np,
                "binary_mask": mask_np,
                "c_x": cx_np,
                "future_video_target": target_np,
            }

        if is_uint8:
            x_tilde_out = (x_tilde * 255.0).round().clamp(0, 255).to(torch.uint8)
        else:
            x_tilde_out = x_tilde
        return {
            "x_tilde": x_tilde_out,
            "alpha": alpha,
            "binary_mask": binary_mask,
            "c_x": c_x,
            "future_video_target": future_target,
        }


class DexUMIToDexterTransfer:
    """DexUMI (16-DoF XHAND1) -> Dexter (22-DoF Sharpa) Cross-Hand Transfer (Sec. B.4).

    Implements:
      1. Wrist camera fronto-parallel plane homography reprojection accounting for the
         31 deg mounting pitch offset between XHAND1 and Sharpa wrist cameras:
             H = K_sharpa @ R_x(31 deg) @ K_xhand^{-1}
      2. FK-to-IK fingertip pose retargeting from 16-DoF XHAND1 kinematics to 22-DoF Sharpa
         kinematics via XHAND1Kinematics (FK) -> Sharpa22DoFRetargeter (Closed-Form Palm-Box IK).
    """

    PITCH_OFFSET_DEG: float = 31.0

    def __init__(
        self,
        pitch_offset_deg: float = PITCH_OFFSET_DEG,
        focal_px: float = 202.96,
        image_width: int = 320,
        image_height: int = 224,
        xhand_kinematics: Optional[XHAND1Kinematics] = None,
        sharpa_retargeter: Optional[Sharpa22DoFRetargeter] = None,
    ) -> None:
        self.pitch_offset_deg = float(pitch_offset_deg)
        self.focal_px = float(focal_px)
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.xhand_kinematics = xhand_kinematics or XHAND1Kinematics()
        self.sharpa_retargeter = sharpa_retargeter or Sharpa22DoFRetargeter()

        self.K = np.array(
            [
                [self.focal_px, 0.0, (self.image_width - 1) * 0.5],
                [0.0, self.focal_px, (self.image_height - 1) * 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.H_xhand_to_sharpa, self.sampling_grid = self._build_homography_and_grid()

    def _build_homography_and_grid(self) -> Tuple[np.ndarray, torch.Tensor]:
        pitch_rad = np.deg2rad(self.pitch_offset_deg)
        cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)
        R_pitch = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, cp, -sp],
                [0.0, sp, cp],
            ],
            dtype=np.float64,
        )
        # Forward homography mapping XHAND1 pixel homogeneous coords -> Sharpa pixel coords
        H_mat = self.K @ R_pitch @ np.linalg.inv(self.K)
        H_inv = np.linalg.inv(H_mat)

        W, H = self.image_width, self.image_height
        u = np.linspace(0.0, W - 1.0, W, dtype=np.float64)
        v = np.linspace(0.0, H - 1.0, H, dtype=np.float64)
        uu, vv = np.meshgrid(u, v)
        ones = np.ones_like(uu)
        pix_dst = np.stack([uu, vv, ones], axis=-1)  # (H, W, 3)

        src_h = pix_dst @ H_inv.T
        denom = np.where(np.abs(src_h[..., 2:3]) < 1e-6, 1e-6, src_h[..., 2:3])
        u_src = src_h[..., 0:1] / denom
        v_src = src_h[..., 1:2] / denom

        x_norm = (2.0 * u_src / max(W - 1, 1)) - 1.0
        y_norm = (2.0 * v_src / max(H - 1, 1)) - 1.0
        grid = np.concatenate([x_norm, y_norm], axis=-1).astype(np.float32)
        return H_mat, torch.from_numpy(grid)

    def warp_wrist_image(self, image: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
        """Reproject XHAND1 wrist camera image to Sharpa wrist camera view via 31-deg pitch homography."""
        if isinstance(image, np.ndarray):
            single = image.ndim == 3
            arr = image[None, ...] if single else image
            t = torch.from_numpy(arr.astype(np.float32)).permute(0, 3, 1, 2)
            B = t.shape[0]
            warped = F.grid_sample(
                t,
                self.sampling_grid.unsqueeze(0).expand(B, -1, -1, -1),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )
            out = warped.permute(0, 2, 3, 1).numpy().astype(image.dtype)
            return out[0] if single else out

        single = image.ndim == 3
        t = image.unsqueeze(0) if single else image
        B = t.shape[0]
        grid = self.sampling_grid.to(device=t.device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1, -1)
        warped = F.grid_sample(t.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=True).to(image.dtype)
        return warped.squeeze(0) if single else warped

    def retarget_q_xhand16_to_sharpa22(self, q_xhand16: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """FK-to-IK retargeting from 16-DoF XHAND1 joint angles to 22-DoF Sharpa joint angles."""
        q_x = np.asarray(q_xhand16, dtype=np.float64)
        if q_x.ndim == 1:
            fk_keypoints = self.xhand_kinematics.forward_kinematics(q_x)
            q_sharpa, _ = self.sharpa_retargeter.solve(fk_keypoints)
            return q_sharpa, fk_keypoints

        # Batch [T, 16]
        T = q_x.shape[0]
        q_sharpa_seq = np.zeros((T, 22), dtype=np.float64)
        last_fk: Dict[str, np.ndarray] = {}
        for t in range(T):
            last_fk = self.xhand_kinematics.forward_kinematics(q_x[t])
            q_sharpa_seq[t], _ = self.sharpa_retargeter.solve(last_fk)
        return q_sharpa_seq, last_fk
