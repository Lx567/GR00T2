"""
SONIC Whole-Body Motion Tokenizer & Controller (System 0) for Unitree G1 (Section 8.1 & Appendix H.1).

Implements:
1. `SONICMotionTokenizer`: Neural 1D temporal residual autoencoder that encodes/decodes
   29-DoF Unitree G1 whole-body motion trajectories (`q` + `dq` + root pelvis state) into
   compact 50 Hz SONIC latent motion tokens `z_sonic` (default 62-D + 2-D bimanual gripper = 64-D G1 action space).
2. `SONICWholeBodyController`: System 0 controller running on Jetson Orin NX @ 50 Hz decoding
   GR00T 2 Turbo's 80-step (1.6s) SONIC latent chunk into desired 29-DoF joint positions/velocities
   `(q_des, dq_des)` with Center-of-Mass (CoM) / Zero-Moment-Point (ZMP) ankle-hip balance stabilization,
   coupled to a 1000 Hz joint-space PD torque controller (`tau = K_p (q_des - q) + K_d (dq_des - dq)`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn


UNITREE_G1_JOINT_NAMES = (
    # Left leg (6 DoF)
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
    # Right leg (6 DoF)
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    # Waist / Torso (3 DoF)
    "waist_yaw",
    "waist_roll",
    "waist_pitch",
    # Left arm (7 DoF)
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "left_wrist_pitch",
    "left_wrist_yaw",
    # Right arm (7 DoF)
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "right_wrist_pitch",
    "right_wrist_yaw",
)


@dataclass
class UnitreeG1Config:
    """Kinematic and PD control parameters for the 29-DoF Unitree G1 humanoid."""

    num_body_dof: int = 29
    num_grippers: int = 2
    sonic_latent_dim: int = 62  # 62-D SONIC latent + 2-D grippers = 64-D G1 action space
    action_horizon: int = 80  # 1.6s @ 50 Hz
    sonic_hz: float = 50.0  # System 0 policy decoding rate (50 Hz)
    pd_hz: float = 1000.0  # Low-level actuator PD loop rate (1000 Hz, 20 substeps per SONIC step)
    com_nominal_height: float = 0.74  # Nominal standing pelvis height (m)
    torque_limit: float = 120.0  # Max actuator torque (N*m)

    def default_kp(self) -> np.ndarray:
        """Stiffness gains K_p for 29-DoF G1: stiffer legs/waist, compliant arms/wrists."""
        kp = np.zeros(self.num_body_dof, dtype=np.float64)
        kp[0:12] = [150.0, 150.0, 100.0, 200.0, 60.0, 40.0] * 2  # Legs
        kp[12:15] = [180.0, 150.0, 150.0]  # Waist
        kp[15:22] = [80.0, 80.0, 60.0, 60.0, 30.0, 30.0, 25.0]  # Left arm
        kp[22:29] = [80.0, 80.0, 60.0, 60.0, 30.0, 30.0, 25.0]  # Right arm
        return kp

    def default_kd(self) -> np.ndarray:
        """Damping gains K_d for 29-DoF G1."""
        kd = np.zeros(self.num_body_dof, dtype=np.float64)
        kd[0:12] = [4.0, 4.0, 3.0, 5.0, 2.0, 1.5] * 2  # Legs
        kd[12:15] = [5.0, 4.5, 4.5]  # Waist
        kd[15:22] = [2.5, 2.5, 2.0, 2.0, 1.0, 1.0, 0.8]  # Left arm
        kd[22:29] = [2.5, 2.5, 2.0, 2.0, 1.0, 1.0, 0.8]  # Right arm
        return kd

    def nominal_standing_pose(self) -> np.ndarray:
        """Nominal knee-bent balanced standing configuration for the 29-DoF Unitree G1."""
        q0 = np.zeros(self.num_body_dof, dtype=np.float64)
        # Left & right legs: slight hip pitch (-0.20), knee bend (+0.40), ankle pitch (-0.20)
        q0[0], q0[3], q0[4] = -0.20, 0.40, -0.20
        q0[6], q0[9], q0[10] = -0.20, 0.40, -0.20
        # Left & right arms: ready manipulation posture
        q0[15], q0[16], q0[18] = 0.25, 0.20, -0.55
        q0[22], q0[23], q0[25] = 0.25, -0.20, -0.55
        return q0


class SONICMotionTokenizer(nn.Module):
    """
    SONIC Whole-Body Motion Tokenizer & Decoder (System 0).

    Encodes 29-DoF whole-body joint trajectories `[B, T, 29]` (or `[B, T, 58]` with joint velocities)
    into compact latent tokens `z_sonic` `[B, T, D_latent]` at 50 Hz, and decodes `z_sonic`
    into desired whole-body joint positions `q_des` `[B, T, 29]` and velocities `dq_des` `[B, T, 29]`.
    """

    def __init__(
        self,
        num_dof: int = 29,
        latent_dim: int = 62,
        hidden_dim: int = 128,
        control_hz: float = 50.0,
    ) -> None:
        super().__init__()
        self.num_dof = num_dof
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.control_hz = control_hz
        self.dt = 1.0 / control_hz

        # Temporal Conv1d + MLP Encoder: maps [q, dq] (58-D) -> z_sonic (latent_dim)
        self.encoder_in = nn.Linear(num_dof * 2, hidden_dim)
        self.encoder_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.encoder_norm = nn.LayerNorm(hidden_dim)
        self.encoder_out = nn.Linear(hidden_dim, latent_dim)

        # Temporal Conv1d + Residual MLP Decoder: maps z_sonic (latent_dim) -> [delta_q, dq_des] (58-D)
        self.decoder_in = nn.Linear(latent_dim, hidden_dim)
        self.decoder_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.decoder_norm = nn.LayerNorm(hidden_dim)
        self.decoder_out = nn.Linear(hidden_dim, num_dof * 2)

        # Register nominal standing posture buffer so zero latent decodes near balanced standing pose
        g1_cfg = UnitreeG1Config(num_body_dof=num_dof, sonic_latent_dim=latent_dim)
        self.register_buffer(
            "nominal_q",
            torch.tensor(g1_cfg.nominal_standing_pose(), dtype=torch.float32),
        )
        # Initialize output projection with small weights for smooth initial trajectories
        nn.init.normal_(self.decoder_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.decoder_out.bias)

    def encode(
        self,
        q_traj: torch.Tensor,
        dq_traj: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encodes 29-DoF whole-body motion trajectories into SONIC latent tokens `z_sonic`.

        Args:
            q_traj: `[B, T, 29]` or `[T, 29]` joint position trajectory.
            dq_traj: Optional `[B, T, 29]` or `[T, 29]` joint velocity trajectory.
                     If omitted, computed via finite differences `(q_{t+1} - q_t) / dt`.
        Returns:
            z_sonic: `[B, T, latent_dim]` (or `[T, latent_dim]` if input was 2D).
        """
        squeeze_batch = False
        if q_traj.ndim == 2:
            q_traj = q_traj.unsqueeze(0)
            squeeze_batch = True
            if dq_traj is not None and dq_traj.ndim == 2:
                dq_traj = dq_traj.unsqueeze(0)

        if dq_traj is None:
            dq_traj = torch.zeros_like(q_traj)
            if q_traj.shape[1] > 1:
                dq_traj[:, :-1, :] = (q_traj[:, 1:, :] - q_traj[:, :-1, :]) / self.dt
                dq_traj[:, -1, :] = dq_traj[:, -2, :]

        q_rel = q_traj - self.nominal_q.to(q_traj.device)
        x = torch.cat([q_rel, dq_traj * 0.1], dim=-1)  # [B, T, 58]
        h = torch.nn.functional.gelu(self.encoder_in(x))
        h_conv = self.encoder_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.encoder_norm(h + torch.nn.functional.gelu(h_conv))
        z_sonic = torch.tanh(self.encoder_out(h))
        return z_sonic.squeeze(0) if squeeze_batch else z_sonic

    def decode(
        self,
        z_sonic: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decodes SONIC latent motion tokens `z_sonic` (`[B, T, latent_dim]` or `[T, latent_dim]`)
        into desired 29-DoF joint positions `q_des` and velocities `dq_des`.
        """
        squeeze_batch = False
        if z_sonic.ndim == 2:
            z_sonic = z_sonic.unsqueeze(0)
            squeeze_batch = True

        # Handle 64-D action vectors by slicing the first latent_dim channels
        if z_sonic.shape[-1] > self.latent_dim:
            z_in = z_sonic[..., : self.latent_dim]
        elif z_sonic.shape[-1] < self.latent_dim:
            pad = torch.zeros(
                (*z_sonic.shape[:-1], self.latent_dim - z_sonic.shape[-1]),
                device=z_sonic.device,
                dtype=z_sonic.dtype,
            )
            z_in = torch.cat([z_sonic, pad], dim=-1)
        else:
            z_in = z_sonic

        h = torch.nn.functional.gelu(self.decoder_in(z_in))
        h_conv = self.decoder_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.decoder_norm(h + torch.nn.functional.gelu(h_conv))
        out = self.decoder_out(h)  # [B, T, 58]

        delta_q = torch.tanh(out[..., : self.num_dof]) * 0.8
        q_des = self.nominal_q.to(z_sonic.device) + delta_q
        dq_des = out[..., self.num_dof :]
        if q_des.shape[1] > 1:
            # Blend analytical finite-difference velocity with network head for physical consistency
            fd_vel = torch.zeros_like(q_des)
            fd_vel[:, :-1, :] = (q_des[:, 1:, :] - q_des[:, :-1, :]) / self.dt
            fd_vel[:, -1, :] = fd_vel[:, -2, :]
            dq_des = 0.5 * dq_des + 0.5 * fd_vel

        if squeeze_batch:
            return q_des.squeeze(0), dq_des.squeeze(0)
        return q_des, dq_des


class SONICWholeBodyController:
    """
    System 0 Whole-Body Controller for Unitree G1 (50 Hz SONIC Decoding + 1000 Hz PD Control).

    Consumes GR00T 2 Turbo's predicted 80-step (1.6s @ 50 Hz) SONIC latent token chunk +
    bimanual gripper width targets, applies Center-of-Mass (CoM) balance stabilization to
    ankle/hip/waist joints, and steps the 1000 Hz joint-space PD torque loop:
        `tau = K_p (q_des - q) + K_d (dq_des - dq)`
    """

    def __init__(
        self,
        config: Optional[UnitreeG1Config] = None,
        tokenizer: Optional[SONICMotionTokenizer] = None,
        device: str = "cpu",
    ) -> None:
        self.cfg = config or UnitreeG1Config()
        self.device = torch.device(device)
        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else SONICMotionTokenizer(
                num_dof=self.cfg.num_body_dof,
                latent_dim=self.cfg.sonic_latent_dim,
                control_hz=self.cfg.sonic_hz,
            )
        ).to(self.device)
        self.tokenizer.eval()

        self.kp = self.cfg.default_kp()
        self.kd = self.cfg.default_kd()
        self.substeps_per_sonic_step = int(round(self.cfg.pd_hz / self.cfg.sonic_hz))  # 1000 / 50 = 20
        self.dt_pd = 1.0 / self.cfg.pd_hz  # 0.001s

        # Current 29-DoF robot joint state & CoM state
        self.q: np.ndarray = self.cfg.nominal_standing_pose().copy()
        self.dq: np.ndarray = np.zeros(self.cfg.num_body_dof, dtype=np.float64)
        self.gripper_widths: np.ndarray = np.array([1.0, 1.0], dtype=np.float64)
        self.com_pos: np.ndarray = np.array([0.0, 0.0, self.cfg.com_nominal_height], dtype=np.float64)
        self.com_vel: np.ndarray = np.zeros(3, dtype=np.float64)
        # Approximate lumped joint inertia for 1000 Hz forward dynamics integration
        self.joint_inertia = np.ones(self.cfg.num_body_dof, dtype=np.float64) * 0.45

    def reset(self) -> Dict[str, np.ndarray]:
        """Resets the Unitree G1 to its nominal balanced standing state."""
        self.q = self.cfg.nominal_standing_pose().copy()
        self.dq = np.zeros(self.cfg.num_body_dof, dtype=np.float64)
        self.gripper_widths = np.array([1.0, 1.0], dtype=np.float64)
        self.com_pos = np.array([0.0, 0.0, self.cfg.com_nominal_height], dtype=np.float64)
        self.com_vel = np.zeros(3, dtype=np.float64)
        return self.get_proprioceptive_state()

    def get_proprioceptive_state(self) -> Dict[str, np.ndarray]:
        """
        Returns the 64-D Unitree G1 proprioceptive state vector (`q` (29) + `dq` (29) +
        `com_pos` (3) + `gripper_widths` (2) + `pelvis_pitch_roll` (1) = 64-D) alongside structured fields.
        """
        vec_64d = np.concatenate(
            [
                self.q,  # 29
                self.dq * 0.1,  # 29
                self.com_pos,  # 3
                self.gripper_widths,  # 2
                np.array([self.com_pos[2] - self.cfg.com_nominal_height], dtype=np.float64),  # 1
            ]
        ).astype(np.float32)
        return {
            "q": self.q.copy(),
            "dq": self.dq.copy(),
            "gripper_widths": self.gripper_widths.copy(),
            "com_pos": self.com_pos.copy(),
            "com_vel": self.com_vel.copy(),
            "state_64d": vec_64d,
        }

    def compute_com_balance_compensation(
        self,
        q_des: np.ndarray,
    ) -> np.ndarray:
        """
        Applies Center-of-Mass (CoM) feedback stabilization to the ankle pitch/roll and
        hip pitch/roll joints so upper-body reaching motions do not tip the biped over.
        """
        q_stab = q_des.copy()
        # Estimate forward CoM shift induced by extended arms (joints 15, 22 = shoulder pitch)
        arm_forward_moment = -0.04 * (math.sin(self.q[15]) + math.sin(self.q[22]))
        com_error_x = (self.com_pos[0] + arm_forward_moment) - 0.0
        com_error_y = self.com_pos[1] - 0.0

        # Ankle strategy + hip counter-rotation
        ankle_pitch_corr = -0.35 * com_error_x - 0.08 * self.com_vel[0]
        ankle_roll_corr = -0.35 * com_error_y - 0.08 * self.com_vel[1]
        hip_pitch_corr = -0.20 * com_error_x

        # Apply to left leg (indices 0, 4, 5) and right leg (indices 6, 10, 11)
        q_stab[0] += hip_pitch_corr
        q_stab[4] += ankle_pitch_corr
        q_stab[5] += ankle_roll_corr
        q_stab[6] += hip_pitch_corr
        q_stab[10] += ankle_pitch_corr
        q_stab[11] += ankle_roll_corr
        return q_stab

    def compute_pd_torque(
        self,
        q_des: np.ndarray,
        dq_des: np.ndarray,
        q_curr: Optional[np.ndarray] = None,
        dq_curr: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Evaluates the 1000 Hz joint-space PD control law:
            `tau = K_p * (q_des - q) + K_d * (dq_des - dq)`
        clamped to `[-torque_limit, +torque_limit]`.
        """
        q_c = self.q if q_curr is None else q_curr
        dq_c = self.dq if dq_curr is None else dq_curr
        tau = self.kp * (q_des - q_c) + self.kd * (dq_des - dq_c)
        return np.clip(tau, -self.cfg.torque_limit, self.cfg.torque_limit)

    def decode_sonic_chunk(
        self,
        sonic_chunk: Union[np.ndarray, torch.Tensor],
        gripper_chunk: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Decodes an 80-step (`1.6s` @ `50 Hz`) SONIC latent chunk into `q_des` `[T, 29]`,
        `dq_des` `[T, 29]`, and `gripper_targets` `[T, 2]`.
        """
        if isinstance(sonic_chunk, np.ndarray):
            z_t = torch.from_numpy(sonic_chunk).float().to(self.device)
        else:
            z_t = sonic_chunk.detach().float().to(self.device)

        if z_t.ndim == 3:
            z_t = z_t[0]  # [T, D]

        T = z_t.shape[0]
        if gripper_chunk is not None:
            if isinstance(gripper_chunk, torch.Tensor):
                grip_np = gripper_chunk.detach().cpu().numpy()
            else:
                grip_np = np.asarray(gripper_chunk, dtype=np.float64)
            if grip_np.ndim == 3:
                grip_np = grip_np[0]
        elif z_t.shape[-1] >= self.cfg.sonic_latent_dim + 2:
            # Extract last 2 channels as bimanual gripper width targets in [0, 1]
            grip_raw = z_t[:, -2:].detach().cpu().numpy()
            grip_np = np.clip(0.5 * (np.tanh(grip_raw) + 1.0), 0.0, 1.0)
        else:
            grip_np = np.tile(self.gripper_widths[None, :], (T, 1))

        with torch.no_grad():
            q_des_t, dq_des_t = self.tokenizer.decode(z_t[:, : self.cfg.sonic_latent_dim])

        return {
            "q_des": q_des_t.cpu().numpy().astype(np.float64),
            "dq_des": dq_des_t.cpu().numpy().astype(np.float64),
            "gripper_targets": grip_np.astype(np.float64),
        }

    def execute_chunk(
        self,
        sonic_chunk: Union[np.ndarray, torch.Tensor],
        gripper_chunk: Optional[Union[np.ndarray, torch.Tensor]] = None,
        active_steps: int = 50,
    ) -> Dict[str, Any]:
        """
        Decodes an 80-step (`1.6s` @ 50 Hz) SONIC latent chunk and tracks the first
        `active_steps` (`50` steps = `1.0s` @ 50 Hz, i.e., `1000` PD steps @ 1000 Hz).
        """
        decoded = self.decode_sonic_chunk(sonic_chunk, gripper_chunk=gripper_chunk)
        q_des_seq = decoded["q_des"]
        dq_des_seq = decoded["dq_des"]
        grip_seq = decoded["gripper_targets"]

        steps_to_run = min(int(active_steps), q_des_seq.shape[0])
        executed_q: list[np.ndarray] = []
        executed_tau: list[np.ndarray] = []
        com_history: list[np.ndarray] = []

        for step_idx in range(steps_to_run):
            q_target = self.compute_com_balance_compensation(q_des_seq[step_idx])
            dq_target = dq_des_seq[step_idx]
            self.gripper_widths = np.clip(grip_seq[step_idx], 0.0, 1.0)

            # 20 inner PD substeps at 1000 Hz per 50 Hz SONIC step
            for _ in range(self.substeps_per_sonic_step):
                tau = self.compute_pd_torque(q_target, dq_target)
                qdd = tau / self.joint_inertia
                self.dq = self.dq + qdd * self.dt_pd
                self.q = self.q + self.dq * self.dt_pd

            # Update simplified CoM state from leg/waist joint angles
            pelvis_dx = -0.15 * (self.q[0] + self.q[6] + 0.40) + 0.05 * self.q[14]
            pelvis_dy = 0.12 * (self.q[1] + self.q[7]) + 0.04 * self.q[13]
            new_com = np.array([pelvis_dx, pelvis_dy, self.cfg.com_nominal_height], dtype=np.float64)
            self.com_vel = (new_com - self.com_pos) * self.cfg.sonic_hz
            self.com_pos = new_com

            executed_q.append(self.q.copy())
            executed_tau.append(tau.copy())
            com_history.append(self.com_pos.copy())

        q_arr = np.stack(executed_q, axis=0)
        tau_arr = np.stack(executed_tau, axis=0)
        com_arr = np.stack(com_history, axis=0)
        tracking_err = float(np.sqrt(np.mean((q_arr - q_des_seq[:steps_to_run]) ** 2)))

        return {
            "sonic_steps_executed": steps_to_run,
            "pd_substeps_executed": steps_to_run * self.substeps_per_sonic_step,
            "q_des": q_des_seq[:steps_to_run],
            "dq_des": dq_des_seq[:steps_to_run],
            "q_trajectory": q_arr,
            "tau_trajectory": tau_arr,
            "com_trajectory": com_arr,
            "final_gripper_widths": self.gripper_widths.copy(),
            "rms_tracking_error_rad": tracking_err,
            "is_balanced": bool(np.all(np.abs(com_arr[:, :2]) < 0.20)),
        }


import math
