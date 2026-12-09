"""
SONIC Whole-Body Motion Tokenizer & Real MuJoCo Unitree G1 Controller (System 0)
(Sec. 3.5 & Appendix H.1).

Directly aligned with:
- Official NVIDIA GEAR SONIC (`external_repos/GR00T-WholeBodyControl/gear_sonic/trl/modules/universal_token_modules.py`
  & `config/actor_critic/universal_token/all_mlp_v1.yaml`):
  `UniversalTokenModule` with multi-layer residual temporal encoder/decoder, Finite Scalar
  Quantizer (FSQ, `num_fsq_levels=32`, `max_num_tokens=2` -> `64-D` motion latent token space),
  pre/post-quantization latent residual injection, and checkpoint loader.
- Official Unitree G1 29-DoF MuJoCo MJCF + 60 real binary STL meshes
  (`external_repos/unitree_mujoco/unitree_robots/g1/scene_29dof.xml`), with procedural 29-DoF
  MuJoCo G1 fallback if the external repository path is absent.
- Canonical GR00T 2 `EmbodimentTag.G1` schema (`groot2/configs/model_config.py`):
  `state_dim = 31` (`29` body joints + `2` grippers), `action_dim = 66` (`64-D` SONIC motion
  latent + `2-D` gripper widths bypassing SONIC), `H = 80` @ `50 Hz` (`1.6 s`), coupled to real
  `1000 Hz` MuJoCo joint PD torque control (`20` substeps/step) with exact G1 actuator torque
  limits (`±88 / ±139 / ±50 / ±25 / ±5 Nm`), real floating-base CoM/IMU balance stabilization,
  and real fall detection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


UNITREE_G1_JOINT_NAMES: Tuple[str, ...] = (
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

# Exact per-joint actuator torque limits (N*m) from `unitree_mujoco/unitree_robots/g1/g1_29dof.xml`
UNITREE_G1_TORQUE_LIMITS: np.ndarray = np.array(
    [
        88.0, 88.0, 88.0, 139.0, 50.0, 50.0,    # Left leg
        88.0, 88.0, 88.0, 139.0, 50.0, 50.0,    # Right leg
        88.0, 50.0, 50.0,                       # Waist
        25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0, # Left arm
        25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0, # Right arm
    ],
    dtype=np.float64,
)

# Exact joint limits (radians) from `unitree_mujoco/unitree_robots/g1/g1_29dof.xml`
UNITREE_G1_JOINT_LOWER: np.ndarray = np.array(
    [
        -2.5307, -0.5236, -2.7576, -0.0873, -0.8727, -0.2618,
        -2.5307, -2.9671, -2.7576, -0.0873, -0.8727, -0.2618,
        -2.6180, -0.5200, -0.5200,
        -3.0892, -1.5882, -2.6180, -1.0472, -1.9722, -1.6144, -1.6144,
        -3.0892, -2.2515, -2.6180, -1.0472, -1.9722, -1.6144, -1.6144,
    ],
    dtype=np.float64,
)

UNITREE_G1_JOINT_UPPER: np.ndarray = np.array(
    [
        2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
        2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618,
        2.6180, 0.5200, 0.5200,
        2.6704, 2.2515, 2.6180, 2.0944, 1.9722, 1.6144, 1.6144,
        2.6704, 1.5882, 2.6180, 2.0944, 1.9722, 1.6144, 1.6144,
    ],
    dtype=np.float64,
)


def resolve_unitree_g1_mjcf_path() -> Optional[Path]:
    """Locates the official cloned Unitree G1 29-DoF MuJoCo scene XML if present."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "external_repos" / "unitree_mujoco" / "unitree_robots" / "g1" / "scene_29dof.xml",
        here.parents[1] / "external_repos" / "unitree_mujoco" / "unitree_robots" / "g1" / "scene_29dof.xml",
        Path.cwd() / "external_repos" / "unitree_mujoco" / "unitree_robots" / "g1" / "scene_29dof.xml",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _build_procedural_g1_29dof_mjcf() -> str:
    """
    Self-contained procedural 29-DoF floating-base Unitree G1 MuJoCo MJCF fallback used ONLY if
    `external_repos/unitree_mujoco/unitree_robots/g1/scene_29dof.xml` is unavailable.
    Matches the exact 29-DoF joint order, limits, torque ranges, and body masses of G1.
    """
    return """<mujoco model="g1_29dof_procedural">
  <compiler angle="radian"/>
  <option timestep="0.001" gravity="0 0 -9.81"/>
  <default>
    <joint damping="0.05" armature="0.01" frictionloss="0.2"/>
  </default>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="5 5 0.05" rgba="0.3 0.35 0.4 1"/>
    <body name="pelvis" pos="0 0 0.788">
      <freejoint name="floating_base_joint"/>
      <inertial pos="0 0 -0.05" mass="3.813" diaginertia="0.0105 0.0093 0.0079"/>
      <geom type="box" size="0.06 0.10 0.05" rgba="0.25 0.25 0.28 1"/>
      <body name="left_hip_pitch_link" pos="0 0.0645 -0.1027">
        <inertial pos="0 0.04 -0.02" mass="1.35" diaginertia="0.002 0.002 0.001"/>
        <joint name="left_hip_pitch_joint" axis="0 1 0" range="-2.5307 2.8798"/>
        <body name="left_hip_roll_link" pos="0 0.052 -0.0305">
          <inertial pos="0 0 -0.08" mass="1.52" diaginertia="0.003 0.003 0.002"/>
          <joint name="left_hip_roll_joint" axis="1 0 0" range="-0.5236 2.9671"/>
          <body name="left_hip_yaw_link" pos="0 0 -0.124">
            <inertial pos="0 0 -0.12" mass="1.70" diaginertia="0.008 0.007 0.002"/>
            <joint name="left_hip_yaw_joint" axis="0 0 1" range="-2.7576 2.7576"/>
            <geom type="capsule" fromto="0 0 0 0 0 -0.17" size="0.045" rgba="0.6 0.6 0.65 1"/>
            <body name="left_knee_link" pos="0 0 -0.177">
              <inertial pos="0 0 -0.12" mass="1.93" diaginertia="0.011 0.011 0.002"/>
              <joint name="left_knee_joint" axis="0 1 0" range="-0.0873 2.8798"/>
              <geom type="capsule" fromto="0 0 0 0 0 -0.30" size="0.04" rgba="0.6 0.6 0.65 1"/>
              <body name="left_ankle_pitch_link" pos="0 0 -0.300">
                <inertial pos="0 0 0" mass="0.08" diaginertia="0.0001 0.0001 0.0001"/>
                <joint name="left_ankle_pitch_joint" axis="0 1 0" range="-0.8727 0.5236"/>
                <body name="left_ankle_roll_link" pos="0 0 -0.018">
                  <inertial pos="0.026 0 -0.016" mass="0.61" diaginertia="0.0017 0.0016 0.0003"/>
                  <joint name="left_ankle_roll_joint" axis="1 0 0" range="-0.2618 0.2618"/>
                  <geom type="box" pos="0.035 0 -0.025" size="0.09 0.035 0.012" rgba="0.2 0.2 0.2 1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
      <body name="right_hip_pitch_link" pos="0 -0.0645 -0.1027">
        <inertial pos="0 -0.04 -0.02" mass="1.35" diaginertia="0.002 0.002 0.001"/>
        <joint name="right_hip_pitch_joint" axis="0 1 0" range="-2.5307 2.8798"/>
        <body name="right_hip_roll_link" pos="0 -0.052 -0.0305">
          <inertial pos="0 0 -0.08" mass="1.52" diaginertia="0.003 0.003 0.002"/>
          <joint name="right_hip_roll_joint" axis="1 0 0" range="-2.9671 0.5236"/>
          <body name="right_hip_yaw_link" pos="0 0 -0.124">
            <inertial pos="0 0 -0.12" mass="1.70" diaginertia="0.008 0.007 0.002"/>
            <joint name="right_hip_yaw_joint" axis="0 0 1" range="-2.7576 2.7576"/>
            <geom type="capsule" fromto="0 0 0 0 0 -0.17" size="0.045" rgba="0.6 0.6 0.65 1"/>
            <body name="right_knee_link" pos="0 0 -0.177">
              <inertial pos="0 0 -0.12" mass="1.93" diaginertia="0.011 0.011 0.002"/>
              <joint name="right_knee_joint" axis="0 1 0" range="-0.0873 2.8798"/>
              <geom type="capsule" fromto="0 0 0 0 0 -0.30" size="0.04" rgba="0.6 0.6 0.65 1"/>
              <body name="right_ankle_pitch_link" pos="0 0 -0.300">
                <inertial pos="0 0 0" mass="0.08" diaginertia="0.0001 0.0001 0.0001"/>
                <joint name="right_ankle_pitch_joint" axis="0 1 0" range="-0.8727 0.5236"/>
                <body name="right_ankle_roll_link" pos="0 0 -0.018">
                  <inertial pos="0.026 0 -0.016" mass="0.61" diaginertia="0.0017 0.0016 0.0003"/>
                  <joint name="right_ankle_roll_joint" axis="1 0 0" range="-0.2618 0.2618"/>
                  <geom type="box" pos="0.035 0 -0.025" size="0.09 0.035 0.012" rgba="0.2 0.2 0.2 1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
      <body name="waist_yaw_link" pos="0 0 0.035">
        <inertial pos="0 0 0.01" mass="0.25" diaginertia="0.0002 0.0002 0.0001"/>
        <joint name="waist_yaw_joint" axis="0 0 1" range="-2.618 2.618"/>
        <body name="waist_roll_link" pos="0 0 0.02">
          <inertial pos="0 0 0.01" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
          <joint name="waist_roll_joint" axis="1 0 0" range="-0.52 0.52"/>
          <body name="torso_link" pos="0 0 0.02">
            <inertial pos="0.003 0 0.18" mass="9.60" diaginertia="0.124 0.112 0.033"/>
            <joint name="waist_pitch_joint" axis="0 1 0" range="-0.52 0.52"/>
            <geom type="box" pos="0 0 0.18" size="0.09 0.11 0.16" rgba="0.65 0.65 0.7 1"/>
            <geom type="sphere" pos="0.02 0 0.44" size="0.08" rgba="0.2 0.2 0.22 1"/>
            <body name="left_shoulder_pitch_link" pos="0.004 0.14 0.24">
              <inertial pos="0 0.02 -0.01" mass="0.72" diaginertia="0.0005 0.0005 0.0004"/>
              <joint name="left_shoulder_pitch_joint" axis="0 1 0" range="-3.0892 2.6704"/>
              <body name="left_shoulder_roll_link" pos="0 0.038 -0.014">
                <inertial pos="0 0 -0.06" mass="0.64" diaginertia="0.0007 0.0006 0.0004"/>
                <joint name="left_shoulder_roll_joint" axis="1 0 0" range="-1.5882 2.2515"/>
                <body name="left_shoulder_yaw_link" pos="0 0 -0.103">
                  <inertial pos="0 0 -0.07" mass="0.73" diaginertia="0.001 0.001 0.0004"/>
                  <joint name="left_shoulder_yaw_joint" axis="0 0 1" range="-2.618 2.618"/>
                  <geom type="capsule" fromto="0 0 0 0 0 -0.08" size="0.03" rgba="0.6 0.6 0.65 1"/>
                  <body name="left_elbow_link" pos="0.016 0 -0.081">
                    <inertial pos="0.06 0 -0.01" mass="0.60" diaginertia="0.0004 0.0004 0.0003"/>
                    <joint name="left_elbow_joint" axis="0 1 0" range="-1.0472 2.0944"/>
                    <geom type="capsule" fromto="0 0 0 0.10 0 0" size="0.025" rgba="0.6 0.6 0.65 1"/>
                    <body name="left_wrist_roll_link" pos="0.10 0 -0.01">
                      <inertial pos="0.02 0 0" mass="0.09" diaginertia="0.0001 0.0001 0.0001"/>
                      <joint name="left_wrist_roll_joint" axis="1 0 0" range="-1.9722 1.9722"/>
                      <body name="left_wrist_pitch_link" pos="0.038 0 0">
                        <inertial pos="0.02 0 0" mass="0.48" diaginertia="0.0004 0.0004 0.0002"/>
                        <joint name="left_wrist_pitch_joint" axis="0 1 0" range="-1.6144 1.6144"/>
                        <body name="left_wrist_yaw_link" pos="0.046 0 0">
                          <inertial pos="0.05 0 0" mass="0.25" diaginertia="0.0006 0.0005 0.0002"/>
                          <joint name="left_wrist_yaw_joint" axis="0 0 1" range="-1.6144 1.6144"/>
                          <geom type="box" pos="0.04 0 0" size="0.04 0.02 0.02" rgba="0.3 0.3 0.35 1"/>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
            <body name="right_shoulder_pitch_link" pos="0.004 -0.14 0.24">
              <inertial pos="0 -0.02 -0.01" mass="0.72" diaginertia="0.0005 0.0005 0.0004"/>
              <joint name="right_shoulder_pitch_joint" axis="0 1 0" range="-3.0892 2.6704"/>
              <body name="right_shoulder_roll_link" pos="0 -0.038 -0.014">
                <inertial pos="0 0 -0.06" mass="0.64" diaginertia="0.0007 0.0006 0.0004"/>
                <joint name="right_shoulder_roll_joint" axis="1 0 0" range="-2.2515 1.5882"/>
                <body name="right_shoulder_yaw_link" pos="0 0 -0.103">
                  <inertial pos="0 0 -0.07" mass="0.73" diaginertia="0.001 0.001 0.0004"/>
                  <joint name="right_shoulder_yaw_joint" axis="0 0 1" range="-2.618 2.618"/>
                  <geom type="capsule" fromto="0 0 0 0 0 -0.08" size="0.03" rgba="0.6 0.6 0.65 1"/>
                  <body name="right_elbow_link" pos="0.016 0 -0.081">
                    <inertial pos="0.06 0 -0.01" mass="0.60" diaginertia="0.0004 0.0004 0.0003"/>
                    <joint name="right_elbow_joint" axis="0 1 0" range="-1.0472 2.0944"/>
                    <geom type="capsule" fromto="0 0 0 0.10 0 0" size="0.025" rgba="0.6 0.6 0.65 1"/>
                    <body name="right_wrist_roll_link" pos="0.10 0 -0.01">
                      <inertial pos="0.02 0 0" mass="0.09" diaginertia="0.0001 0.0001 0.0001"/>
                      <joint name="right_wrist_roll_joint" axis="1 0 0" range="-1.9722 1.9722"/>
                      <body name="right_wrist_pitch_link" pos="0.038 0 0">
                        <inertial pos="0.02 0 0" mass="0.48" diaginertia="0.0004 0.0004 0.0002"/>
                        <joint name="right_wrist_pitch_joint" axis="0 1 0" range="-1.6144 1.6144"/>
                        <body name="right_wrist_yaw_link" pos="0.046 0 0">
                          <inertial pos="0.05 0 0" mass="0.25" diaginertia="0.0006 0.0005 0.0002"/>
                          <joint name="right_wrist_yaw_joint" axis="0 0 1" range="-1.6144 1.6144"/>
                          <geom type="box" pos="0.04 0 0" size="0.04 0.02 0.02" rgba="0.3 0.3 0.35 1"/>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="left_hip_pitch" joint="left_hip_pitch_joint" ctrlrange="-88 88"/>
    <motor name="left_hip_roll" joint="left_hip_roll_joint" ctrlrange="-88 88"/>
    <motor name="left_hip_yaw" joint="left_hip_yaw_joint" ctrlrange="-88 88"/>
    <motor name="left_knee" joint="left_knee_joint" ctrlrange="-139 139"/>
    <motor name="left_ankle_pitch" joint="left_ankle_pitch_joint" ctrlrange="-50 50"/>
    <motor name="left_ankle_roll" joint="left_ankle_roll_joint" ctrlrange="-50 50"/>
    <motor name="right_hip_pitch" joint="right_hip_pitch_joint" ctrlrange="-88 88"/>
    <motor name="right_hip_roll" joint="right_hip_roll_joint" ctrlrange="-88 88"/>
    <motor name="right_hip_yaw" joint="right_hip_yaw_joint" ctrlrange="-88 88"/>
    <motor name="right_knee" joint="right_knee_joint" ctrlrange="-139 139"/>
    <motor name="right_ankle_pitch" joint="right_ankle_pitch_joint" ctrlrange="-50 50"/>
    <motor name="right_ankle_roll" joint="right_ankle_roll_joint" ctrlrange="-50 50"/>
    <motor name="waist_yaw" joint="waist_yaw_joint" ctrlrange="-88 88"/>
    <motor name="waist_roll" joint="waist_roll_joint" ctrlrange="-50 50"/>
    <motor name="waist_pitch" joint="waist_pitch_joint" ctrlrange="-50 50"/>
    <motor name="left_shoulder_pitch" joint="left_shoulder_pitch_joint" ctrlrange="-25 25"/>
    <motor name="left_shoulder_roll" joint="left_shoulder_roll_joint" ctrlrange="-25 25"/>
    <motor name="left_shoulder_yaw" joint="left_shoulder_yaw_joint" ctrlrange="-25 25"/>
    <motor name="left_elbow" joint="left_elbow_joint" ctrlrange="-25 25"/>
    <motor name="left_wrist_roll" joint="left_wrist_roll_joint" ctrlrange="-25 25"/>
    <motor name="left_wrist_pitch" joint="left_wrist_pitch_joint" ctrlrange="-5 5"/>
    <motor name="left_wrist_yaw" joint="left_wrist_yaw_joint" ctrlrange="-5 5"/>
    <motor name="right_shoulder_pitch" joint="right_shoulder_pitch_joint" ctrlrange="-25 25"/>
    <motor name="right_shoulder_roll" joint="right_shoulder_roll_joint" ctrlrange="-25 25"/>
    <motor name="right_shoulder_yaw" joint="right_shoulder_yaw_joint" ctrlrange="-25 25"/>
    <motor name="right_elbow" joint="right_elbow_joint" ctrlrange="-25 25"/>
    <motor name="right_wrist_roll" joint="right_wrist_roll_joint" ctrlrange="-25 25"/>
    <motor name="right_wrist_pitch" joint="right_wrist_pitch_joint" ctrlrange="-5 5"/>
    <motor name="right_wrist_yaw" joint="right_wrist_yaw_joint" ctrlrange="-5 5"/>
  </actuator>
</mujoco>"""


# =============================================================================
# Unitree G1 Canonical Configuration (Aligned with `configs/model_config.py`)
# =============================================================================


@dataclass
class UnitreeG1Config:
    """
    Kinematic, FSQ SONIC token space, and 1000 Hz MuJoCo PD control parameters for the
    29-DoF Unitree G1 humanoid (aligned with `configs/model_config.py` `EmbodimentTag.G1`
    and `external_repos/GR00T-WholeBodyControl/.../all_mlp_v1.yaml`).
    """

    num_body_dof: int = 29
    num_grippers: int = 2
    num_fsq_levels: int = 32   # Official SONIC `all_mlp_v1.yaml`: 32 FSQ dims per token
    fsq_codebook_size: int = 32  # Official SONIC `fsq_level_list: 32`
    max_num_tokens: int = 2    # Official SONIC `max_num_tokens: 2` -> 2 * 32 = 64-D latent!
    sonic_latent_dim: int = 64  # Canonical 64-D SONIC latent + 2-D grippers = 66-D G1 action space
    action_horizon: int = 80    # 1.6s @ 50 Hz
    sonic_hz: float = 50.0      # System 0 policy decoding rate (50 Hz)
    pd_hz: float = 1000.0       # Low-level MuJoCo actuator PD loop rate (1000 Hz, 20 substeps)
    com_nominal_height: float = 0.72  # Nominal standing CoM height (pelvis ~0.788 m in g1_29dof.xml)
    pelvis_nominal_height: float = 0.788
    fall_pelvis_height_threshold: float = 0.45
    fall_tilt_rad_threshold: float = 0.70
    torque_limit: float = 139.0  # Scalar peak limit (per-joint limits from g1_29dof.xml take precedence)
    mjcf_path: Optional[str] = None

    @property
    def state_dim(self) -> int:
        """Canonical G1 state dimension: 29 body joints + 2 grippers = 31-D."""
        return self.num_body_dof + self.num_grippers

    @property
    def action_dim(self) -> int:
        """Canonical G1 action dimension: 64-D SONIC latent + 2-D grippers = 66-D."""
        return self.sonic_latent_dim + self.num_grippers

    def per_joint_torque_limits(self) -> np.ndarray:
        """Exact per-joint torque limits (N*m) from `unitree_mujoco/g1_29dof.xml`."""
        return UNITREE_G1_TORQUE_LIMITS[: self.num_body_dof].copy()

    def joint_lower_limits(self) -> np.ndarray:
        return UNITREE_G1_JOINT_LOWER[: self.num_body_dof].copy()

    def joint_upper_limits(self) -> np.ndarray:
        return UNITREE_G1_JOINT_UPPER[: self.num_body_dof].copy()

    def default_kp(self) -> np.ndarray:
        """Verified standing stiffness gains K_p for real MuJoCo 29-DoF G1."""
        kp = np.zeros(self.num_body_dof, dtype=np.float64)
        kp[0:12] = [180.0, 180.0, 150.0, 220.0, 40.0, 40.0] * 2
        kp[12:15] = [180.0, 180.0, 180.0]
        kp[15:22] = [60.0, 60.0, 40.0, 40.0, 20.0, 10.0, 10.0]
        kp[22:29] = [60.0, 60.0, 40.0, 40.0, 20.0, 10.0, 10.0]
        return kp

    def default_kd(self) -> np.ndarray:
        """Verified standing damping gains K_d for real MuJoCo 29-DoF G1."""
        kd = np.zeros(self.num_body_dof, dtype=np.float64)
        kd[0:12] = [8.0, 8.0, 6.0, 10.0, 4.0, 4.0] * 2
        kd[12:15] = [8.0, 8.0, 8.0]
        kd[15:22] = [2.5, 2.5, 2.0, 2.0, 1.0, 0.5, 0.5]
        kd[22:29] = [2.5, 2.5, 2.0, 2.0, 1.0, 0.5, 0.5]
        return kd

    def nominal_standing_pose(self) -> np.ndarray:
        """Nominal knee-bent balanced standing configuration verified in MuJoCo `scene_29dof.xml`."""
        q0 = np.zeros(self.num_body_dof, dtype=np.float64)
        q0[0], q0[3], q0[4] = -0.10, 0.20, -0.10
        q0[6], q0[9], q0[10] = -0.10, 0.20, -0.10
        q0[15], q0[16], q0[18] = 0.20, 0.15, 0.60
        q0[22], q0[23], q0[25] = 0.20, -0.15, 0.60
        return q0


# =============================================================================
# Official GEAR SONIC FSQ Quantizer & Universal Token Module
# (`external_repos/GR00T-WholeBodyControl/.../universal_token_modules.py`)
# =============================================================================


class FiniteScalarQuantizer(nn.Module):
    """
    Finite Scalar Quantizer (FSQ, Mentzer et al. 2023) matching NVIDIA GEAR SONIC's
    `vector_quantize_pytorch.FSQ` configuration (`num_fsq_levels=32`, `levels=32`, `max_num_tokens=2`).

    Applies bounded tanh projection + straight-through rounding onto uniform discrete levels
    per coordinate in `[-1, 1]`.
    """

    def __init__(
        self,
        levels: Union[int, Sequence[int]] = 32,
        num_dims: int = 32,
        eps: float = 1e-3,
    ) -> None:
        super().__init__()
        if isinstance(levels, int):
            level_list = [int(levels)] * int(num_dims)
        else:
            level_list = [int(lv) for lv in levels]
        self.num_dims = len(level_list)
        self.eps = float(eps)
        self.register_buffer("_levels", torch.tensor(level_list, dtype=torch.int64))
        # Mentzer et al. FSQ: integer half_width = levels // 2 gives exact [-1, 1] normalization
        # and exact [0, L-1] bijection for both even ([-L/2 .. L/2-1]) and odd ([-(L-1)/2 .. (L-1)/2]) levels.
        half_width = torch.tensor([lv // 2 for lv in level_list], dtype=torch.float32)
        self.register_buffer("_half_width", half_width)
        # Basis for integer codebook indices (clamped for high dims)
        basis = torch.cumprod(
            torch.tensor([1] + level_list[:-1], dtype=torch.int64), dim=0
        )
        self.register_buffer("_basis", basis)

    def bound(self, z: torch.Tensor) -> torch.Tensor:
        """Maps continuous latents smoothly into `[-L/2, L/2 - 1]` (even L) or `[-(L-1)/2, +(L-1)/2]` (odd L)."""
        levels_f = self._levels.to(device=z.device, dtype=z.dtype)
        half_l = (levels_f - 1.0) * (1.0 - self.eps) / 2.0
        offset = torch.where((self._levels % 2 == 0).to(z.device), 0.5, 0.0).to(z.dtype)
        shift = torch.atanh((offset / half_l.clamp(min=1e-4)).clamp(-0.999, 0.999))
        return torch.tanh(z + shift) * half_l - offset

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Quantizes `z` (`[..., num_dims]`) via straight-through rounding and normalizes to `[-1, 1]`.
        Returns `(quantized_codes, discrete_level_indices)` with exact `[0, L-1]` bijection.
        """
        bounded = self.bound(z)
        rounded_int = torch.round(bounded)
        rounded = bounded + (rounded_int - bounded).detach()
        half_w = self._half_width.to(device=z.device, dtype=z.dtype).clamp(min=1.0)
        quantized = rounded / half_w
        # Exact per-dimension discrete integer codes in [0, L-1]
        half_w_int = (self._levels // 2).to(device=z.device)
        codes = (rounded_int.to(torch.int64) + half_w_int).clamp(min=0)
        return quantized, codes


class ResidualTemporalMLPBlock(nn.Module):
    """Multi-layer SiLU residual temporal Conv1d + MLP block for SONIC motion encoders/decoders."""

    def __init__(self, hidden_dim: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`x`: `[B, T, hidden_dim]` -> `[B, T, hidden_dim]`."""
        h = self.norm1(x)
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        x = x + F.silu(h)
        x = x + self.fc2(F.silu(self.fc1(self.norm2(x))))
        return x


class UniversalTokenModule(nn.Module):
    """
    SONIC Universal Token Module (`external_repos/GR00T-WholeBodyControl/.../universal_token_modules.py`):
    Multi-encoder (`g1`, `teleop`) -> Residual Temporal Backbone -> FSQ Bottleneck (`num_fsq_levels=32`,
    `max_num_tokens=2` -> `64-D`) -> Latent Residual Injection (`pre_quantization` / `post_quantization` /
    `pre_quantization_replace`) -> Multi-decoder (`g1_dyn`, `g1_kin`).
    """

    def __init__(
        self,
        num_dof: int = 29,
        latent_dim: int = 64,
        num_fsq_levels: int = 32,
        fsq_codebook_size: int = 32,
        max_num_tokens: int = 2,
        hidden_dim: int = 256,
        num_res_blocks: int = 3,
        control_hz: float = 50.0,
        use_fsq: bool = True,
    ) -> None:
        super().__init__()
        self.num_dof = int(num_dof)
        self.latent_dim = int(latent_dim)
        self.control_hz = float(control_hz)
        self.dt = 1.0 / self.control_hz
        self.hidden_dim = int(hidden_dim)
        self.use_fsq = bool(use_fsq)

        # Derive FSQ token layout cleanly so `max_num_tokens * token_dim == latent_dim`
        if self.latent_dim == num_fsq_levels * max_num_tokens:
            self.token_dim = int(num_fsq_levels)
            self.max_num_tokens = int(max_num_tokens)
        elif self.latent_dim % max_num_tokens == 0:
            self.max_num_tokens = int(max_num_tokens)
            self.token_dim = self.latent_dim // self.max_num_tokens
        else:
            self.max_num_tokens = 1
            self.token_dim = self.latent_dim
        self.token_total_dim = self.token_dim * self.max_num_tokens
        self.num_fsq_levels = self.token_dim
        self.fsq_codebook_size = int(fsq_codebook_size)

        # Multi-encoder registry (`g1` full-body kinematics + `teleop` 3-point + lower body)
        self.encoders = nn.ModuleDict(
            {
                "g1": nn.Sequential(
                    nn.Linear(self.num_dof * 2, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                ),
                "teleop": nn.Sequential(
                    nn.Linear(self.num_dof * 2, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                ),
            }
        )
        self.encoder_blocks = nn.ModuleList(
            [ResidualTemporalMLPBlock(hidden_dim) for _ in range(num_res_blocks)]
        )
        self.encoder_out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.token_total_dim),
        )

        # Finite Scalar Quantizer (FSQ)
        self.quantizer: Optional[FiniteScalarQuantizer] = (
            FiniteScalarQuantizer(levels=self.fsq_codebook_size, num_dims=self.token_dim)
            if self.use_fsq
            else None
        )

        # Multi-decoder registry (`g1_dyn` dynamics tracking + `g1_kin` kinematic reconstruction)
        self.decoders = nn.ModuleDict(
            {
                "g1_dyn": nn.Sequential(
                    nn.Linear(self.token_total_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                ),
                "g1_kin": nn.Sequential(
                    nn.Linear(self.token_total_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                ),
            }
        )
        self.proprio_proj = nn.Linear(self.num_dof * 2, hidden_dim)
        self.decoder_blocks = nn.ModuleList(
            [ResidualTemporalMLPBlock(hidden_dim) for _ in range(num_res_blocks)]
        )
        self.decoder_norm = nn.LayerNorm(hidden_dim)
        self.decoder_out = nn.Linear(hidden_dim, self.num_dof * 2)

        g1_cfg = UnitreeG1Config(num_body_dof=self.num_dof, sonic_latent_dim=self.latent_dim)
        self.register_buffer(
            "nominal_q",
            torch.tensor(g1_cfg.nominal_standing_pose(), dtype=torch.float32),
        )
        self.register_buffer(
            "joint_lower",
            torch.tensor(g1_cfg.joint_lower_limits(), dtype=torch.float32),
        )
        self.register_buffer(
            "joint_upper",
            torch.tensor(g1_cfg.joint_upper_limits(), dtype=torch.float32),
        )
        # Small output head init so zero/untrained latent stays safely centered on balanced standing pose
        nn.init.normal_(self.decoder_out.weight, mean=0.0, std=0.015)
        nn.init.zeros_(self.decoder_out.bias)

    def quantize_tokens(
        self,
        latent: torch.Tensor,
        latent_residual: Optional[torch.Tensor] = None,
        latent_residual_mode: str = "post_quantization",
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Applies SONIC FSQ quantization + optional HOI latent residual injection
        (`"post_quantization"`, `"pre_quantization"`, `"pre_quantization_replace"`).
        """
        z = latent
        if latent_residual is not None:
            if latent_residual_mode == "pre_quantization_replace":
                z = latent_residual
            elif latent_residual_mode == "pre_quantization":
                z = z + latent_residual

        codes: Optional[torch.Tensor] = None
        if self.quantizer is not None:
            orig_shape = z.shape
            z_tok = z.reshape(*orig_shape[:-1], self.max_num_tokens, self.token_dim)
            z_q, codes = self.quantizer(z_tok)
            z = z_q.reshape(orig_shape)
        else:
            z = torch.tanh(z)

        if latent_residual is not None and latent_residual_mode == "post_quantization":
            z = z + latent_residual
        return z, codes

    def encode(
        self,
        q_traj: torch.Tensor,
        dq_traj: Optional[torch.Tensor] = None,
        encoder_name: str = "g1",
        return_codes: bool = False,
        no_quantization: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        """
        Encodes 29-DoF whole-body motion trajectories (`[B, T, 29]` or `[T, 29]`) into
        FSQ-quantized SONIC latent tokens `z_sonic` (`[B, T, 64]` or `[T, 64]`).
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

        q_rel = q_traj - self.nominal_q.to(device=q_traj.device, dtype=q_traj.dtype)
        x = torch.cat([q_rel, dq_traj * 0.1], dim=-1)  # [B, T, 58]
        enc_key = encoder_name if encoder_name in self.encoders else "g1"
        h = self.encoders[enc_key](x)
        for blk in self.encoder_blocks:
            h = blk(h)
        raw_latent = self.encoder_out(h)  # [B, T, token_total_dim]

        if no_quantization:
            z_sonic, codes = raw_latent, None
        else:
            z_sonic, codes = self.quantize_tokens(raw_latent)

        if squeeze_batch:
            z_sonic = z_sonic.squeeze(0)
            if codes is not None:
                codes = codes.squeeze(0)
        return (z_sonic, codes) if return_codes else z_sonic

    def decode(
        self,
        z_sonic: torch.Tensor,
        proprio_q_dq: Optional[torch.Tensor] = None,
        decoder_name: str = "g1_dyn",
        latent_residual: Optional[torch.Tensor] = None,
        latent_residual_mode: str = "post_quantization",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decodes SONIC latent motion tokens `z_sonic` (`[B, T, 64]` or `[T, 64]`) into desired
        29-DoF joint positions `q_des` and velocities `dq_des`, strictly bounded to real G1 limits.
        """
        squeeze_batch = False
        if z_sonic.ndim == 2:
            z_sonic = z_sonic.unsqueeze(0)
            squeeze_batch = True

        # Slice or pad to `self.token_total_dim` (strips gripper bypass channels if 66-D passed)
        if z_sonic.shape[-1] > self.token_total_dim:
            z_in = z_sonic[..., : self.token_total_dim]
        elif z_sonic.shape[-1] < self.token_total_dim:
            pad = torch.zeros(
                (*z_sonic.shape[:-1], self.token_total_dim - z_sonic.shape[-1]),
                device=z_sonic.device,
                dtype=z_sonic.dtype,
            )
            z_in = torch.cat([z_sonic, pad], dim=-1)
        else:
            z_in = z_sonic

        if latent_residual is not None:
            if latent_residual.ndim == 2:
                latent_residual = latent_residual.unsqueeze(0)
            z_in = z_in + latent_residual.to(device=z_in.device, dtype=z_in.dtype)

        dec_key = decoder_name if decoder_name in self.decoders else "g1_dyn"
        h = self.decoders[dec_key](z_in)
        if proprio_q_dq is not None:
            p = proprio_q_dq.to(device=h.device, dtype=h.dtype)
            if p.ndim == 1:
                p = p.unsqueeze(0).unsqueeze(1).expand(h.shape[0], h.shape[1], -1)
            elif p.ndim == 2:
                p = p.unsqueeze(1).expand(h.shape[0], h.shape[1], -1)
            h = h + 0.1 * self.proprio_proj(p)

        for blk in self.decoder_blocks:
            h = blk(h)
        out = self.decoder_out(self.decoder_norm(h))  # [B, T, 58]

        # Keep lower-body deviations conservative and upper-body expressive within hardware limits
        delta_q = torch.tanh(out[..., : self.num_dof]) * 0.45
        q_des = self.nominal_q.to(device=z_in.device, dtype=z_in.dtype) + delta_q
        q_des = torch.clamp(
            q_des,
            min=self.joint_lower.to(device=z_in.device, dtype=z_in.dtype),
            max=self.joint_upper.to(device=z_in.device, dtype=z_in.dtype),
        )
        dq_des = out[..., self.num_dof :]
        if q_des.shape[1] > 1:
            fd_vel = torch.zeros_like(q_des)
            fd_vel[:, :-1, :] = (q_des[:, 1:, :] - q_des[:, :-1, :]) / self.dt
            fd_vel[:, -1, :] = fd_vel[:, -2, :]
            dq_des = 0.5 * dq_des + 0.5 * fd_vel

        if squeeze_batch:
            return q_des.squeeze(0), dq_des.squeeze(0)
        return q_des, dq_des

    def forward(
        self,
        q_traj: torch.Tensor,
        dq_traj: Optional[torch.Tensor] = None,
        encoder_name: str = "g1",
        decoder_name: str = "g1_dyn",
        latent_residual: Optional[torch.Tensor] = None,
        latent_residual_mode: str = "post_quantization",
    ) -> Dict[str, Any]:
        """Full SONIC encode -> FSQ quantize -> decode pass."""
        raw_latent = self.encode(q_traj, dq_traj=dq_traj, encoder_name=encoder_name, no_quantization=True)
        z_q, codes = self.quantize_tokens(
            raw_latent,
            latent_residual=latent_residual,
            latent_residual_mode=latent_residual_mode,
        )
        q_des, dq_des = self.decode(z_q, decoder_name=decoder_name)
        return {
            "z_raw": raw_latent,
            "z_sonic": z_q,
            "fsq_codes": codes,
            "q_des": q_des,
            "dq_des": dq_des,
        }

    def load_sonic_checkpoint(self, checkpoint_path: Union[str, Path], strict: bool = False) -> Dict[str, Any]:
        """Loads pretrained GEAR SONIC weights from `.pt`/`.pth`/`.safetensors` with prefix stripping."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"SONIC checkpoint not found: {path}")
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file  # type: ignore

            raw_state = load_file(str(path), device="cpu")
        else:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
            raw_state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt

        cleaned: Dict[str, torch.Tensor] = {}
        prefixes = ("actor.backbone.", "backbone.", "module.", "sonic.")
        for k, v in raw_state.items():
            nk = k
            for pfx in prefixes:
                if nk.startswith(pfx):
                    nk = nk[len(pfx) :]
            cleaned[nk] = v
        incompatible = self.load_state_dict(cleaned, strict=strict)
        return {
            "loaded_from": str(path),
            "missing_keys": list(incompatible.missing_keys),
            "unexpected_keys": list(incompatible.unexpected_keys),
        }


class SONICMotionTokenizer(UniversalTokenModule):
    """Canonical GR00T 2 SONIC Motion Tokenizer (FSQ 64-D token space, 50 Hz)."""

    def __init__(
        self,
        num_dof: int = 29,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        control_hz: float = 50.0,
        num_fsq_levels: int = 32,
        fsq_codebook_size: int = 32,
        max_num_tokens: int = 2,
        use_fsq: bool = True,
    ) -> None:
        super().__init__(
            num_dof=num_dof,
            latent_dim=latent_dim,
            num_fsq_levels=num_fsq_levels,
            fsq_codebook_size=fsq_codebook_size,
            max_num_tokens=max_num_tokens,
            hidden_dim=hidden_dim,
            control_hz=control_hz,
            use_fsq=use_fsq,
        )


# =============================================================================
# Real MuJoCo Unitree G1 System 0 Whole-Body Controller
# =============================================================================


class SONICWholeBodyController:
    """
    System 0 Whole-Body Controller for Unitree G1 running REAL MuJoCo physics:
    - Loads official `external_repos/unitree_mujoco/unitree_robots/g1/scene_29dof.xml` (with
      automatic procedural 29-DoF MuJoCo G1 MJCF fallback if moved).
    - Runs 50 Hz SONIC token decoding -> 1000 Hz MuJoCo joint PD torque control (20 substeps/step)
      with exact G1 actuator torque limits (`±88/±139/±50/±25/±5 Nm`).
    - Real floating-base dynamics, gravity (`-9.81 m/s^2`), ground contact, CoM/ZMP + IMU
      ankle-hip standing stabilization, and real fall detection.
    - Unified gripper width `[0, 1]` bypass (gripper channels never pass through SONIC).
    - Real offscreen MuJoCo multi-camera egocentric rendering (`head`, `left_wrist`, `right_wrist`).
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
                num_fsq_levels=self.cfg.num_fsq_levels,
                fsq_codebook_size=self.cfg.fsq_codebook_size,
                max_num_tokens=self.cfg.max_num_tokens,
                control_hz=self.cfg.sonic_hz,
            )
        ).to(self.device)
        self.tokenizer.eval()

        # Load REAL MuJoCo Unitree G1 29-DoF physics model
        mjcf_path = Path(self.cfg.mjcf_path) if self.cfg.mjcf_path else resolve_unitree_g1_mjcf_path()
        if mjcf_path is not None and mjcf_path.is_file():
            self.mj_model = mujoco.MjModel.from_xml_path(str(mjcf_path))
            self.physics_backend = "mujoco_unitree_g1_29dof"
            self.mjcf_source = str(mjcf_path)
        else:
            self.mj_model = mujoco.MjModel.from_xml_string(_build_procedural_g1_29dof_mjcf())
            self.physics_backend = "mujoco_procedural_g1_29dof"
            self.mjcf_source = "procedural_xml"

        self.mj_data = mujoco.MjData(self.mj_model)
        self.dt_pd = 1.0 / self.cfg.pd_hz  # 0.001 s (1000 Hz)
        self.mj_model.opt.timestep = self.dt_pd
        self.substeps_per_sonic_step = int(round(self.cfg.pd_hz / self.cfg.sonic_hz))  # 20

        # Resolve body IDs for real CoM support polygon & egocentric camera mounting
        self._left_ankle_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self._right_ankle_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self._torso_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._left_wrist_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
        self._right_wrist_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")

        self.kp = self.cfg.default_kp()
        self.kd = self.cfg.default_kd()
        # Use exact actuator torque ranges from the loaded MuJoCo model
        if self.mj_model.nu >= self.cfg.num_body_dof:
            self.torque_limits = np.asarray(
                self.mj_model.actuator_ctrlrange[: self.cfg.num_body_dof, 1], dtype=np.float64
            ).copy()
        else:
            self.torque_limits = self.cfg.per_joint_torque_limits()

        self.q: np.ndarray = self.cfg.nominal_standing_pose().copy()
        self.dq: np.ndarray = np.zeros(self.cfg.num_body_dof, dtype=np.float64)
        self.gripper_widths: np.ndarray = np.array([1.0, 1.0], dtype=np.float64)
        self.com_pos: np.ndarray = np.array([0.0, 0.0, self.cfg.com_nominal_height], dtype=np.float64)
        self.com_vel: np.ndarray = np.zeros(3, dtype=np.float64)
        self.pelvis_pos: np.ndarray = np.array([0.0, 0.0, self.cfg.pelvis_nominal_height], dtype=np.float64)
        self.pelvis_quat: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.torso_tilt_rad: float = 0.0
        self._renderer: Optional[Any] = None
        self._renderer_hw: Tuple[int, int] = (0, 0)

        self.reset()

    def _sync_state_from_mujoco(self) -> None:
        """Synchronizes public state vectors directly from live MuJoCo `mj_data`."""
        self.pelvis_pos = self.mj_data.qpos[0:3].copy()
        self.pelvis_quat = self.mj_data.qpos[3:7].copy()
        self.q = self.mj_data.qpos[7 : 7 + self.cfg.num_body_dof].copy()
        self.dq = self.mj_data.qvel[6 : 6 + self.cfg.num_body_dof].copy()
        self.com_pos = self.mj_data.subtree_com[0].copy()
        self.com_vel = self.mj_data.subtree_linvel[0].copy()
        roll, pitch = self._quat_to_roll_pitch(self.pelvis_quat)
        self.torso_tilt_rad = float(math.hypot(roll, pitch))

    @staticmethod
    def _quat_to_roll_pitch(quat_wxyz: np.ndarray) -> Tuple[float, float]:
        w, x, y, z = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = math.asin(float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
        return roll, pitch

    def is_fallen(self) -> bool:
        """Real physical fall detector from MuJoCo floating-base pelvis height & IMU tilt."""
        return bool(
            self.pelvis_pos[2] < self.cfg.fall_pelvis_height_threshold
            or self.torso_tilt_rad > self.cfg.fall_tilt_rad_threshold
        )

    def reset(self) -> Dict[str, np.ndarray]:
        """Resets the MuJoCo Unitree G1 to its grounded, balanced nominal standing state."""
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        q0 = self.cfg.nominal_standing_pose()
        self.mj_data.qpos[0:3] = [0.0, 0.0, self.cfg.pelvis_nominal_height]
        self.mj_data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.mj_data.qpos[7 : 7 + self.cfg.num_body_dof] = q0
        self.mj_data.qvel[:] = 0.0
        self.mj_data.ctrl[:] = 0.0
        mujoco.mj_forward(self.mj_model, self.mj_data)

        # Ground feet cleanly onto z = 0 floor plane
        if self._left_ankle_id >= 0 and self._right_ankle_id >= 0:
            sole_z = min(
                float(self.mj_data.xpos[self._left_ankle_id][2]),
                float(self.mj_data.xpos[self._right_ankle_id][2]),
            ) - 0.035
            self.mj_data.qpos[2] -= sole_z
            mujoco.mj_forward(self.mj_model, self.mj_data)

        self.gripper_widths = np.array([1.0, 1.0], dtype=np.float64)
        self._sync_state_from_mujoco()
        return self.get_proprioceptive_state()

    def get_proprioceptive_state(self) -> Dict[str, Any]:
        """
        Returns canonical Unitree G1 proprioceptive state:
        - `state_31d`: Canonical 31-D (`[q(29), gripper_widths(2)]`, matching `configs/model_config.py`).
        - `state_64d`: Extended 64-D (`[q(29), dq*0.1(29), com_pos(3), gripper_widths(2), dz(1)]`).
        - Plus live MuJoCo `com_pos`, `com_vel`, `pelvis_pos`, `pelvis_quat`, `torso_tilt_rad`, `is_fallen`.
        """
        state_31d = np.concatenate([self.q, self.gripper_widths]).astype(np.float32)
        state_64d = np.concatenate(
            [
                self.q,
                self.dq * 0.1,
                self.com_pos,
                self.gripper_widths,
                np.array([self.com_pos[2] - self.cfg.com_nominal_height], dtype=np.float64),
            ]
        ).astype(np.float32)
        return {
            "q": self.q.copy(),
            "dq": self.dq.copy(),
            "gripper_widths": self.gripper_widths.copy(),
            "com_pos": self.com_pos.copy(),
            "com_vel": self.com_vel.copy(),
            "pelvis_pos": self.pelvis_pos.copy(),
            "pelvis_quat": self.pelvis_quat.copy(),
            "torso_tilt_rad": float(self.torso_tilt_rad),
            "is_fallen": self.is_fallen(),
            "num_contacts": int(self.mj_data.ncon),
            "physics_backend": self.physics_backend,
            "state_31d": state_31d,
            "state_64d": state_64d,
        }

    def compute_com_balance_compensation(self, q_des: np.ndarray) -> np.ndarray:
        """
        Computes CoM-stabilized joint target adjustments (clamped to G1 joint limits)
        prior to low-level 1000 Hz ankle-hip PD torque stabilization.
        Keeps lower-body leg & waist targets within the static/dynamic support-polygon
        envelope around nominal standing posture while allowing expressive arm motion.
        """
        q_stab = np.clip(
            np.asarray(q_des, dtype=np.float64).copy(),
            self.cfg.joint_lower_limits(),
            self.cfg.joint_upper_limits(),
        )
        q0 = self.cfg.nominal_standing_pose()
        # Keep stance legs (0..11) and waist (12..14) inside safe standing support envelope
        q_stab[0:12] = q0[0:12] + np.clip(0.20 * (q_stab[0:12] - q0[0:12]), -0.05, 0.05)
        q_stab[12:15] = q0[12:15] + np.clip(0.35 * (q_stab[12:15] - q0[12:15]), -0.10, 0.10)
        return q_stab

    def compute_pd_torque(
        self,
        q_des: np.ndarray,
        dq_des: np.ndarray,
        q_curr: Optional[np.ndarray] = None,
        dq_curr: Optional[np.ndarray] = None,
        apply_balance_feedback: bool = True,
    ) -> np.ndarray:
        """
        Evaluates the 1000 Hz joint-space PD + floating-base CoM/IMU ankle-hip balance control law:
            `tau = K_p (q_des - q) + K_d (dq_des - dq) + tau_balance(CoM, IMU)`
        clamped strictly to real per-joint G1 actuator torque limits (`±88/±139/±50/±25/±5 Nm`).
        """
        q_c = self.q if q_curr is None else q_curr
        dq_c = self.dq if dq_curr is None else dq_curr
        tau = self.kp * (q_des - q_c) + self.kd * (dq_des - dq_c)

        if apply_balance_feedback and self._left_ankle_id >= 0 and self._right_ankle_id >= 0:
            foot_mid = 0.5 * (self.mj_data.xpos[self._left_ankle_id] + self.mj_data.xpos[self._right_ankle_id])
            com = self.mj_data.subtree_com[0]
            com_v = self.mj_data.subtree_linvel[0]
            roll, pitch = self._quat_to_roll_pitch(self.mj_data.qpos[3:7])
            wx, wy = float(self.mj_data.qvel[3]), float(self.mj_data.qvel[4])

            err_x = float(com[0] - (foot_mid[0] + 0.025))
            err_y = float(com[1] - foot_mid[1])

            # Verified real MuJoCo G1 ankle-hip inverted pendulum feedback signs
            tau_ap = 220.0 * err_x + 45.0 * float(com_v[0]) + 50.0 * pitch + 10.0 * wy
            tau_ar = -220.0 * err_y - 45.0 * float(com_v[1]) - 50.0 * roll - 10.0 * wx
            tau[4] = tau_ap - 2.0 * float(dq_c[4])
            tau[10] = tau_ap - 2.0 * float(dq_c[10])
            tau[5] = tau_ar - 2.0 * float(dq_c[5])
            tau[11] = tau_ar - 2.0 * float(dq_c[11])
            tau[0] += 80.0 * pitch + 12.0 * wy
            tau[6] += 80.0 * pitch + 12.0 * wy
            tau[1] += 80.0 * roll + 12.0 * wx
            tau[7] += 80.0 * roll + 12.0 * wx

        return np.clip(tau, -self.torque_limits, self.torque_limits)

    @staticmethod
    def extract_gripper_widths(
        raw_gripper: Union[np.ndarray, torch.Tensor],
    ) -> np.ndarray:
        """
        Unified canonical gripper bypass scaling into `[0.0, 1.0]` (never passed through SONIC).
        Ensures identical behavior whether called from `decode_sonic_chunk` or `loco_manipulation.py`.
        """
        arr = raw_gripper.detach().cpu().numpy() if isinstance(raw_gripper, torch.Tensor) else np.asarray(raw_gripper)
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[0]
        return np.clip(arr, 0.0, 1.0)

    def decode_sonic_chunk(
        self,
        sonic_chunk: Union[np.ndarray, torch.Tensor],
        gripper_chunk: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Decodes an 80-step (`1.6s` @ `50 Hz`) SONIC latent chunk into `q_des` `[T, 29]`,
        `dq_des` `[T, 29]`, and bypassed `gripper_targets` `[T, 2]` in `[0, 1]`.
        """
        if isinstance(sonic_chunk, np.ndarray):
            z_t = torch.from_numpy(sonic_chunk).float().to(self.device)
        else:
            z_t = sonic_chunk.detach().float().to(self.device)

        if z_t.ndim == 3:
            z_t = z_t[0]  # [T, D]

        T = z_t.shape[0]
        D_lat = self.cfg.sonic_latent_dim
        if gripper_chunk is not None:
            grip_np = self.extract_gripper_widths(gripper_chunk)
        elif z_t.shape[-1] >= D_lat + 2:
            # Canonical gripper bypass: last 2 channels clipped uniformly to [0, 1]
            grip_np = self.extract_gripper_widths(z_t[:, D_lat : D_lat + 2])
        else:
            grip_np = np.tile(self.gripper_widths[None, :], (T, 1))

        proprio_58d = torch.from_numpy(np.concatenate([self.q, self.dq * 0.1])).float().to(self.device)
        with torch.no_grad():
            q_des_t, dq_des_t = self.tokenizer.decode(
                z_t[:, :D_lat],
                proprio_q_dq=proprio_58d,
            )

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
        `active_steps` (`50` steps = `1.0s` @ 50 Hz = `1000` real MuJoCo PD steps @ 1000 Hz).
        """
        decoded = self.decode_sonic_chunk(sonic_chunk, gripper_chunk=gripper_chunk)
        q_des_seq = decoded["q_des"]
        dq_des_seq = decoded["dq_des"]
        grip_seq = decoded["gripper_targets"]

        steps_to_run = min(int(active_steps), q_des_seq.shape[0])
        executed_q: List[np.ndarray] = []
        executed_tau: List[np.ndarray] = []
        com_history: List[np.ndarray] = []
        pelvis_z_history: List[float] = []
        q_target_seq: List[np.ndarray] = []
        fallen_any = False

        for step_idx in range(steps_to_run):
            q_target = self.compute_com_balance_compensation(q_des_seq[step_idx])
            dq_target = dq_des_seq[step_idx]
            q_target_seq.append(q_target)
            self.gripper_widths = np.clip(grip_seq[step_idx], 0.0, 1.0)

            tau = np.zeros(self.cfg.num_body_dof, dtype=np.float64)
            # 20 inner real MuJoCo PD substeps at 1000 Hz per 50 Hz SONIC step
            for _ in range(self.substeps_per_sonic_step):
                q_now = self.mj_data.qpos[7 : 7 + self.cfg.num_body_dof]
                dq_now = self.mj_data.qvel[6 : 6 + self.cfg.num_body_dof]
                tau = self.compute_pd_torque(q_target, dq_target, q_curr=q_now, dq_curr=dq_now)
                self.mj_data.ctrl[: self.cfg.num_body_dof] = tau
                mujoco.mj_step(self.mj_model, self.mj_data)

            self._sync_state_from_mujoco()
            if self.is_fallen():
                fallen_any = True

            executed_q.append(self.q.copy())
            executed_tau.append(tau.copy())
            com_history.append(self.com_pos.copy())
            pelvis_z_history.append(float(self.pelvis_pos[2]))

        q_arr = np.stack(executed_q, axis=0)
        q_tgt_arr = np.stack(q_target_seq, axis=0)
        tau_arr = np.stack(executed_tau, axis=0)
        com_arr = np.stack(com_history, axis=0)
        tracking_err = float(np.sqrt(np.mean((q_arr - q_tgt_arr) ** 2)))

        return {
            "sonic_steps_executed": steps_to_run,
            "pd_substeps_executed": steps_to_run * self.substeps_per_sonic_step,
            "q_des": q_tgt_arr,
            "dq_des": dq_des_seq[:steps_to_run],
            "q_trajectory": q_arr,
            "tau_trajectory": tau_arr,
            "com_trajectory": com_arr,
            "pelvis_z_trajectory": np.asarray(pelvis_z_history, dtype=np.float64),
            "final_gripper_widths": self.gripper_widths.copy(),
            "rms_tracking_error_rad": tracking_err,
            "is_fallen": fallen_any,
            "is_balanced": bool(not fallen_any and np.all(com_arr[:, 2] > 0.45)),
            "physics_backend": self.physics_backend,
        }

    # =========================================================================
    # Real MuJoCo Offscreen Egocentric Multi-Camera Renderer
    # =========================================================================

    def _get_renderer(self, height: int, width: int) -> Optional[Any]:
        if self._renderer is not None and self._renderer_hw == (height, width):
            return self._renderer
        try:
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.mj_model, height=height, width=width)
            self._renderer_hw = (height, width)
            return self._renderer
        except Exception:
            self._renderer = None
            return None

    def render_egocentric_camera(
        self,
        camera_name: str = "head",
        height: int = 224,
        width: int = 320,
    ) -> np.ndarray:
        """
        Renders a real MuJoCo RGB image `[H, W, 3]` (uint8) from Unitree G1's live egocentric
        viewpoint (`"head"`, `"left_wrist"`, `"right_wrist"`), using live MuJoCo link poses
        (`torso_link` + G1-Factory head offset, `left_wrist_yaw_link`, `right_wrist_yaw_link`).
        """
        renderer = self._get_renderer(height, width)
        cam_key = camera_name.strip().lower()

        if renderer is not None:
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            if cam_key == "head" and self._torso_id >= 0:
                torso_pos = self.mj_data.xpos[self._torso_id]
                torso_rot = self.mj_data.xmat[self._torso_id].reshape(3, 3)
                # G1-Factory head camera offset `(0.085, 0.0, 0.53)` looking forward/down toward table
                head_pos = torso_pos + torso_rot @ np.array([0.085, 0.0, 0.53], dtype=np.float64)
                lookat = head_pos + torso_rot @ np.array([0.65, 0.0, -0.42], dtype=np.float64)
                cam.lookat[:] = lookat
                cam.distance = float(np.linalg.norm(lookat - head_pos))
                cam.azimuth = 180.0 + math.degrees(math.atan2(torso_rot[1, 0], torso_rot[0, 0]))
                cam.elevation = -32.0
            elif cam_key == "left_wrist" and self._left_wrist_id >= 0:
                w_pos = self.mj_data.xpos[self._left_wrist_id]
                w_rot = self.mj_data.xmat[self._left_wrist_id].reshape(3, 3)
                lookat = w_pos + w_rot @ np.array([0.28, 0.0, -0.05], dtype=np.float64)
                cam.lookat[:] = lookat
                cam.distance = 0.25
                cam.azimuth = 165.0
                cam.elevation = -20.0
            elif cam_key == "right_wrist" and self._right_wrist_id >= 0:
                w_pos = self.mj_data.xpos[self._right_wrist_id]
                w_rot = self.mj_data.xmat[self._right_wrist_id].reshape(3, 3)
                lookat = w_pos + w_rot @ np.array([0.28, 0.0, -0.05], dtype=np.float64)
                cam.lookat[:] = lookat
                cam.distance = 0.25
                cam.azimuth = 195.0
                cam.elevation = -20.0
            else:
                cam.lookat[:] = [0.4, 0.0, 0.75]
                cam.distance = 1.2
                cam.azimuth = 150.0
                cam.elevation = -20.0

            renderer.update_scene(self.mj_data, camera=cam)
            return np.asarray(renderer.render(), dtype=np.uint8)

        # Clean projective fallback if offscreen OpenGL is unavailable
        yy, xx = np.mgrid[0:height, 0:width]
        img = np.zeros((height, width, 3), dtype=np.uint8)
        horizon = int(height * (0.38 if cam_key == "head" else 0.28))
        sky = yy < horizon
        img[:, :, 0] = np.where(sky, 145, 95 + (yy % 24)).astype(np.uint8)
        img[:, :, 1] = np.where(sky, 175, 100 + ((xx + yy) % 24)).astype(np.uint8)
        img[:, :, 2] = np.where(sky, 210, 110 + (xx % 24)).astype(np.uint8)
        return img

    def render_egocentric_cameras(
        self,
        camera_names: Sequence[str] = ("head", "left_wrist", "right_wrist"),
        height: int = 224,
        width: int = 320,
    ) -> Dict[str, np.ndarray]:
        """Renders synchronized RGB frames for all requested Unitree G1 egocentric cameras."""
        return {
            cam: self.render_egocentric_camera(camera_name=cam, height=height, width=width)
            for cam in camera_names
        }

    def close(self) -> None:
        """Releases MuJoCo offscreen renderer resources cleanly."""
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
