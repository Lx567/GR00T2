"""
Motion-Centric Real-to-Sim Asset & Physics Calibration via CMA-ES with Real MuJoCo Rollouts
(Sec. 3.5 & Appendix H.3, Fig. 59).

Replaces algebraic surrogate error formulas with genuine **MuJoCo rigid-body contact rollouts**:
- Freezes a recorded real-world hand/gripper grasp-and-lift trajectory and replays it identically
  across every candidate simulated scene (`population_size = 48` parallel candidates/generation
  via `ThreadPoolExecutor`, leveraging MuJoCo's GIL-free C physics stepping!).
- Real 3-part whitepaper App. H.3 Physics Stability Gate:
  1. **Both-finger contact grasp + lift**: Inspects `mj_data.contact` to verify both left & right
     fingers contact the object and physically lift it above the tabletop (`lift_height_m >= 0.03 m`).
  2. **30-frame disturbance pull test (`F_pull = m * g`)**: Applies a real external pull wrench
     equal to the object's weight (`m * g`) via `mj_data.xfrc_applied` for `30` frames (`0.6 s`
     @ `50 Hz`) and measures real object tracking MSE relative to the gripper grasp center.
  3. **100-frame sustained hold check**: Simulates `100` frames (`2.0 s` @ `50 Hz`) under gravity,
     measuring real peak object slip (`slip_m <= max_slip_m`), real contact interpenetration
     (`max(-contact.dist) <= max_penetration_m`), and verifying the object is not dropped.
- Supports both full 9-D Hansen (2016) CMA-ES (`optimize`) and exact App. H.3 two-stage scene
  fitting (`optimize_two_stage`: Stage 1 table pos/height/yaw -> Stage 2 object pos/scale/ori & contact).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Guard Windows PyTorch + MKL OpenMP runtime coexistence cleanly
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import mujoco
import numpy as np


@dataclass
class Real2SimSceneParams:
    """Physical scene and asset parameters optimized by Motion-Centric Real-to-Sim CMA-ES."""

    table_height: float = 0.72
    table_xy_offset: Tuple[float, float] = (0.0, 0.0)
    object_scale: float = 1.00
    friction_coeff: float = 0.85
    contact_stiffness: float = 2500.0
    wrist_mount_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    table_yaw_rad: float = 0.0
    object_yaw_rad: float = 0.0

    def to_vector(self) -> np.ndarray:
        """Packs the canonical 9-D calibration parameters into a normalized vector."""
        return np.array(
            [
                self.table_height,
                self.table_xy_offset[0],
                self.table_xy_offset[1],
                self.object_scale,
                self.friction_coeff,
                self.contact_stiffness / 2500.0,
                self.wrist_mount_offset[0],
                self.wrist_mount_offset[1],
                self.wrist_mount_offset[2],
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_vector(
        cls,
        vec: np.ndarray,
        table_yaw_rad: float = 0.0,
        object_yaw_rad: float = 0.0,
    ) -> "Real2SimSceneParams":
        """Unpacks a 9-D optimization vector and clamps to physically valid ranges."""
        v = np.asarray(vec, dtype=np.float64)
        return cls(
            table_height=float(np.clip(v[0], 0.55, 0.92)),
            table_xy_offset=(float(np.clip(v[1], -0.20, 0.20)), float(np.clip(v[2], -0.20, 0.20))),
            object_scale=float(np.clip(v[3], 0.75, 1.35)),
            friction_coeff=float(np.clip(v[4], 0.15, 2.00)),
            contact_stiffness=float(np.clip(v[5] * 2500.0, 400.0, 10000.0)),
            wrist_mount_offset=(
                float(np.clip(v[6], -0.06, 0.06)),
                float(np.clip(v[7], -0.06, 0.06)),
                float(np.clip(v[8], -0.06, 0.06)),
            ),
            table_yaw_rad=float(np.clip(table_yaw_rad, -0.5, 0.5)),
            object_yaw_rad=float(np.clip(object_yaw_rad, -math.pi, math.pi)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "table_height": self.table_height,
            "table_xy_offset": list(self.table_xy_offset),
            "object_scale": self.object_scale,
            "friction_coeff": self.friction_coeff,
            "contact_stiffness": self.contact_stiffness,
            "wrist_mount_offset": list(self.wrist_mount_offset),
            "table_yaw_rad": self.table_yaw_rad,
            "object_yaw_rad": self.object_yaw_rad,
        }


@dataclass
class PhysicalValidityGateResult:
    """Real MuJoCo physics evaluation result of the whitepaper App. H.3 stability gate."""

    passed_pull_test: bool
    passed_grasp_hold_check: bool
    passed_both: bool
    pull_test_30frame_mse: float
    grasp_hold_100frame_slip_m: float
    grasp_hold_100frame_penetration_m: float
    total_objective_loss: float
    both_fingers_contact: bool = False
    lift_height_m: float = 0.0
    physics_backend: str = "mujoco"


# =============================================================================
# Real MuJoCo Rigid-Body Grasp, Pull & Hold Physics Simulator
# =============================================================================

_REAL2SIM_GRASP_MJCF = """<mujoco model="real2sim_grasp_calibration">
  <option timestep="0.004" gravity="0 0 -9.81" iterations="30" noslip_iterations="5" impratio="10" solver="Newton"/>
  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.1" rgba="0.3 0.3 0.3 1"/>
    <body name="table" pos="0.55 0.0 0.72">
      <geom name="table_top" type="box" size="0.30 0.35 0.02" friction="0.8 0.005 0.0001" rgba="0.6 0.5 0.4 1"/>
    </body>
    <body name="object" pos="0.55 0.0 0.765">
      <freejoint name="obj_free"/>
      <inertial pos="0 0 0" mass="0.45" diaginertia="0.0003 0.0003 0.0003"/>
      <geom name="obj_geom" type="box" size="0.025 0.025 0.025" friction="0.95 0.005 0.0001" condim="4" rgba="0.8 0.2 0.2 1"/>
    </body>
    <body name="hand_base" pos="0.55 0.0 0.90">
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
      <joint name="hand_x" type="slide" axis="1 0 0" damping="10"/>
      <joint name="hand_y" type="slide" axis="0 1 0" damping="10"/>
      <joint name="hand_z" type="slide" axis="0 0 1" damping="10"/>
      <body name="left_finger" pos="0 0.048 0.0">
        <inertial pos="0 0 0" mass="0.08" diaginertia="0.0001 0.0001 0.0001"/>
        <joint name="lf_slide" type="slide" axis="0 1 0" range="-0.048 0.02" damping="2.5"/>
        <geom name="lf_geom" type="box" size="0.018 0.006 0.028" friction="0.95 0.005 0.0001" condim="4"/>
      </body>
      <body name="right_finger" pos="0 -0.048 0.0">
        <inertial pos="0 0 0" mass="0.08" diaginertia="0.0001 0.0001 0.0001"/>
        <joint name="rf_slide" type="slide" axis="0 -1 0" range="-0.048 0.02" damping="2.5"/>
        <geom name="rf_geom" type="box" size="0.018 0.006 0.028" friction="0.95 0.005 0.0001" condim="4"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_x" joint="hand_x" kp="650" kv="45" forcerange="-180 180"/>
    <position name="act_y" joint="hand_y" kp="650" kv="45" forcerange="-180 180"/>
    <position name="act_z" joint="hand_z" kp="850" kv="55" forcerange="-220 220"/>
    <position name="act_lf" joint="lf_slide" kp="500" kv="18" forcerange="-45 45"/>
    <position name="act_rf" joint="rf_slide" kp="500" kv="18" forcerange="-45 45"/>
  </actuator>
</mujoco>"""


class MuJoCoReal2SimGraspSimulator:
    """
    Thread-safe real MuJoCo physics rollout engine for Motion-Centric Real-to-Sim CMA-ES (App. H.3).

    Takes a **frozen recorded gripper trajectory** (target grasp center + finger closure + lift)
    and replays it verbatim on any candidate scene configuration (`table_height`, `table_xy_offset`,
    `table_yaw_rad`, `object_scale`, `object_yaw_rad`, `friction_coeff`, `contact_stiffness`,
    `wrist_mount_offset`), executing:
      1. Approach + grasp + lift (verifying real both-finger MuJoCo contacts & lift height),
      2. 30-frame external disturbance pull force `F = m * g` via `mj_data.xfrc_applied`,
      3. 100-frame sustained hold under gravity measuring real slip & contact penetration.
    """

    BASE_TABLE_XY = np.array([0.55, 0.0], dtype=np.float64)
    BASE_HAND_XYZ = np.array([0.55, 0.0, 0.90], dtype=np.float64)
    BASE_OBJ_HALF_SIZE = 0.025  # 5cm nominal cube

    def __init__(
        self,
        recorded_grasp_xyz: np.ndarray,
        object_mass_kg: float = 0.45,
        pull_test_frames: int = 30,
        grasp_hold_frames: int = 100,
        lift_delta_z: float = 0.10,
    ) -> None:
        self.recorded_grasp_xyz = np.asarray(recorded_grasp_xyz, dtype=np.float64).copy()
        self.object_mass_kg = float(object_mass_kg)
        self.pull_test_frames = int(pull_test_frames)
        self.grasp_hold_frames = int(grasp_hold_frames)
        self.lift_delta_z = float(lift_delta_z)
        self._tls = threading.local()

    def _get_thread_model_and_data(self) -> Tuple[Any, Any, Dict[str, int]]:
        if not hasattr(self._tls, "mj_model"):
            m = mujoco.MjModel.from_xml_string(_REAL2SIM_GRASP_MJCF)
            d = mujoco.MjData(m)
            ids = {
                "table_bid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "table"),
                "obj_bid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object"),
                "hand_bid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand_base"),
                "obj_gid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom"),
                "lf_gid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "lf_geom"),
                "rf_gid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "rf_geom"),
                "table_gid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top"),
            }
            self._tls.mj_model = m
            self._tls.mj_data = d
            self._tls.ids = ids
        return self._tls.mj_model, self._tls.mj_data, self._tls.ids

    def rollout(
        self,
        candidate: Real2SimSceneParams,
        pull_force_n: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Executes one complete real MuJoCo physics rollout of the frozen motion on `candidate`.
        Returns measured physical metrics (both-finger contact, lift height, 30-frame pull MSE,
        100-frame peak slip, 100-frame max penetration, grasp alignment distance).
        """
        m, d, ids = self._get_thread_model_and_data()
        mujoco.mj_resetData(m, d)

        # Configure candidate scene physics directly in MuJoCo model
        obj_x = float(self.BASE_TABLE_XY[0] + candidate.table_xy_offset[0])
        obj_y = float(self.BASE_TABLE_XY[1] + candidate.table_xy_offset[1])
        table_top_z = float(candidate.table_height)
        half = self.BASE_OBJ_HALF_SIZE * float(candidate.object_scale)

        # Table pose (height, XY offset, yaw)
        m.body_pos[ids["table_bid"]] = [obj_x, obj_y, table_top_z - 0.02]
        half_tyaw = 0.5 * float(candidate.table_yaw_rad)
        m.body_quat[ids["table_bid"]] = [math.cos(half_tyaw), 0.0, 0.0, math.sin(half_tyaw)]

        # Object geometry, mass, friction, and contact stiffness (`solref` time constant)
        m.geom_size[ids["obj_gid"]] = [half, half, half]
        m.body_mass[ids["obj_bid"]] = self.object_mass_kg
        mu = float(np.clip(candidate.friction_coeff, 0.05, 2.5))
        for gid in (ids["obj_gid"], ids["lf_gid"], ids["rf_gid"]):
            m.geom_friction[gid, 0] = mu
        # Map candidate contact stiffness [400..10000] -> MuJoCo contact solref timeconst [0.045..0.008]
        stiff_norm = float(np.clip(candidate.contact_stiffness / 2500.0, 0.16, 4.0))
        timeconst = float(np.clip(0.018 / math.sqrt(stiff_norm), 0.007, 0.05))
        for gid in (ids["obj_gid"], ids["lf_gid"], ids["rf_gid"]):
            m.geom_solref[gid, 0] = timeconst
            m.geom_solref[gid, 1] = 1.0

        # Place object resting on candidate tabletop with object yaw
        d.qpos[0:3] = [obj_x, obj_y, table_top_z + half + 0.0005]
        half_oyaw = 0.5 * float(candidate.object_yaw_rad)
        d.qpos[3:7] = [math.cos(half_oyaw), 0.0, 0.0, math.sin(half_oyaw)]
        d.qpos[7:] = 0.0
        d.qvel[:] = 0.0
        d.xfrc_applied[:] = 0.0
        mujoco.mj_forward(m, d)

        # Effective hand grasp target in candidate frame = frozen recorded motion + wrist_mount_offset
        cmd_grasp_xyz = self.recorded_grasp_xyz + np.asarray(candidate.wrist_mount_offset, dtype=np.float64)
        rel_grasp = cmd_grasp_xyz - self.BASE_HAND_XYZ
        rel_lift = rel_grasp + np.array([0.0, 0.0, self.lift_delta_z], dtype=np.float64)

        # Phase 1: Approach & descend to frozen grasp pose (18 frames @ 50 Hz, 5 substeps/frame)
        for f in range(18):
            a = (f + 1) / 18.0
            d.ctrl[0:3] = a * rel_grasp
            d.ctrl[3:5] = [0.012, 0.012]  # Open fingers
            for _ in range(5):
                mujoco.mj_step(m, d)

        # Measure real physical proximity between gripper center and object before closing
        grasp_align_err_m = float(np.linalg.norm(d.xpos[ids["obj_bid"]] - d.xpos[ids["hand_bid"]]))

        # Phase 2: Close both fingers onto object (14 frames @ 50 Hz)
        for f in range(14):
            a = (f + 1) / 14.0
            finger_cmd = 0.012 - a * 0.052  # Closes past center so PD produces firm clamping force
            d.ctrl[0:3] = rel_grasp
            d.ctrl[3:5] = [finger_cmd, finger_cmd]
            for _ in range(5):
                mujoco.mj_step(m, d)

        # Phase 3: Lift object vertically above tabletop (18 frames @ 50 Hz)
        for f in range(18):
            a = (f + 1) / 18.0
            d.ctrl[0:3] = (1.0 - a) * rel_grasp + a * rel_lift
            d.ctrl[3:5] = [-0.040, -0.040]
            for _ in range(5):
                mujoco.mj_step(m, d)

        # Check REAL both-finger MuJoCo contacts & lift height
        obj_gid, lf_gid, rf_gid = ids["obj_gid"], ids["lf_gid"], ids["rf_gid"]
        lf_contact = False
        rf_contact = False
        for ci in range(d.ncon):
            pair = {int(d.contact[ci].geom1), int(d.contact[ci].geom2)}
            if pair == {obj_gid, lf_gid}:
                lf_contact = True
            elif pair == {obj_gid, rf_gid}:
                rf_contact = True
        both_fingers = bool(lf_contact and rf_contact)
        obj_start_z = table_top_z + half
        lift_height_m = float(d.xpos[ids["obj_bid"]][2] - obj_start_z)
        lifted_ok = bool(both_fingers and lift_height_m >= 0.03)

        # Stage 1 Gate: 30-frame external disturbance pull force = m * g (whitepaper App. H.3!)
        mg_force = float(self.object_mass_kg * 9.81 if pull_force_n is None else pull_force_n)
        ref_rel = (d.xpos[ids["obj_bid"]] - d.xpos[ids["hand_bid"]]).copy()
        pull_sq_errs: List[float] = []
        obj_bid = ids["obj_bid"]
        hand_bid = ids["hand_bid"]

        for _ in range(self.pull_test_frames):
            d.xfrc_applied[obj_bid, :3] = [0.0, 0.0, -mg_force]
            for _ in range(5):
                mujoco.mj_step(m, d)
            rel_now = d.xpos[obj_bid] - d.xpos[hand_bid]
            # Track displacement relative to lifted grasp frame (and penalize dropped objects!)
            pull_sq_errs.append(float(np.sum((rel_now - ref_rel) ** 2)))
        d.xfrc_applied[obj_bid, :] = 0.0

        # Check contacts after disturbance pull
        lf_post_pull, rf_post_pull = False, False
        for ci in range(d.ncon):
            pair = {int(d.contact[ci].geom1), int(d.contact[ci].geom2)}
            if pair == {obj_gid, lf_gid}:
                lf_post_pull = True
            elif pair == {obj_gid, rf_gid}:
                rf_post_pull = True
        held_after_pull = bool(lf_post_pull and rf_post_pull and (d.xpos[obj_bid][2] - obj_start_z) >= 0.025)
        raw_pull_mse = float(np.mean(pull_sq_errs))
        # If grasp failed before or during pull, reflect real physical drop/miss in pull MSE
        if not lifted_ok or not held_after_pull:
            drop_err = float(np.linalg.norm(d.xpos[obj_bid] - d.xpos[hand_bid]))
            pull_mse = max(raw_pull_mse, drop_err * drop_err)
        else:
            pull_mse = raw_pull_mse

        # Stage 2 Gate: 100-frame sustained hold check under gravity
        hold_ref = (d.xpos[obj_bid] - d.xpos[hand_bid]).copy()
        peak_slip_m = 0.0
        peak_pen_m = 0.0
        for _ in range(self.grasp_hold_frames):
            for _ in range(5):
                mujoco.mj_step(m, d)
            rel_now = d.xpos[obj_bid] - d.xpos[hand_bid]
            peak_slip_m = max(peak_slip_m, float(np.linalg.norm(rel_now - hold_ref)))
            for ci in range(d.ncon):
                dist_c = float(d.contact[ci].dist)
                if dist_c < 0.0:
                    peak_pen_m = max(peak_pen_m, -dist_c)

        # Verify object is STILL held above table at frame 100
        lf_end, rf_end = False, False
        for ci in range(d.ncon):
            pair = {int(d.contact[ci].geom1), int(d.contact[ci].geom2)}
            if pair == {obj_gid, lf_gid}:
                lf_end = True
            elif pair == {obj_gid, rf_gid}:
                rf_end = True
        final_lift_h = float(d.xpos[obj_bid][2] - obj_start_z)
        held_at_end = bool(lf_end and rf_end and final_lift_h >= 0.025)
        if not held_at_end:
            peak_slip_m = max(peak_slip_m, float(np.linalg.norm(d.xpos[obj_bid] - d.xpos[hand_bid])))

        return {
            "both_fingers_contact": both_fingers,
            "lifted_ok": lifted_ok,
            "held_after_pull": held_after_pull,
            "held_at_end": held_at_end,
            "lift_height_m": lift_height_m,
            "final_lift_height_m": final_lift_h,
            "grasp_align_err_m": grasp_align_err_m,
            "pull_test_30frame_mse": pull_mse,
            "grasp_hold_100frame_slip_m": peak_slip_m,
            "grasp_hold_100frame_penetration_m": peak_pen_m,
        }


class CMAESReal2SimOptimizer:
    """
    Covariance Matrix Adaptation Evolution Strategy (CMA-ES, Hansen 2016) Optimizer for
    Motion-Centric Real-to-Sim Calibration backed by REAL MuJoCo rigid-body physics rollouts
    (Sec. 3.5 & Appendix H.3).

    Default population size `population_size = 48` parallel rollout candidates per generation.
    """

    def __init__(
        self,
        initial_params: Optional[Real2SimSceneParams] = None,
        target_ground_truth: Optional[Real2SimSceneParams] = None,
        recorded_grasp_xyz: Optional[np.ndarray] = None,
        population_size: int = 48,
        initial_sigma: float = 0.08,
        pull_test_frames: int = 30,
        grasp_hold_frames: int = 100,
        max_pull_mse: float = 0.004,
        max_slip_m: float = 0.015,
        max_penetration_m: float = 0.005,
        object_mass_kg: float = 0.45,
        num_workers: int = 8,
        seed: int = 42,
    ) -> None:
        self.init_params = initial_params or Real2SimSceneParams(
            table_height=0.69,
            table_xy_offset=(0.035, -0.025),
            object_scale=0.92,
            friction_coeff=0.45,
            contact_stiffness=1800.0,
            wrist_mount_offset=(0.012, -0.008, 0.010),
        )
        # Reference teleop scene used ONLY to define the frozen recorded real-world motion trajectory
        # (NEVER read inside candidate loss or physics evaluation!)
        ref_scene = target_ground_truth or Real2SimSceneParams(
            table_height=0.74,
            table_xy_offset=(-0.01, 0.015),
            object_scale=1.02,
            friction_coeff=0.95,
            contact_stiffness=2800.0,
            wrist_mount_offset=(-0.005, 0.004, -0.003),
        )
        self.ground_truth = ref_scene

        if recorded_grasp_xyz is not None:
            frozen_grasp_xyz = np.asarray(recorded_grasp_xyz, dtype=np.float64)
        else:
            # Extract frozen real-world hand grasp coordinate from the teleop demo
            ref_half = MuJoCoReal2SimGraspSimulator.BASE_OBJ_HALF_SIZE * ref_scene.object_scale
            frozen_grasp_xyz = np.array(
                [
                    MuJoCoReal2SimGraspSimulator.BASE_TABLE_XY[0]
                    + ref_scene.table_xy_offset[0]
                    - ref_scene.wrist_mount_offset[0],
                    MuJoCoReal2SimGraspSimulator.BASE_TABLE_XY[1]
                    + ref_scene.table_xy_offset[1]
                    - ref_scene.wrist_mount_offset[1],
                    ref_scene.table_height + ref_half - ref_scene.wrist_mount_offset[2],
                ],
                dtype=np.float64,
            )

        self.simulator = MuJoCoReal2SimGraspSimulator(
            recorded_grasp_xyz=frozen_grasp_xyz,
            object_mass_kg=object_mass_kg,
            pull_test_frames=pull_test_frames,
            grasp_hold_frames=grasp_hold_frames,
        )
        self.object_mass_kg = float(object_mass_kg)
        self.population_size = int(population_size)  # Default 48
        self.mu = self.population_size // 2          # Top 24 elites
        self.sigma = float(initial_sigma)
        self.pull_test_frames = int(pull_test_frames)
        self.grasp_hold_frames = int(grasp_hold_frames)
        self.max_pull_mse = float(max_pull_mse)
        self.max_slip_m = float(max_slip_m)
        self.max_penetration_m = float(max_penetration_m)
        self.num_workers = max(1, int(num_workers))
        self.rng = np.random.default_rng(seed)

        self._init_cma_state(self.init_params.to_vector())

    def _init_cma_state(self, mean_vec: np.ndarray, sigma: Optional[float] = None) -> None:
        """Initializes Hansen (2016) CMA-ES distribution state for `mean_vec`."""
        self.mean: np.ndarray = np.asarray(mean_vec, dtype=np.float64).copy()
        self.dim: int = int(self.mean.shape[0])
        if sigma is not None:
            self.sigma = float(sigma)
        self.cov: np.ndarray = np.eye(self.dim, dtype=np.float64)
        self.p_sigma: np.ndarray = np.zeros(self.dim, dtype=np.float64)
        self.p_c: np.ndarray = np.zeros(self.dim, dtype=np.float64)

        raw_weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights: np.ndarray = raw_weights / np.sum(raw_weights)
        self.mu_eff: float = float(1.0 / np.sum(self.weights**2))

        self.c_sigma = (self.mu_eff + 2.0) / (self.dim + self.mu_eff + 5.0)
        self.d_sigma = (
            1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (self.dim + 1.0)) - 1.0) + self.c_sigma
        )
        self.c_c = (4.0 + self.mu_eff / self.dim) / (self.dim + 4.0 + 2.0 * self.mu_eff / self.dim)
        self.c_1 = 2.0 / ((self.dim + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1.0 - self.c_1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((self.dim + 2.0) ** 2 + self.mu_eff),
        )
        self.chi_n = math.sqrt(self.dim) * (1.0 - 1.0 / (4.0 * self.dim) + 1.0 / (21.0 * (self.dim**2)))

    def evaluate_30frame_pull_test(
        self,
        candidate: Real2SimSceneParams,
        pull_force_n: Optional[float] = None,
    ) -> Tuple[float, bool]:
        """
        Real MuJoCo **30-frame disturbance pull test** applying external pull force `F = m * g`.
        Returns `(pull_mse, passed_pull_test)` strictly from MuJoCo physics.
        """
        sim_out = self.simulator.rollout(candidate, pull_force_n=pull_force_n)
        mse_30 = float(sim_out["pull_test_30frame_mse"])
        passed = bool(
            sim_out["both_fingers_contact"]
            and sim_out["lifted_ok"]
            and sim_out["held_after_pull"]
            and mse_30 <= self.max_pull_mse
        )
        return mse_30, passed

    def evaluate_100frame_grasp_hold_check(
        self,
        candidate: Real2SimSceneParams,
        object_mass_kg: Optional[float] = None,
    ) -> Tuple[float, float, bool]:
        """
        Real MuJoCo **100-frame sustained grasp hold check** under gravity.
        Returns `(peak_slip_m, peak_penetration_m, passed_hold)` strictly from MuJoCo physics.
        """
        orig_mass = self.simulator.object_mass_kg
        if object_mass_kg is not None:
            self.simulator.object_mass_kg = float(object_mass_kg)
        try:
            sim_out = self.simulator.rollout(candidate)
        finally:
            self.simulator.object_mass_kg = orig_mass
        slip_m = float(sim_out["grasp_hold_100frame_slip_m"])
        pen_m = float(sim_out["grasp_hold_100frame_penetration_m"])
        passed = bool(
            sim_out["both_fingers_contact"]
            and sim_out["held_at_end"]
            and slip_m <= self.max_slip_m
            and pen_m <= self.max_penetration_m
        )
        return slip_m, pen_m, passed

    def evaluate_candidate(self, candidate: Real2SimSceneParams) -> PhysicalValidityGateResult:
        """
        Runs ONE unified real MuJoCo rollout covering:
          1. Both-finger contact grasp + lift above tabletop,
          2. 30-frame disturbance pull force equal to `m * g`,
          3. 100-frame sustained hold checking slip and contact penetration,
        and computes the smooth physics-grounded CMA-ES objective loss.
        """
        sim_out = self.simulator.rollout(candidate)
        pull_mse = float(sim_out["pull_test_30frame_mse"])
        slip_m = float(sim_out["grasp_hold_100frame_slip_m"])
        pen_m = float(sim_out["grasp_hold_100frame_penetration_m"])
        both_fingers = bool(sim_out["both_fingers_contact"])
        lifted_ok = bool(sim_out["lifted_ok"])
        held_after_pull = bool(sim_out["held_after_pull"])
        held_at_end = bool(sim_out["held_at_end"])
        align_err = float(sim_out["grasp_align_err_m"])
        lift_h = float(sim_out["lift_height_m"])

        passed_pull = bool(both_fingers and lifted_ok and held_after_pull and pull_mse <= self.max_pull_mse)
        passed_hold = bool(
            both_fingers
            and held_at_end
            and slip_m <= self.max_slip_m
            and pen_m <= self.max_penetration_m
        )
        passed_both = bool(passed_pull and passed_hold)

        # Smooth physics-driven objective: guides CMA-ES cleanly from missed grasp -> centered -> lifted -> stable
        lift_deficit = max(0.0, self.simulator.lift_delta_z - lift_h)
        gate_penalty = 0.0
        if not both_fingers:
            gate_penalty += 2.0
        if not held_after_pull:
            gate_penalty += 1.5
        if not held_at_end:
            gate_penalty += 1.5
        if not passed_pull:
            gate_penalty += 5.0 * max(0.0, pull_mse - self.max_pull_mse)
        if not passed_hold:
            gate_penalty += 2.0 * max(0.0, slip_m - self.max_slip_m) + 5.0 * max(0.0, pen_m - self.max_penetration_m)

        total_loss = float(
            align_err * 20.0
            + lift_deficit * 15.0
            + pull_mse * 100.0
            + slip_m * 10.0
            + pen_m * 25.0
            + gate_penalty
        )
        return PhysicalValidityGateResult(
            passed_pull_test=passed_pull,
            passed_grasp_hold_check=passed_hold,
            passed_both=passed_both,
            pull_test_30frame_mse=pull_mse,
            grasp_hold_100frame_slip_m=slip_m,
            grasp_hold_100frame_penetration_m=pen_m,
            total_objective_loss=total_loss,
            both_fingers_contact=both_fingers,
            lift_height_m=lift_h,
            physics_backend="mujoco",
        )

    def ask(self) -> np.ndarray:
        """
        Samples a population of `population_size = 48` candidate parameter vectors
        from `N(mean, sigma^2 * C)`. Returns array of shape `[population_size, dim]`.
        """
        cov_sym = 0.5 * (self.cov + self.cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov_sym)
        eigvals = np.maximum(eigvals, 1e-12)
        sqrt_cov = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
        z = self.rng.standard_normal((self.population_size, self.dim))
        return self.mean[None, :] + self.sigma * (z @ sqrt_cov.T)

    def tell(self, candidates: np.ndarray, losses: np.ndarray, generation: int = 1) -> None:
        """
        Updates CMA-ES mean `m`, evolution paths `p_sigma, p_c`, covariance `C`, and step-size `sigma`
        using the top `mu = 24` elites out of the `48` evaluated candidates (Hansen 2016).
        """
        order = np.argsort(losses)
        elites = candidates[order[: self.mu]]
        old_mean = self.mean.copy()
        self.mean = np.sum(self.weights[:, None] * elites, axis=0)

        cov_sym = 0.5 * (self.cov + self.cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov_sym)
        eigvals = np.maximum(eigvals, 1e-12)
        invsqrt_cov = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

        y_w = (self.mean - old_mean) / max(self.sigma, 1e-12)
        self.p_sigma = (1.0 - self.c_sigma) * self.p_sigma + math.sqrt(
            self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff
        ) * (invsqrt_cov @ y_w)

        norm_p_sigma = float(np.linalg.norm(self.p_sigma))
        h_sigma_cond = (
            norm_p_sigma / math.sqrt(1.0 - (1.0 - self.c_sigma) ** (2 * (generation + 1)))
        ) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n
        h_sigma = 1.0 if h_sigma_cond else 0.0

        self.p_c = (1.0 - self.c_c) * self.p_c + h_sigma * math.sqrt(
            self.c_c * (2.0 - self.c_c) * self.mu_eff
        ) * y_w

        artmp = (elites - old_mean[None, :]) / max(self.sigma, 1e-12)
        rank_mu = np.zeros((self.dim, self.dim), dtype=np.float64)
        for i in range(self.mu):
            rank_mu += self.weights[i] * np.outer(artmp[i], artmp[i])

        delta_h = (1.0 - h_sigma) * self.c_c * (2.0 - self.c_c)
        self.cov = (
            (1.0 - self.c_1 - self.c_mu + self.c_1 * delta_h) * self.cov
            + self.c_1 * np.outer(self.p_c, self.p_c)
            + self.c_mu * rank_mu
        )
        self.cov = 0.5 * (self.cov + self.cov.T)

        self.sigma *= math.exp((self.c_sigma / self.d_sigma) * (norm_p_sigma / self.chi_n - 1.0))
        self.sigma = float(np.clip(self.sigma, 1e-5, 0.5))

    def _evaluate_population_parallel(
        self,
        candidates: Sequence[Real2SimSceneParams],
    ) -> List[PhysicalValidityGateResult]:
        """Evaluates all 48 candidate MuJoCo scenes in parallel per generation."""
        if self.num_workers <= 1 or len(candidates) <= 1:
            return [self.evaluate_candidate(c) for c in candidates]
        with ThreadPoolExecutor(max_workers=min(self.num_workers, len(candidates))) as pool:
            return list(pool.map(self.evaluate_candidate, candidates))

    def optimize(self, num_generations: int = 12) -> Dict[str, Any]:
        """
        Runs full 9-D CMA-ES optimization with `population_size = 48` parallel MuJoCo physics
        rollouts per generation, evaluating every candidate with the real both-finger grasp+lift,
        30-frame `m*g` pull test, and 100-frame hold check.
        """
        self._init_cma_state(self.init_params.to_vector(), sigma=self.sigma)
        initial_eval = self.evaluate_candidate(self.init_params)
        best_params = self.init_params
        best_eval = initial_eval
        history: List[Dict[str, Any]] = []

        for gen in range(num_generations):
            pop_vecs = self.ask()  # [48, 9]
            cand_objs = [Real2SimSceneParams.from_vector(pop_vecs[i]) for i in range(self.population_size)]
            results = self._evaluate_population_parallel(cand_objs)

            losses = np.array([r.total_objective_loss for r in results], dtype=np.float64)
            gen_passed_count = 0
            for cand_params, res in zip(cand_objs, results):
                if res.passed_both:
                    gen_passed_count += 1
                if res.total_objective_loss < best_eval.total_objective_loss:
                    best_eval = res
                    best_params = cand_params

            self.tell(pop_vecs, losses, generation=gen)
            history.append(
                {
                    "generation": gen,
                    "population_size": self.population_size,
                    "best_loss": float(best_eval.total_objective_loss),
                    "mean_loss": float(np.mean(losses)),
                    "num_passed_validity_gate": gen_passed_count,
                    "sigma": float(self.sigma),
                }
            )

        return {
            "calibrated_params": best_params,
            "calibrated_params_dict": best_params.to_dict(),
            "initial_evaluation": initial_eval,
            "final_evaluation": best_eval,
            "population_size": self.population_size,
            "num_generations": num_generations,
            "passed_validity_gate": best_eval.passed_both,
            "physics_backend": "mujoco",
            "history": history,
        }

    def optimize_two_stage(
        self,
        stage1_generations: int = 5,
        stage2_generations: int = 6,
    ) -> Dict[str, Any]:
        """
        Whitepaper Appendix H.3 two-stage CMA-ES scene fitting (48 parallel MuJoCo rollouts/gen):
        - **Stage 1**: Optimize table pose `(table_height, table_x, table_y, table_yaw)` while
          holding object/contact parameters fixed.
        - **Stage 2**: Starting from the Stage-1 table fit, optimize object & contact parameters
          `(object_scale, object_yaw, friction_coeff, contact_stiffness, wrist_mount_offset)`.
        """
        initial_eval = self.evaluate_candidate(self.init_params)
        best_params = self.init_params
        best_eval = initial_eval
        stage1_history: List[Dict[str, Any]] = []
        stage2_history: List[Dict[str, Any]] = []

        # --- Stage 1: Table position, height, and yaw (4-D) ---
        s1_init = np.array(
            [
                self.init_params.table_height,
                self.init_params.table_xy_offset[0],
                self.init_params.table_xy_offset[1],
                self.init_params.table_yaw_rad,
            ],
            dtype=np.float64,
        )
        self._init_cma_state(s1_init, sigma=0.05)

        for gen in range(stage1_generations):
            pop = self.ask()
            cands = [
                Real2SimSceneParams(
                    table_height=float(np.clip(v[0], 0.55, 0.92)),
                    table_xy_offset=(float(np.clip(v[1], -0.20, 0.20)), float(np.clip(v[2], -0.20, 0.20))),
                    object_scale=best_params.object_scale,
                    friction_coeff=best_params.friction_coeff,
                    contact_stiffness=best_params.contact_stiffness,
                    wrist_mount_offset=best_params.wrist_mount_offset,
                    table_yaw_rad=float(np.clip(v[3], -0.5, 0.5)),
                    object_yaw_rad=best_params.object_yaw_rad,
                )
                for v in pop
            ]
            results = self._evaluate_population_parallel(cands)
            losses = np.array([r.total_objective_loss for r in results], dtype=np.float64)
            passed_cnt = sum(1 for r in results if r.passed_both)
            for c, r in zip(cands, results):
                if r.total_objective_loss < best_eval.total_objective_loss:
                    best_eval = r
                    best_params = c
            self.tell(pop, losses, generation=gen)
            stage1_history.append(
                {
                    "stage": 1,
                    "generation": gen,
                    "best_loss": float(best_eval.total_objective_loss),
                    "num_passed_validity_gate": passed_cnt,
                }
            )

        # --- Stage 2: Object scale/orientation, contact friction/stiffness, wrist offset (7-D) ---
        stage1_table = best_params
        s2_init = np.array(
            [
                stage1_table.object_scale,
                stage1_table.object_yaw_rad,
                stage1_table.friction_coeff,
                stage1_table.contact_stiffness / 2500.0,
                stage1_table.wrist_mount_offset[0],
                stage1_table.wrist_mount_offset[1],
                stage1_table.wrist_mount_offset[2],
            ],
            dtype=np.float64,
        )
        self._init_cma_state(s2_init, sigma=0.06)

        for gen in range(stage2_generations):
            pop = self.ask()
            cands = [
                Real2SimSceneParams(
                    table_height=stage1_table.table_height,
                    table_xy_offset=stage1_table.table_xy_offset,
                    table_yaw_rad=stage1_table.table_yaw_rad,
                    object_scale=float(np.clip(v[0], 0.75, 1.35)),
                    object_yaw_rad=float(np.clip(v[1], -math.pi, math.pi)),
                    friction_coeff=float(np.clip(v[2], 0.15, 2.00)),
                    contact_stiffness=float(np.clip(v[3] * 2500.0, 400.0, 10000.0)),
                    wrist_mount_offset=(
                        float(np.clip(v[4], -0.06, 0.06)),
                        float(np.clip(v[5], -0.06, 0.06)),
                        float(np.clip(v[6], -0.06, 0.06)),
                    ),
                )
                for v in pop
            ]
            results = self._evaluate_population_parallel(cands)
            losses = np.array([r.total_objective_loss for r in results], dtype=np.float64)
            passed_cnt = sum(1 for r in results if r.passed_both)
            for c, r in zip(cands, results):
                if r.total_objective_loss < best_eval.total_objective_loss:
                    best_eval = r
                    best_params = c
            self.tell(pop, losses, generation=gen)
            stage2_history.append(
                {
                    "stage": 2,
                    "generation": gen,
                    "best_loss": float(best_eval.total_objective_loss),
                    "num_passed_validity_gate": passed_cnt,
                }
            )

        # Restore 9-D CMA state on best parameters
        self._init_cma_state(best_params.to_vector(), sigma=0.04)

        return {
            "calibrated_params": best_params,
            "calibrated_params_dict": best_params.to_dict(),
            "initial_evaluation": initial_eval,
            "final_evaluation": best_eval,
            "population_size": self.population_size,
            "stage1_generations": stage1_generations,
            "stage2_generations": stage2_generations,
            "passed_validity_gate": best_eval.passed_both,
            "physics_backend": "mujoco",
            "stage1_history": stage1_history,
            "stage2_history": stage2_history,
        }
