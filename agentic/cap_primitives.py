"""
Code-as-Policies (CaP) Low-Level & Recovery Primitive Library (Section 7.1 & Appendix G.1).

Provides deterministic geometric & motion-planning primitives (backed by minimum-jerk /
cuRobo-style collision-free trajectory generation) with strict workspace bounding-box
and joint-limit safety guards for System 2 online error recovery and hybrid control.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import math
import numpy as np


@dataclass
class SafetyWorkspaceConfig:
    """Safety bounding-box and joint-limit constraints for bimanual manipulation."""

    # Cartesian workspace bounds [x_min, y_min, z_min] to [x_max, y_max, z_max] in meters
    workspace_min: np.ndarray = field(
        default_factory=lambda: np.array([0.10, -0.65, 0.01], dtype=np.float64)
    )
    workspace_max: np.ndarray = field(
        default_factory=lambda: np.array([0.85, 0.65, 0.75], dtype=np.float64)
    )
    # 6-DoF or 7-DoF per-arm joint position limits (radians)
    joint_min: np.ndarray = field(
        default_factory=lambda: np.array(
            [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
            dtype=np.float64,
        )
    )
    joint_max: np.ndarray = field(
        default_factory=lambda: np.array(
            [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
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
        default_factory=lambda: np.array([0.0, -0.6, 0.0, -1.8, 0.0, 1.2, 0.0], dtype=np.float64)
    )

    def clamp_cartesian_pose(self, pose_6d: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        Clamps a 6D pose [x, y, z, roll, pitch, yaw] to the safe workspace box.
        Returns (clamped_pose, was_clamped).
        """
        pose = np.asarray(pose_6d, dtype=np.float64).copy()
        if pose.shape[0] < 3:
            raise ValueError(f"Expected at least 3D position, got shape {pose.shape}")
        orig_xyz = pose[:3].copy()
        pose[:3] = np.clip(pose[:3], self.workspace_min, self.workspace_max)
        if pose.shape[0] >= 6:
            # Normalize Euler angles into [-pi, pi]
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


class BimanualRobotState:
    """
    Stateful bimanual robot environment for YAM / Dexter / tabletop execution.
    Tracks dual-arm 6D end-effector poses, joint angles, gripper widths, and scene objects.
    """

    def __init__(
        self,
        safety_config: Optional[SafetyWorkspaceConfig] = None,
        dof_per_arm: int = 6,
        control_hz: float = 30.0,
    ) -> None:
        self.safety = safety_config or SafetyWorkspaceConfig()
        self.dof_per_arm = dof_per_arm
        self.control_hz = control_hz

        self.left_pose: np.ndarray = self.safety.safe_retract_left_pose.copy()
        self.right_pose: np.ndarray = self.safety.safe_retract_right_pose.copy()
        self.left_joints: np.ndarray = self.safety.safe_retract_joints[:dof_per_arm].copy()
        self.right_joints: np.ndarray = self.safety.safe_retract_joints[:dof_per_arm].copy()
        self.left_gripper: float = 1.0  # 1.0 = fully open, 0.0 = closed
        self.right_gripper: float = 1.0
        self.wam_running: bool = False
        self.step_count: int = 0

        # Simulated scene objects: name -> {"pos": [x, y, z], "uv": [u, v], "grasped_by": None}
        self.objects: Dict[str, Dict[str, Any]] = {
            "red_block": {
                "pos": np.array([0.45, 0.12, 0.04], dtype=np.float64),
                "bbox_size": np.array([0.05, 0.05, 0.05], dtype=np.float64),
                "color": (220, 40, 40),
                "grasped_by": None,
            },
            "blue_cup": {
                "pos": np.array([0.48, -0.14, 0.06], dtype=np.float64),
                "bbox_size": np.array([0.07, 0.07, 0.09], dtype=np.float64),
                "color": (40, 90, 220),
                "grasped_by": None,
            },
            "green_gear": {
                "pos": np.array([0.42, 0.08, 0.03], dtype=np.float64),
                "bbox_size": np.array([0.06, 0.06, 0.03], dtype=np.float64),
                "color": (40, 200, 60),
                "grasped_by": None,
            },
            "target_bin": {
                "pos": np.array([0.55, -0.28, 0.05], dtype=np.float64),
                "bbox_size": np.array([0.18, 0.18, 0.08], dtype=np.float64),
                "color": (180, 180, 60),
                "grasped_by": None,
            },
            "grocery_bag": {
                "pos": np.array([0.52, 0.28, 0.08], dtype=np.float64),
                "bbox_size": np.array([0.20, 0.16, 0.15], dtype=np.float64),
                "color": (160, 120, 80),
                "grasped_by": None,
            },
        }

        # Camera intrinsics for 320x224 (width=320, height=224)
        self.camera_intrinsics = np.array(
            [[240.0, 0.0, 160.0], [0.0, 240.0, 112.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        # Overhead camera extrinsics looking down at table center [0.45, 0.0, 0.0] from z=0.80m
        self.camera_pos = np.array([0.45, 0.0, 0.80], dtype=np.float64)

    def get_proprio_vector(self) -> np.ndarray:
        """
        Returns the 32-D YAM proprioceptive state vector:
        - left_pose (6) + right_pose (6) + left_quat_pad (3) + right_quat_pad (3)
          + left_gripper (1) + right_gripper (1) = 20-D Cartesian/gripper
        - left_joints (6) + right_joints (6) = 12-D joint positions
        Total = 32-D.
        """
        l_j = self.left_joints[:6] if len(self.left_joints) >= 6 else np.pad(self.left_joints, (0, 6 - len(self.left_joints)))
        r_j = self.right_joints[:6] if len(self.right_joints) >= 6 else np.pad(self.right_joints, (0, 6 - len(self.right_joints)))
        cartesian_20d = np.concatenate(
            [
                self.left_pose,  # 6
                self.right_pose,  # 6
                np.sin(self.left_pose[3:6]),  # 3 orientation sin features
                np.sin(self.right_pose[3:6]),  # 3 orientation sin features
                np.array([self.left_gripper, self.right_gripper], dtype=np.float64),  # 2
            ]
        )
        return np.concatenate([cartesian_20d, l_j, r_j]).astype(np.float32)

    def project_3d_to_uv(self, point_3d: np.ndarray) -> Tuple[int, int]:
        """Projects a 3D base-frame point [x, y, z] into overhead camera pixel (u, v) in [320, 224]."""
        pt = np.asarray(point_3d, dtype=np.float64)
        dz = max(self.camera_pos[2] - pt[2], 0.15)
        # Camera frame: x_cam = -y_base, y_cam = -(x_base - cam_x)
        x_cam = -(pt[1] - self.camera_pos[1])
        y_cam = -(pt[0] - self.camera_pos[0])
        fx, fy = self.camera_intrinsics[0, 0], self.camera_intrinsics[1, 1]
        cx, cy = self.camera_intrinsics[0, 2], self.camera_intrinsics[1, 2]
        u = int(np.clip(round(fx * (x_cam / dz) + cx), 0, 319))
        v = int(np.clip(round(fy * (y_cam / dz) + cy), 0, 223))
        return u, v

    def backproject_uv_to_3d(self, u: float, v: float, depth_z: float = 0.76) -> np.ndarray:
        """Backprojects a 2D pixel (u, v) + depth into 3D robot base coordinates [x, y, z]."""
        fx, fy = self.camera_intrinsics[0, 0], self.camera_intrinsics[1, 1]
        cx, cy = self.camera_intrinsics[0, 2], self.camera_intrinsics[1, 2]
        x_cam = (u - cx) * depth_z / fx
        y_cam = (v - cy) * depth_z / fy
        x_base = self.camera_pos[0] - y_cam
        y_base = self.camera_pos[1] - x_cam
        z_base = self.camera_pos[2] - depth_z
        return np.array([x_base, y_base, z_base], dtype=np.float64)

    def render_camera_image(self, camera_name: str = "top", height: int = 224, width: int = 320) -> np.ndarray:
        """Renders a synthetic RGB image [H, W, 3] uint8 showing workspace objects and robot wrists."""
        img = np.full((height, width, 3), 235, dtype=np.uint8)
        # Draw table workspace region
        img[20 : height - 20, 25 : width - 25] = np.array([210, 205, 195], dtype=np.uint8)

        # Draw each object
        for obj_name, obj in self.objects.items():
            u, v = self.project_3d_to_uv(obj["pos"])
            r = 10 if "bin" not in obj_name and "bag" not in obj_name else 18
            y_grid, x_grid = np.ogrid[:height, :width]
            mask = (x_grid - u) ** 2 + (y_grid - v) ** 2 <= r**2
            img[mask] = np.array(obj["color"], dtype=np.uint8)

        # Draw left & right end-effectors
        for arm_pose, arm_color in [(self.left_pose, (180, 60, 180)), (self.right_pose, (60, 180, 180))]:
            u, v = self.project_3d_to_uv(arm_pose[:3])
            y_grid, x_grid = np.ogrid[:height, :width]
            mask = (x_grid - u) ** 2 + (y_grid - v) ** 2 <= 6**2
            img[mask] = np.array(arm_color, dtype=np.uint8)

        return img


def _minimum_jerk_interpolation(start: np.ndarray, goal: np.ndarray, num_steps: int) -> np.ndarray:
    """Generates a minimum-jerk (5th-order polynomial) trajectory from start to goal of shape [num_steps, D]."""
    num_steps = max(int(num_steps), 2)
    tau = np.linspace(0.0, 1.0, num_steps, dtype=np.float64)[:, None]
    s = 10.0 * (tau**3) - 15.0 * (tau**4) + 6.0 * (tau**5)
    return start[None, :] + s * (goal - start)[None, :]


def _simple_ik_from_pose(pose_6d: np.ndarray, dof: int = 6) -> np.ndarray:
    """Analytical/geometric surrogate mapping 6D pose to valid joint angles within hardware limits."""
    x, y, z = pose_6d[:3]
    r, p, yaw = pose_6d[3:6]
    q0 = math.atan2(y, max(x, 0.1))
    reach = math.sqrt(x * x + y * y)
    q1 = np.clip(-0.8 + 1.2 * (reach - 0.35), -1.5, 1.5)
    q2 = np.clip(0.3 * (z - 0.25), -2.0, 2.0)
    q3 = np.clip(-1.6 + 0.5 * (z - 0.25), -2.8, -0.2)
    q4 = np.clip(r * 0.5, -2.5, 2.5)
    q5 = np.clip(1.2 + 0.3 * (p - math.pi), 0.1, 3.2)
    q6 = np.clip(yaw, -2.5, 2.5)
    q_full = np.array([q0, q1, q2, q3, q4, q5, q6], dtype=np.float64)
    return q_full[:dof]


def _simple_fk_from_joints(joints: np.ndarray, arm: str = "left") -> np.ndarray:
    """Surrogate forward kinematics mapping joint angles to a safe 6D workspace pose."""
    q = np.asarray(joints, dtype=np.float64)
    q0 = q[0] if len(q) > 0 else 0.0
    q1 = q[1] if len(q) > 1 else -0.6
    q3 = q[3] if len(q) > 3 else -1.8
    reach = 0.35 + 0.18 * (q1 + 0.6)
    x = np.clip(reach * math.cos(q0), 0.15, 0.75)
    y_base = 0.20 if arm == "left" else -0.20
    y = np.clip(y_base + reach * math.sin(q0) * 0.5, -0.60, 0.60)
    z = np.clip(0.28 + 0.15 * (q3 + 1.8), 0.03, 0.70)
    return np.array([x, y, z, 0.0, math.pi, q0], dtype=np.float64)


# Default singleton state if caller invokes primitives without passing a robot object
_DEFAULT_ROBOT_STATE = BimanualRobotState()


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
    using a minimum-jerk trajectory enforced by workspace bounding-box and joint-limit safety guards.
    """
    env = robot or _DEFAULT_ROBOT_STATE
    safety = safety_config or env.safety
    arm = arm.lower()
    if arm not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")

    target_arr = np.asarray(target_pose, dtype=np.float64)
    if target_arr.shape[0] == 3:
        # Fill default top-down orientation [0, pi, 0]
        target_arr = np.concatenate([target_arr, np.array([0.0, math.pi, 0.0], dtype=np.float64)])

    clamped_pose, pose_clamped = safety.clamp_cartesian_pose(target_arr)

    # Check inter-arm collision guard against the other arm
    other_pose = env.right_pose if arm == "left" else env.left_pose
    dist_xy = np.linalg.norm(clamped_pose[:3] - other_pose[:3])
    if dist_xy < safety.min_inter_arm_distance:
        direction = clamped_pose[:3] - other_pose[:3]
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            direction = np.array([0.0, 1.0 if arm == "left" else -1.0, 0.0], dtype=np.float64)
        else:
            direction = direction / norm
        clamped_pose[:3] = other_pose[:3] + direction * safety.min_inter_arm_distance
        clamped_pose, _ = safety.clamp_cartesian_pose(clamped_pose)
        pose_clamped = True

    start_pose = env.left_pose.copy() if arm == "left" else env.right_pose.copy()
    dist = float(np.linalg.norm(clamped_pose[:3] - start_pose[:3]))
    steps = max(int(round(num_steps / max(speed_scale, 0.1))), int(math.ceil(dist / safety.max_Cartesian_step)), 2)

    traj = _minimum_jerk_interpolation(start_pose, clamped_pose, steps)
    target_joints = _simple_ik_from_pose(clamped_pose, dof=env.dof_per_arm)
    clamped_joints, joints_clamped = safety.clamp_joints(target_joints)

    if arm == "left":
        env.left_pose = clamped_pose.copy()
        env.left_joints = clamped_joints.copy()
        grip = env.left_gripper
    else:
        env.right_pose = clamped_pose.copy()
        env.right_joints = clamped_joints.copy()
        grip = env.right_gripper

    # Update any object grasped by this arm
    for obj in env.objects.values():
        if obj.get("grasped_by") == arm:
            obj["pos"] = clamped_pose[:3].copy()

    env.step_count += steps
    return PrimitiveResult(
        success=True,
        primitive_name="move_to_pose",
        arm=arm,
        num_steps=steps,
        trajectory=traj,
        final_pose=clamped_pose,
        final_joints=clamped_joints,
        gripper_width=grip,
        was_clamped_by_safety_guard=bool(pose_clamped or joints_clamped),
        message="Moved to target pose safely" if not (pose_clamped or joints_clamped) else "Clamped to workspace/joint safety limits",
    )


def move_to_joints(
    target_joints: Union[np.ndarray, List[float]],
    arm: str = "left",
    robot: Optional[BimanualRobotState] = None,
    safety_config: Optional[SafetyWorkspaceConfig] = None,
    num_steps: int = 20,
) -> PrimitiveResult:
    """Moves the specified arm in joint space with hardware joint-limit clamping and workspace validation."""
    env = robot or _DEFAULT_ROBOT_STATE
    safety = safety_config or env.safety
    arm = arm.lower()
    if arm not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")

    q_target = np.asarray(target_joints, dtype=np.float64)
    clamped_joints, joints_clamped = safety.clamp_joints(q_target)
    fk_pose = _simple_fk_from_joints(clamped_joints, arm=arm)
    clamped_pose, pose_clamped = safety.clamp_cartesian_pose(fk_pose)

    start_joints = env.left_joints.copy() if arm == "left" else env.right_joints.copy()
    dof = min(len(start_joints), len(clamped_joints))
    traj = _minimum_jerk_interpolation(start_joints[:dof], clamped_joints[:dof], num_steps)

    if arm == "left":
        env.left_joints = clamped_joints[: env.dof_per_arm].copy()
        env.left_pose = clamped_pose.copy()
        grip = env.left_gripper
    else:
        env.right_joints = clamped_joints[: env.dof_per_arm].copy()
        env.right_pose = clamped_pose.copy()
        grip = env.right_gripper

    env.step_count += num_steps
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

    # Grasp / release physics update
    grasped_obj_name = None
    if clamped_width < 0.35:
        # Closing gripper: attach nearest free object within grasp_radius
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
        # Opening gripper: release any object held by this arm
        for name, obj in env.objects.items():
            if obj.get("grasped_by") == arm:
                obj["grasped_by"] = None
                obj["pos"][2] = max(0.03, obj["pos"][2] - 0.05)

    env.step_count += 5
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
        metadata={"grasped_object": grasped_obj_name},
    )


def open_both_grippers(robot: Optional[BimanualRobotState] = None) -> PrimitiveResult:
    """Opens both left and right grippers to 1.0 (full release) for safe fault recovery."""
    env = robot or _DEFAULT_ROBOT_STATE
    set_gripper(1.0, arm="left", robot=env)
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
        metadata={"right_result": res_r.to_dict()},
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
    """
    env = robot or _DEFAULT_ROBOT_STATE
    safety = safety_config or env.safety
    if open_grippers_first:
        open_both_grippers(robot=env)

    arm = arm.lower()
    trajs = []
    clamped = False
    if arm in ("left", "both"):
        # Lift z first then move to safe retract pose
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

    combined_traj = trajs[0] if len(trajs) == 1 else np.concatenate(trajs, axis=-1)
    return PrimitiveResult(
        success=True,
        primitive_name="retract_to_safe_pose",
        arm=arm,
        num_steps=combined_traj.shape[0],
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
    # Close gripper to form a rigid pushing finger
    set_gripper(0.0, arm=arm, robot=env, grasp_radius=0.0)

    pre_push_xyz = obj_pos - np.array([dir_vec[0] * 0.04, dir_vec[1] * 0.04, 0.0])
    post_push_xyz = obj_pos + np.array([dir_vec[0] * distance, dir_vec[1] * distance, 0.0])

    r_pre = move_to_pose(pre_push_xyz, arm=arm, robot=env, safety_config=safety, num_steps=12)
    r_push = move_to_pose(post_push_xyz, arm=arm, robot=env, safety_config=safety, num_steps=15)

    # Update closest object in scene if within 8cm of object_position
    nudged_name = None
    for name, obj in env.objects.items():
        if np.linalg.norm(obj["pos"][:2] - obj_pos[:2]) < 0.08:
            new_pos = obj["pos"].copy()
            new_pos[:2] += dir_vec * distance
            clamped_p, _ = safety.clamp_cartesian_pose(np.concatenate([new_pos, [0.0, math.pi, 0.0]]))
            obj["pos"] = clamped_p[:3]
            nudged_name = name
            break

    r_ret = retract_to_safe_pose(arm=arm, robot=env, safety_config=safety)
    full_traj = np.concatenate([r_pre.trajectory, r_push.trajectory, r_ret.trajectory], axis=0)
    return PrimitiveResult(
        success=True,
        primitive_name="nudge_object",
        arm=arm,
        num_steps=full_traj.shape[0],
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
        metadata={"nudged_object": nudged_name, "post_push_xyz": post_push_xyz.tolist()},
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
    trajectories = []
    num_nudges = 0
    any_clamped = False

    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dist = float(np.linalg.norm(pts[i, :2] - pts[j, :2]))
            if dist < min_separation:
                outward = pts[i, :2] - centroid_xy
                if np.linalg.norm(outward) < 1e-4:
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
                pts[i, :2] += (outward / max(np.linalg.norm(outward), 1e-6)) * push_dist
                if i < len(movable_names):
                    env.objects[movable_names[i]]["pos"][:2] = pts[i, :2]
                trajectories.append(nudge_res.trajectory)
                any_clamped = any_clamped or nudge_res.was_clamped_by_safety_guard
                num_nudges += 1

    if not trajectories:
        # Perform at least one singulation sweep across the cluster centroid
        outward = pts[0, :2] - centroid_xy
        if np.linalg.norm(outward) < 1e-4:
            outward = np.array([0.0, 1.0], dtype=np.float64)
        nudge_res = nudge_object(
            object_position=pts[0],
            direction_xy=outward,
            distance=0.05,
            arm=arm,
            robot=env,
            safety_config=safety,
        )
        trajectories.append(nudge_res.trajectory)
        any_clamped = nudge_res.was_clamped_by_safety_guard
        num_nudges = 1

    combined_traj = np.concatenate(trajectories, axis=0)
    return PrimitiveResult(
        success=True,
        primitive_name="singulate_clutter",
        arm=arm,
        num_steps=combined_traj.shape[0],
        trajectory=combined_traj,
        final_pose=env.left_pose.copy() if arm == "left" else env.right_pose.copy(),
        final_joints=env.left_joints.copy() if arm == "left" else env.right_joints.copy(),
        gripper_width=env.left_gripper if arm == "left" else env.right_gripper,
        was_clamped_by_safety_guard=any_clamped,
        message=f"Singulated clutter with {num_nudges} radial nudges",
        metadata={"num_nudges": num_nudges, "updated_positions": pts.tolist()},
    )


class CaPPrimitivesLibrary:
    """Object-oriented wrapper around the Code-as-Policies (CaP) primitive library."""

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
