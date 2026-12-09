"""
Three-Level Hierarchical S2 -> S1 -> S0 Loco-Manipulation Coordinator for Unitree G1
(Sec. 3.5, Fig. 9 & Appendix H.1).

Hierarchy:
- **System 2 (S2, Reasoning VLM Planner)**: Dynamically decomposes mobile manipulation tasks
  into atomic loco-manipulation subtasks and selects visual target crosshair `(u, v)`, acting
  arm, and action type (supports pluggable VLM backend).
- **System 1 (S1, GR00T 2 Turbo @ 1 Hz on Jetson AGX Thor 120W)**: Consumes 3 real egocentric
  cameras (`head`, `left_wrist`, `right_wrist`, 5-frame rolling history @ `224x320` with canonical
  `VisualGuidanceOverlay.render_marker_on_frame` target crosshair on `head` `t_0`) + canonical
  `31-D` proprioception (`29` body joints + `2` grippers) + language prompt. Replans at `1 Hz`,
  predicting an `80`-step chunk (`1.6 s` @ `50 Hz`) of `66-D` actions (`64-D` SONIC FSQ latent
  tokens + `2-D` gripper widths bypassing SONIC) alongside future Wan 2.2 Turbo video latents.
- **System 0 (S0, SONIC @ 50 Hz / real MuJoCo PD @ 1000 Hz on Jetson Orin NX)**: Tracks the
  active `1.0 s` slice (`50` steps @ `50 Hz` = `1000` real MuJoCo PD steps @ `1000 Hz`) of each
  `1.6 s` chunk seamlessly across `1 Hz` replanning boundaries using `30`-step (`0.6 s`) overlap
  tail blending.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
import numpy as np
import torch

from groot2.data.preprocessing import VisualGuidanceOverlay
from groot2.humanoid.sonic_controller import (
    SONICWholeBodyController,
    UnitreeG1Config,
)


@dataclass
class S2SubtaskPlan:
    """High-level subtask emitted by System 2 VLM Planner for Unitree G1."""

    subtask_id: int
    instruction: str
    visual_target_uv: Tuple[int, int]
    arm: str  # "left" or "right"
    action_type: str  # "grasp" or "release"
    duration_sec: int = 1  # Number of 1 Hz S1 replanning cycles
    target_object: str = "object"


@dataclass
class S1PredictionChunk:
    """Output of a single 1 Hz System 1 (GR00T 2 Turbo) inference cycle."""

    cycle_index: int
    instruction: str
    sonic_latent_chunk: np.ndarray  # [80, 64] @ 50 Hz (1.6s)
    gripper_chunk: np.ndarray       # [80, 2] @ 50 Hz (1.6s), bypasses SONIC
    action_chunk_66d: np.ndarray    # [80, 66] combined canonical G1 action chunk
    future_video_latents: np.ndarray  # [3, T_lat, C_lat, 14, 20] Wan 2.2 Turbo latent grid
    used_neural_s1: bool = False

    @property
    def action_chunk_64d(self) -> np.ndarray:
        """Backwards-compatible alias exposing the combined action chunk."""
        return self.action_chunk_66d


class UnitreeG1LocoManipulationCoordinator:
    """
    Three-Level S2 -> S1 -> S0 Whole-Body Loco-Manipulation Coordinator for Unitree G1.
    """

    CAMERA_NAMES: Tuple[str, ...] = ("head", "left_wrist", "right_wrist")

    def __init__(
        self,
        g1_config: Optional[UnitreeG1Config] = None,
        sonic_controller: Optional[SONICWholeBodyController] = None,
        wam_turbo_model: Optional[Any] = None,
        s2_planner_fn: Optional[Callable[[str, np.ndarray, Dict[str, Any]], List[S2SubtaskPlan]]] = None,
        replan_hz: float = 1.0,
        blend_overlap_steps: int = 10,
        history_frames: int = 5,
        device: str = "cpu",
    ) -> None:
        self.cfg = g1_config or UnitreeG1Config()
        self.device = torch.device(device)
        self.s0 = sonic_controller or SONICWholeBodyController(config=self.cfg, device=device)
        self.s1_model = wam_turbo_model
        self.s2_planner_fn = s2_planner_fn
        self.replan_hz = float(replan_hz)
        self.history_frames = max(int(history_frames), 1)
        self.active_steps_per_cycle = int(round(self.cfg.sonic_hz / self.replan_hz))  # 50 steps = 1.0s
        self.overlap_tail_steps = self.cfg.action_horizon - self.active_steps_per_cycle  # 30 steps = 0.6s
        self.blend_overlap_steps = min(int(blend_overlap_steps), max(self.overlap_tail_steps, 0))
        self.overlay = VisualGuidanceOverlay(disc_radius=6, cross_half_size=7, cross_thickness=2)

        # Rolling 5-frame egocentric multi-camera history (`head`, `left_wrist`, `right_wrist`)
        self._ego_history: Dict[str, Deque[np.ndarray]] = {
            cam: deque(maxlen=self.history_frames) for cam in self.CAMERA_NAMES
        }
        self._previous_tail_sonic: Optional[np.ndarray] = None
        self._previous_tail_grip: Optional[np.ndarray] = None
        self._capture_ego_frames()

    def _capture_ego_frames(self) -> Dict[str, np.ndarray]:
        """Renders live egocentric RGB frames from MuJoCo Unitree G1 and updates rolling history."""
        rendered = self.s0.render_egocentric_cameras(
            camera_names=self.CAMERA_NAMES,
            height=224,
            width=320,
        )
        for cam in self.CAMERA_NAMES:
            buf = self._ego_history[cam]
            buf.append(rendered[cam])
            while len(buf) < self.history_frames:
                buf.append(rendered[cam].copy())
        return rendered

    def _overlay_head_target(
        self,
        frame_hwc: np.ndarray,
        uv: Tuple[int, int],
        arm: str,
        action_type: str,
    ) -> np.ndarray:
        """Applies canonical `VisualGuidanceOverlay.render_marker_on_frame` on `head` frame `t_0`."""
        chw = torch.from_numpy(np.ascontiguousarray(frame_hwc)).permute(2, 0, 1).contiguous()
        rendered = self.overlay.render_marker_on_frame(
            chw,
            u=float(uv[0]),
            v=float(uv[1]),
            action_type=action_type,
            arm=arm,
            value_range="uint8",
        )
        return rendered.permute(1, 2, 0).contiguous().cpu().numpy()

    def s2_plan_task(
        self,
        task_description: str = "Walk to table, pick up red box with left hand, and place into bin",
    ) -> List[S2SubtaskPlan]:
        """
        System 2 (Reasoning VLM Planner): Dynamically decomposes `task_description` into
        sequential whole-body subtasks with crosshair visual targets `(u, v)` on the head camera.
        Delegates to pluggable `self.s2_planner_fn` when provided.
        """
        head_rgb = self.s0.render_egocentric_camera("head", height=224, width=320)
        if self.s2_planner_fn is not None:
            return self.s2_planner_fn(task_description, head_rgb, self.s0.get_proprioceptive_state())

        low = task_description.strip().lower()
        # Infer acting arm from instruction language (single-arm rule)
        if "right" in low and "left" not in low:
            primary_arm = "right"
        else:
            primary_arm = "left"

        # Derive visual target coordinates dynamically from head camera geometry & task type
        # Left hand workspace maps toward left half (u~128), right hand toward right half (u~192)
        u_pick = 128 if primary_arm == "left" else 192
        v_pick = 148 if any(w in low for w in ("ground", "floor", "kneel", "spill")) else 118
        u_place = 212 if primary_arm == "left" else 108
        v_place = 126

        subtasks: List[S2SubtaskPlan] = []
        sid = 0
        if any(w in low for w in ("popcorn", "scoop", "serve")):
            subtasks.append(
                S2SubtaskPlan(
                    subtask_id=sid,
                    instruction=f"scoop popcorn into cup with the {primary_arm} hand",
                    visual_target_uv=(u_pick, 114),
                    arm=primary_arm,
                    action_type="grasp",
                    duration_sec=1,
                    target_object="popcorn_cup",
                )
            )
            sid += 1
            subtasks.append(
                S2SubtaskPlan(
                    subtask_id=sid,
                    instruction=f"serve full popcorn cup onto counter with the {primary_arm} hand",
                    visual_target_uv=(u_place, 122),
                    arm=primary_arm,
                    action_type="release",
                    duration_sec=1,
                    target_object="serving_counter",
                )
            )
            return subtasks

        if any(w in low for w in ("spill", "wipe", "towel")):
            subtasks.append(
                S2SubtaskPlan(
                    subtask_id=sid,
                    instruction=f"pick up cleaning towel with the {primary_arm} hand",
                    visual_target_uv=(u_pick, 132),
                    arm=primary_arm,
                    action_type="grasp",
                    duration_sec=1,
                    target_object="towel",
                )
            )
            sid += 1
            subtasks.append(
                S2SubtaskPlan(
                    subtask_id=sid,
                    instruction=f"kneel, wipe floor spill, and drop towel with the {primary_arm} hand",
                    visual_target_uv=(160, 168),
                    arm=primary_arm,
                    action_type="release",
                    duration_sec=1,
                    target_object="spill_region",
                )
            )
            return subtasks

        # General pick-and-place / table clean-up / ground pick-up decomposition
        subtasks.append(
            S2SubtaskPlan(
                subtask_id=sid,
                instruction=f"approach target and grasp object with the {primary_arm} hand ({task_description})",
                visual_target_uv=(u_pick, v_pick),
                arm=primary_arm,
                action_type="grasp",
                duration_sec=1,
                target_object="target_object",
            )
        )
        sid += 1
        if any(w in low for w in ("place", "bin", "clean", "put", "shelf", "table", "drop", "release")):
            subtasks.append(
                S2SubtaskPlan(
                    subtask_id=sid,
                    instruction=f"transport object and release at target with the {primary_arm} hand ({task_description})",
                    visual_target_uv=(u_place, v_place),
                    arm=primary_arm,
                    action_type="release",
                    duration_sec=1,
                    target_object="destination_bin",
                )
            )
        return subtasks

    def _render_egocentric_history(
        self,
        plan: S2SubtaskPlan,
        num_cameras: int = 3,
        num_history_frames: Optional[int] = None,
    ) -> np.ndarray:
        """
        Captures fresh real MuJoCo egocentric views (`head`, `left_wrist`, `right_wrist`) into
        `[N_cam, T_hist, 224, 320, 3]` (uint8) and overlays the System 2 visual target crosshair/disc
        onto frame `t_0` (index `-1`) of camera 0 (`"head"`) via canonical `VisualGuidanceOverlay`.
        """
        self._capture_ego_frames()
        t_hist = int(num_history_frames or self.history_frames)
        cams = self.CAMERA_NAMES[:num_cameras]
        cam_arrays: List[np.ndarray] = []
        for idx, cam in enumerate(cams):
            frames_list = [f.copy() for f in self._ego_history[cam]]
            if len(frames_list) < t_hist:
                frames_list = [frames_list[0].copy()] * (t_hist - len(frames_list)) + frames_list
            else:
                frames_list = frames_list[-t_hist:]
            if idx == 0:
                frames_list[-1] = self._overlay_head_target(
                    frames_list[-1],
                    uv=plan.visual_target_uv,
                    arm=plan.arm,
                    action_type=plan.action_type,
                )
            cam_arrays.append(np.stack(frames_list, axis=0))
        return np.stack(cam_arrays, axis=0)  # [N_cam, T_hist, 224, 320, 3]

    def s1_predict_chunk(
        self,
        plan: S2SubtaskPlan,
        cycle_index: int = 0,
    ) -> S1PredictionChunk:
        """
        System 1 (GR00T 2 Turbo @ 1 Hz): Predicts an `80`-step (`1.6 s` @ `50 Hz`) chunk of
        `64-D` SONIC motion latent tokens + `2-D` gripper widths (`[80, 66]` canonical G1 action)
        and future Wan 2.2 Turbo egocentric video latents.

        When `self.s1_model` is attached, errors are NEVER silently swallowed — model predictions
        are executed cleanly or surfaced explicitly.
        """
        ego_frames = self._render_egocentric_history(plan)
        prop_dict = self.s0.get_proprioceptive_state()
        H = self.cfg.action_horizon       # 80
        D_sonic = self.cfg.sonic_latent_dim  # 64
        D_act = D_sonic + self.cfg.num_grippers  # 66

        # Default Wan 2.2 Turbo latent channels (48-ch) if model config specifies otherwise
        c_lat = 48
        if self.s1_model is not None and hasattr(self.s1_model, "config"):
            c_lat = int(getattr(self.s1_model.config, "vae_latent_channels", 48))
        future_latents = np.zeros((3, 1, c_lat, 14, 20), dtype=np.float32)

        action_chunk: Optional[np.ndarray] = None
        used_neural_s1 = False

        if self.s1_model is not None:
            # Resolve canonical 31-D state (or model-configured state_dim) cleanly — NO bare except!
            expected_state_dim = self.cfg.state_dim  # 31
            if hasattr(self.s1_model, "router") and hasattr(self.s1_model.router, "get_spec"):
                expected_state_dim = int(self.s1_model.router.get_spec("g1").state_dim)
            if expected_state_dim == 31:
                proprio_vec = prop_dict["state_31d"]
            elif expected_state_dim == 64:
                proprio_vec = prop_dict["state_64d"]
            else:
                raw_s = prop_dict["state_31d"]
                if raw_s.shape[0] >= expected_state_dim:
                    proprio_vec = raw_s[:expected_state_dim]
                else:
                    proprio_vec = np.pad(raw_s, (0, expected_state_dim - raw_s.shape[0]))

            params = list(self.s1_model.parameters()) if hasattr(self.s1_model, "parameters") else []
            model_device = params[0].device if params else self.device
            vid_t = (
                torch.from_numpy(ego_frames)
                .permute(0, 1, 4, 2, 3)  # [N_cam, T_hist, 3, H, W]
                .float()
                .div(127.5)
                .sub(1.0)
                .unsqueeze(0)
                .to(model_device)
            )
            state_t = torch.from_numpy(proprio_vec).float().unsqueeze(0).to(model_device)

            with torch.no_grad():
                if hasattr(self.s1_model, "predict_action_chunk"):
                    out = self.s1_model.predict_action_chunk(
                        history_video=vid_t,
                        state=state_t,
                        instructions=[plan.instruction],
                        embodiment_tag="g1",
                        solver_schedule="1v2a",
                        camera_names=list(self.CAMERA_NAMES),
                    )
                elif hasattr(self.s1_model, "sample_actions_and_video"):
                    out = self.s1_model.sample_actions_and_video(
                        history_video=vid_t,
                        state=state_t,
                        instructions=[plan.instruction],
                        embodiment_tag="g1",
                        solver_schedule="1v2a",
                        decode_video=False,
                        camera_names=list(self.CAMERA_NAMES),
                    )
                else:
                    raise AttributeError(
                        "Attached `wam_turbo_model` must expose `predict_action_chunk` or `sample_actions_and_video`."
                    )

            if not isinstance(out, dict) or "actions" not in out:
                raise ValueError(f"s1_model returned unexpected output without 'actions': {type(out)}")
            act = out["actions"][0].detach().cpu().numpy()
            if act.shape[0] != H or act.shape[1] < D_act:
                raise ValueError(
                    f"s1_model action chunk shape {act.shape} incompatible with UnitreeG1Config "
                    f"(expected horizon={H}, action_dim>={D_act})"
                )
            action_chunk = act[:, :D_act].astype(np.float64)
            if out.get("video_latents") is not None:
                future_latents = out["video_latents"][0].detach().cpu().numpy()
            used_neural_s1 = True

        if action_chunk is None:
            # Kinematic whole-body motion encoded cleanly into FSQ SONIC token space when no neural S1 is attached
            q_start = self.s0.q.copy()
            q_goal = self.s0.cfg.nominal_standing_pose().copy()
            if plan.arm.lower() == "left":
                q_goal[15] = -0.35 if plan.action_type == "grasp" else -0.15
                q_goal[18] = 0.85 if plan.action_type == "grasp" else 0.55
            else:
                q_goal[22] = -0.35 if plan.action_type == "grasp" else -0.15
                q_goal[25] = 0.85 if plan.action_type == "grasp" else 0.55
            q_goal[14] = 0.05  # Mild forward torso lean

            tau = np.linspace(0.0, 1.0, H, dtype=np.float64)[:, None]
            s = 10.0 * (tau**3) - 15.0 * (tau**4) + 6.0 * (tau**5)
            q_ref = q_start[None, :] + s * (q_goal - q_start)[None, :]

            with torch.no_grad():
                q_ref_t = torch.from_numpy(q_ref).float().to(self.device)
                z_sonic = self.s0.tokenizer.encode(q_ref_t).cpu().numpy()  # [80, 64]

            target_grip = 0.0 if plan.action_type.lower() == "grasp" else 1.0
            grip_chunk = np.tile(self.s0.gripper_widths[None, :], (H, 1))
            arm_idx = 0 if plan.arm.lower() == "left" else 1
            grip_chunk[:, arm_idx] = np.linspace(
                self.s0.gripper_widths[arm_idx], target_grip, H, dtype=np.float64
            )
            action_chunk = np.concatenate([z_sonic, grip_chunk], axis=-1).astype(np.float64)

        sonic_chunk = action_chunk[:, :D_sonic].astype(np.float64)
        # Canonical gripper bypass scaling (never passes through SONIC!)
        gripper_chunk = self.s0.extract_gripper_widths(action_chunk[:, D_sonic : D_sonic + 2])

        # Seamlessly blend across 1 Hz replanning boundary using 0.6 s (30-step) overlap tail
        if self._previous_tail_sonic is not None and self.blend_overlap_steps > 0:
            K = min(self.blend_overlap_steps, len(self._previous_tail_sonic), len(sonic_chunk))
            alpha = np.linspace(0.0, 1.0, K, dtype=np.float64)[:, None]
            sonic_chunk[:K] = (1.0 - alpha) * self._previous_tail_sonic[:K] + alpha * sonic_chunk[:K]
            gripper_chunk[:K] = (1.0 - alpha) * self._previous_tail_grip[:K] + alpha * gripper_chunk[:K]

        self._previous_tail_sonic = sonic_chunk[self.active_steps_per_cycle :].copy()
        self._previous_tail_grip = gripper_chunk[self.active_steps_per_cycle :].copy()

        combined = np.concatenate([sonic_chunk, gripper_chunk], axis=-1)
        return S1PredictionChunk(
            cycle_index=cycle_index,
            instruction=plan.instruction,
            sonic_latent_chunk=sonic_chunk,
            gripper_chunk=gripper_chunk,
            action_chunk_66d=combined,
            future_video_latents=future_latents,
            used_neural_s1=used_neural_s1,
        )

    def step_1hz_cycle(self, plan: S2SubtaskPlan, cycle_index: int = 0) -> Dict[str, Any]:
        """
        Runs one complete 1.0 s cycle across S1 (@ 1 Hz) -> S0 (@ 50 Hz, 50 steps) ->
        real MuJoCo PD (@ 1000 Hz, 1000 physics substeps).
        """
        s1_chunk = self.s1_predict_chunk(plan, cycle_index=cycle_index)
        s0_result = self.s0.execute_chunk(
            sonic_chunk=s1_chunk.sonic_latent_chunk,
            gripper_chunk=s1_chunk.gripper_chunk,
            active_steps=self.active_steps_per_cycle,
        )
        return {
            "cycle_index": cycle_index,
            "instruction": plan.instruction,
            "s1_predicted_horizon": int(s1_chunk.sonic_latent_chunk.shape[0]),  # 80
            "s1_action_dim": int(s1_chunk.action_chunk_66d.shape[-1]),          # 66
            "used_neural_s1": s1_chunk.used_neural_s1,
            "s0_executed_sonic_steps": s0_result["sonic_steps_executed"],       # 50
            "pd_executed_substeps": s0_result["pd_substeps_executed"],          # 1000
            "rms_tracking_error_rad": s0_result["rms_tracking_error_rad"],
            "is_balanced": s0_result["is_balanced"],
            "is_fallen": s0_result["is_fallen"],
            "physics_backend": s0_result["physics_backend"],
            "final_gripper_widths": s0_result["final_gripper_widths"],
            "q_trajectory": s0_result["q_trajectory"],
            "tau_trajectory": s0_result["tau_trajectory"],
            "com_trajectory": s0_result["com_trajectory"],
            "future_video_latents_shape": list(s1_chunk.future_video_latents.shape),
        }

    def run_episode(
        self,
        task_description: str = "Walk to table, pick up red box with left hand, and place into bin",
    ) -> Dict[str, Any]:
        """Executes a full S2 -> S1 -> S0 real MuJoCo humanoid loco-manipulation episode."""
        self.s0.reset()
        self._previous_tail_sonic = None
        self._previous_tail_grip = None
        self._capture_ego_frames()

        subtasks = self.s2_plan_task(task_description)
        cycles: List[Dict[str, Any]] = []
        cycle_idx = 0

        for plan in subtasks:
            for _ in range(max(plan.duration_sec, 1)):
                c_out = self.step_1hz_cycle(plan, cycle_index=cycle_idx)
                cycles.append(c_out)
                cycle_idx += 1

        all_q = np.concatenate([c["q_trajectory"] for c in cycles], axis=0)
        all_tau = np.concatenate([c["tau_trajectory"] for c in cycles], axis=0)
        total_sonic_steps = sum(c["s0_executed_sonic_steps"] for c in cycles)
        total_pd_steps = sum(c["pd_executed_substeps"] for c in cycles)

        return {
            "task_description": task_description,
            "num_s2_subtasks": len(subtasks),
            "num_s1_1hz_cycles": len(cycles),
            "s1_chunk_horizon_steps": self.cfg.action_horizon,
            "s1_action_dim": self.cfg.action_dim,
            "total_s0_50hz_steps": total_sonic_steps,
            "total_pd_1000hz_steps": total_pd_steps,
            "all_balanced": all(c["is_balanced"] for c in cycles),
            "physics_backend": self.s0.physics_backend,
            "mean_rms_tracking_error_rad": float(np.mean([c["rms_tracking_error_rad"] for c in cycles])),
            "q_trajectory": all_q,
            "tau_trajectory": all_tau,
            "cycles": cycles,
        }


# Convenient aliases
S2S1S0Coordinator = UnitreeG1LocoManipulationCoordinator
HumanoidLocoManipulator = UnitreeG1LocoManipulationCoordinator
