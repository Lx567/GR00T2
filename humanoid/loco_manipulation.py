"""
Three-Level Hierarchical S2 -> S1 -> S0 Loco-Manipulation Coordinator for Unitree G1 (Section 8.1 & Appendix H.1).

Hierarchy:
- **System 2 (S2, VLM Planner)**: Decomposes mobile manipulation tasks into atomic loco-manipulation
  subtasks and selects visual steering targets `(u, v)`, acting arm, and action type.
- **System 1 (S1, GR00T 2 Turbo @ 1 Hz on Jetson AGX Thor 120W)**: Replans every `1.0s`, predicting
  an `80`-step chunk (`1.6s` @ `50 Hz`) of SONIC whole-body latent tokens (`62-D`) + bimanual gripper
  widths (`2-D`) alongside future egocentric video latents.
- **System 0 (S0, SONIC @ 50 Hz / PD @ 1000 Hz on Jetson Orin NX)**: Tracks the active `1.0s` slice
  (`50` steps @ `50 Hz` = `1000` PD steps @ `1000 Hz`) of the `1.6s` chunk seamlessly across `1 Hz`
  replanning boundaries using cross-chunk overlap blending on the `30`-step (`0.6s`) tail.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch

from groot2.agentic.mcp_server import _render_visual_guidance_fallback
from groot2.humanoid.sonic_controller import (
    SONICMotionTokenizer,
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
    duration_sec: int = 2  # Number of 1 Hz S1 replanning cycles


@dataclass
class S1PredictionChunk:
    """Output of a single 1 Hz System 1 (GR00T 2 Turbo) inference cycle."""

    cycle_index: int
    instruction: str
    sonic_latent_chunk: np.ndarray  # [80, 62] @ 50 Hz (1.6s)
    gripper_chunk: np.ndarray  # [80, 2] @ 50 Hz (1.6s)
    action_chunk_64d: np.ndarray  # [80, 64] combined G1 action chunk
    future_video_latents: np.ndarray  # [N_cam, T_lat, 16, 14, 20] Wan 2.2 Turbo latent grid


class UnitreeG1LocoManipulationCoordinator:
    """
    Three-Level S2 -> S1 -> S0 Whole-Body Loco-Manipulation Coordinator for Unitree G1.
    """

    def __init__(
        self,
        g1_config: Optional[UnitreeG1Config] = None,
        sonic_controller: Optional[SONICWholeBodyController] = None,
        wam_turbo_model: Optional[Any] = None,
        replan_hz: float = 1.0,
        blend_overlap_steps: int = 10,
        device: str = "cpu",
    ) -> None:
        self.cfg = g1_config or UnitreeG1Config()
        self.device = torch.device(device)
        self.s0 = sonic_controller or SONICWholeBodyController(config=self.cfg, device=device)
        self.s1_model = wam_turbo_model
        self.replan_hz = float(replan_hz)
        self.active_steps_per_cycle = int(round(self.cfg.sonic_hz / self.replan_hz))  # 50 steps = 1.0s
        self.overlap_tail_steps = self.cfg.action_horizon - self.active_steps_per_cycle  # 80 - 50 = 30 steps (0.6s)
        self.blend_overlap_steps = min(int(blend_overlap_steps), self.overlap_tail_steps)

        # Carry-over 0.6s (30-step) tail from the previous 1.6s (80-step) S1 chunk for seamless boundary splicing
        self._previous_tail_sonic: Optional[np.ndarray] = None
        self._previous_tail_grip: Optional[np.ndarray] = None

    def s2_plan_task(
        self,
        task_description: str = "Walk to table, pick up red box with left hand, and place into bin",
    ) -> List[S2SubtaskPlan]:
        """
        System 2 (VLM Planner): Decomposes a mobile manipulation goal into sequential
        visual-steered subtasks for System 1.
        """
        return [
            S2SubtaskPlan(
                subtask_id=0,
                instruction=f"approach table and grasp object with left hand ({task_description})",
                visual_target_uv=(140, 118),
                arm="left",
                action_type="grasp",
                duration_sec=1,
            ),
            S2SubtaskPlan(
                subtask_id=1,
                instruction=f"stabilize torso, transport object, and release into bin ({task_description})",
                visual_target_uv=(210, 130),
                arm="left",
                action_type="release",
                duration_sec=1,
            ),
        ]

    def _render_egocentric_history(
        self,
        plan: S2SubtaskPlan,
        num_cameras: int = 3,
        num_history_frames: int = 5,
    ) -> np.ndarray:
        """
        Renders `[N_cam, T_hist=5, 224, 320, 3]` egocentric views (`head`, `left_wrist`, `right_wrist`)
        and overlays the System 2 visual steering marker on `t_0` of the `head` camera.
        """
        frames = np.full((num_cameras, num_history_frames, 224, 320, 3), 215, dtype=np.uint8)
        # Overlay visual steering disc/cross on the latest frame t_0 of camera 0 ("head")
        frames[0, -1] = _render_visual_guidance_fallback(
            frames[0, -1],
            uv=plan.visual_target_uv,
            arm=plan.arm,
            action_type=plan.action_type,
        )
        return frames

    def s1_predict_chunk(
        self,
        plan: S2SubtaskPlan,
        cycle_index: int = 0,
    ) -> S1PredictionChunk:
        """
        System 1 (GR00T 2 Turbo @ 1 Hz): Predicts an `80`-step (`1.6s` @ `50 Hz`) chunk of
        SONIC latent tokens `[80, 62]` + gripper widths `[80, 2]` (`[80, 64]` total) and
        future egocentric video latents `[3, 4, 16, 14, 20]`.
        """
        ego_frames = self._render_egocentric_history(plan)
        proprio = self.s0.get_proprioceptive_state()["state_64d"]
        H = self.cfg.action_horizon  # 80
        D_sonic = self.cfg.sonic_latent_dim  # 62

        action_64d: Optional[np.ndarray] = None
        future_latents = np.zeros((3, 4, 16, 14, 20), dtype=np.float32)

        if self.s1_model is not None and hasattr(self.s1_model, "sample_actions_and_video"):
            try:
                with torch.no_grad():
                    vid_t = (
                        torch.from_numpy(ego_frames)
                        .permute(0, 1, 4, 2, 3)
                        .float()
                        .div(127.5)
                        .sub(1.0)
                        .unsqueeze(0)
                        .to(self.device)
                    )
                    state_t = torch.from_numpy(proprio).unsqueeze(0).to(self.device)
                    out = self.s1_model.sample_actions_and_video(
                        history_video=vid_t,
                        state=state_t,
                        instructions=[plan.instruction],
                        embodiment_tag="g1",
                        solver_schedule="1v2a",
                        decode_video=False,
                    )
                    if isinstance(out, dict) and "actions" in out:
                        act = out["actions"][0].detach().cpu().numpy()
                        if act.shape[0] == H and act.shape[1] >= D_sonic + 2:
                            action_64d = act[:, : D_sonic + 2]
                    if isinstance(out, dict) and "video_latents" in out and out["video_latents"] is not None:
                        future_latents = out["video_latents"][0].detach().cpu().numpy()
            except Exception:
                action_64d = None

        if action_64d is None:
            # Generate smooth goal-directed 29-DoF whole-body trajectory and encode via SONICMotionTokenizer
            q_start = self.s0.q.copy()
            q_goal = self.s0.cfg.nominal_standing_pose().copy()
            # Reach forward with the designated arm while shifting torso slightly
            if plan.arm.lower() == "left":
                q_goal[15] = -0.45 if plan.action_type == "grasp" else -0.25
                q_goal[18] = -0.85 if plan.action_type == "grasp" else -0.50
            else:
                q_goal[22] = -0.45 if plan.action_type == "grasp" else -0.25
                q_goal[25] = -0.85 if plan.action_type == "grasp" else -0.50
            q_goal[14] = 0.08  # Slight forward waist pitch

            tau = np.linspace(0.0, 1.0, H, dtype=np.float64)[:, None]
            s = 10.0 * (tau**3) - 15.0 * (tau**4) + 6.0 * (tau**5)
            q_ref = q_start[None, :] + s * (q_goal - q_start)[None, :]

            with torch.no_grad():
                q_ref_t = torch.from_numpy(q_ref).float().to(self.device)
                z_sonic_t = self.s0.tokenizer.encode(q_ref_t)  # [80, 62]
                z_sonic = z_sonic_t.cpu().numpy()

            target_grip = 0.0 if plan.action_type.lower() == "grasp" else 1.0
            grip_chunk = np.tile(self.s0.gripper_widths[None, :], (H, 1))
            arm_idx = 0 if plan.arm.lower() == "left" else 1
            grip_chunk[:, arm_idx] = np.linspace(
                self.s0.gripper_widths[arm_idx], target_grip, H, dtype=np.float64
            )
            action_64d = np.concatenate([z_sonic, grip_chunk], axis=-1).astype(np.float32)

        sonic_chunk = action_64d[:, :D_sonic].astype(np.float64)
        gripper_chunk = np.clip(action_64d[:, D_sonic : D_sonic + 2].astype(np.float64), 0.0, 1.0)

        # Seamlessly blend with the 30-step (0.6s) tail carried over from the previous 1 Hz cycle
        if self._previous_tail_sonic is not None and self.blend_overlap_steps > 0:
            K = min(self.blend_overlap_steps, len(self._previous_tail_sonic), len(sonic_chunk))
            alpha = np.linspace(0.0, 1.0, K, dtype=np.float64)[:, None]
            sonic_chunk[:K] = (1.0 - alpha) * self._previous_tail_sonic[:K] + alpha * sonic_chunk[:K]
            gripper_chunk[:K] = (1.0 - alpha) * self._previous_tail_grip[:K] + alpha * gripper_chunk[:K]

        # Save the unexecuted tail [50:80] (0.6s) for the next 1 Hz replanning boundary
        self._previous_tail_sonic = sonic_chunk[self.active_steps_per_cycle :].copy()
        self._previous_tail_grip = gripper_chunk[self.active_steps_per_cycle :].copy()

        return S1PredictionChunk(
            cycle_index=cycle_index,
            instruction=plan.instruction,
            sonic_latent_chunk=sonic_chunk,
            gripper_chunk=gripper_chunk,
            action_chunk_64d=np.concatenate([sonic_chunk, gripper_chunk], axis=-1),
            future_video_latents=future_latents,
        )

    def step_1hz_cycle(self, plan: S2SubtaskPlan, cycle_index: int = 0) -> Dict[str, Any]:
        """
        Runs one complete 1.0s cycle across S1 (@ 1 Hz) -> S0 (@ 50 Hz, 50 steps) -> PD (@ 1000 Hz, 1000 steps).
        """
        s1_chunk = self.s1_predict_chunk(plan, cycle_index=cycle_index)
        s0_result = self.s0.execute_chunk(
            sonic_chunk=s1_chunk.sonic_latent_chunk,
            gripper_chunk=s1_chunk.gripper_chunk,
            active_steps=self.active_steps_per_cycle,  # Execute 50 steps (1.0s) out of 80 (1.6s)
        )
        return {
            "cycle_index": cycle_index,
            "instruction": plan.instruction,
            "s1_predicted_horizon": s1_chunk.sonic_latent_chunk.shape[0],  # 80
            "s0_executed_sonic_steps": s0_result["sonic_steps_executed"],  # 50
            "pd_executed_substeps": s0_result["pd_substeps_executed"],  # 1000
            "rms_tracking_error_rad": s0_result["rms_tracking_error_rad"],
            "is_balanced": s0_result["is_balanced"],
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
        """
        Executes a full S2 -> S1 -> S0 humanoid loco-manipulation episode and aggregates metrics.
        """
        self.s0.reset()
        self._previous_tail_sonic = None
        self._previous_tail_grip = None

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
            "total_s0_50hz_steps": total_sonic_steps,
            "total_pd_1000hz_steps": total_pd_steps,
            "all_balanced": all(c["is_balanced"] for c in cycles),
            "mean_rms_tracking_error_rad": float(np.mean([c["rms_tracking_error_rad"] for c in cycles])),
            "q_trajectory": all_q,
            "tau_trajectory": all_tau,
            "cycles": cycles,
        }


# Convenient aliases
S2S1S0Coordinator = UnitreeG1LocoManipulationCoordinator
HumanoidLocoManipulator = UnitreeG1LocoManipulationCoordinator
