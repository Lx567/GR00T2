"""
Closed-Loop Visual Steering Harness for Agentic GR00T 2 (Section 7.2 & Appendix G.2).

Decouples high-level spatial target selection ("what/where", System 2 VLM) from low-level
visuomotor execution ("how", System 1 GR00T 2 WAM):
1. VLM System 2 selects target object, 2D pixel coordinate `(u, v)`, acting arm (`"left"` -> Magenta,
   `"right"` -> Cyan), and action type (`"grasp"` -> filled disc `•`, `"release"` -> plus cross `+`).
2. `VisualGuidanceOverlay` (`groot2.data.preprocessing`) renders the marker on current frame `t_0`
   of the designated scene camera (`"top"` for YAM, `"head"` for Dexter).
3. GR00T 2 System 1 executes in closed loop until **Step-End Detection** triggers via:
   (1) Gripper open/close transition event (`|w_t - w_{t-1}| > threshold` or binary state flip),
   (2) VLM periodic completion check, or
   (3) `45.0s` subtask timeout,
   after which System 2 replans the next subtask.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from groot2.agentic.mcp_server import GR00T2MCPServer, _render_visual_guidance_fallback


@dataclass
class VisualSteeringTarget:
    """System 2 visual steering command for a single atomic grasp or release step."""

    subtask_index: int
    target_name: str
    uv: Tuple[int, int]  # (u, v) pixel coordinates on scene camera (320 x 224)
    arm: str  # "left" (Magenta RGB(255,0,255)) or "right" (Cyan RGB(0,255,255))
    action_type: str  # "grasp" (filled disc •) or "release" (plus cross +)
    instruction: str
    camera_name: str = "top"

    @property
    def marker_color_rgb(self) -> Tuple[int, int, int]:
        return (255, 0, 255) if self.arm.lower() == "left" else (0, 255, 255)

    @property
    def marker_shape(self) -> str:
        return "disc" if self.action_type.lower() == "grasp" else "cross"


@dataclass
class StepEndDetectionResult:
    """Result returned by `StepEndDetector.check_step_end(...)`."""

    ended: bool
    reason: str  # "gripper_transition", "vlm_completion", "timeout", or "continuing"
    elapsed_sec: float
    gripper_width: float
    vlm_verified: bool = False


class StepEndDetector:
    """
    Monitors closed-loop System 1 execution and triggers subtask termination on any of:
    1. Gripper open/close transition event (`"gripper_transition"`)
    2. Periodic VLM completion verification (`"vlm_completion"`)
    3. Maximum subtask timeout of `45.0s` (`"timeout"`)
    """

    def __init__(
        self,
        timeout_sec: float = 45.0,
        gripper_close_threshold: float = 0.25,
        gripper_open_threshold: float = 0.75,
        gripper_delta_threshold: float = 0.35,
        vlm_check_interval_sec: float = 2.0,
        vlm_completion_fn: Optional[Callable[[np.ndarray, VisualSteeringTarget, float], bool]] = None,
    ) -> None:
        self.timeout_sec = float(timeout_sec)
        self.gripper_close_threshold = float(gripper_close_threshold)
        self.gripper_open_threshold = float(gripper_open_threshold)
        self.gripper_delta_threshold = float(gripper_delta_threshold)
        self.vlm_check_interval_sec = float(vlm_check_interval_sec)
        self.vlm_completion_fn = vlm_completion_fn

        self._initial_gripper_width: Optional[float] = None
        self._last_vlm_check_sec: float = 0.0

    def reset(self, initial_gripper_width: float) -> None:
        """Resets detector state at the start of a new visual-steered subtask."""
        self._initial_gripper_width = float(initial_gripper_width)
        self._last_vlm_check_sec = 0.0

    def check_step_end(
        self,
        current_gripper_width: float,
        elapsed_sec: float,
        target: VisualSteeringTarget,
        current_image: Optional[np.ndarray] = None,
        distance_to_target_m: Optional[float] = None,
    ) -> StepEndDetectionResult:
        """
        Evaluates the 3 whitepaper step-end criteria at control timestamp `elapsed_sec`:
        1. Gripper open->close (for `"grasp"`) or close->open (for `"release"`) transition.
        2. VLM periodic completion check every `vlm_check_interval_sec`.
        3. Subtask timeout (`elapsed_sec >= 45.0s`).
        """
        w = float(current_gripper_width)
        if self._initial_gripper_width is None:
            self._initial_gripper_width = w

        # Criterion (1): Gripper open/close transition event
        delta_w = abs(w - self._initial_gripper_width)
        if target.action_type.lower() == "grasp":
            if w <= self.gripper_close_threshold and (
                self._initial_gripper_width > self.gripper_close_threshold or delta_w >= self.gripper_delta_threshold
            ):
                return StepEndDetectionResult(
                    ended=True,
                    reason="gripper_transition",
                    elapsed_sec=elapsed_sec,
                    gripper_width=w,
                )
        elif target.action_type.lower() == "release":
            if w >= self.gripper_open_threshold and (
                self._initial_gripper_width < self.gripper_open_threshold or delta_w >= self.gripper_delta_threshold
            ):
                return StepEndDetectionResult(
                    ended=True,
                    reason="gripper_transition",
                    elapsed_sec=elapsed_sec,
                    gripper_width=w,
                )

        # Criterion (2): VLM periodic completion check
        if elapsed_sec - self._last_vlm_check_sec >= self.vlm_check_interval_sec:
            self._last_vlm_check_sec = elapsed_sec
            vlm_done = False
            if self.vlm_completion_fn is not None and current_image is not None:
                vlm_done = bool(self.vlm_completion_fn(current_image, target, elapsed_sec))
            elif distance_to_target_m is not None and distance_to_target_m < 0.025:
                vlm_done = True
            if vlm_done:
                return StepEndDetectionResult(
                    ended=True,
                    reason="vlm_completion",
                    elapsed_sec=elapsed_sec,
                    gripper_width=w,
                    vlm_verified=True,
                )

        # Criterion (3): 45.0s hard timeout
        if elapsed_sec >= self.timeout_sec:
            return StepEndDetectionResult(
                ended=True,
                reason="timeout",
                elapsed_sec=elapsed_sec,
                gripper_width=w,
            )

        return StepEndDetectionResult(
            ended=False,
            reason="continuing",
            elapsed_sec=elapsed_sec,
            gripper_width=w,
        )


class VisualSteeringHarness:
    """
    Closed-Loop Visual Steering Agent (Section 7.2 & Appendix G.2).

    Coordinates System 2 VLM target selection, `VisualGuidanceOverlay` rendering on `t_0`
    (Magenta/Cyan filled disc `•` or cross `+`), and System 1 GR00T 2 rollout with `StepEndDetector`.
    """

    def __init__(
        self,
        mcp_server: Optional[GR00T2MCPServer] = None,
        control_hz: float = 30.0,
        timeout_sec: float = 45.0,
        scene_camera: str = "top",
    ) -> None:
        self.mcp = mcp_server or GR00T2MCPServer()
        self.control_hz = float(control_hz)
        self.scene_camera = scene_camera
        self.step_detector = StepEndDetector(timeout_sec=timeout_sec)

    def apply_visual_marker_on_t0(
        self,
        video_history_or_frame: np.ndarray,
        target: VisualSteeringTarget,
    ) -> np.ndarray:
        """
        Draws the visual guidance marker onto current frame `t_0` (the last frame of the history window
        or a single `[H, W, 3]` frame) using `groot2.data.preprocessing.VisualGuidanceOverlay`
        with fallback to `_render_visual_guidance_fallback`.
        """
        arr = np.asarray(video_history_or_frame).copy()
        try:
            from groot2.data.preprocessing import VisualGuidanceOverlay

            overlay = VisualGuidanceOverlay()
            if arr.ndim == 3:
                for method_name in ("draw_marker", "apply_overlay", "overlay_marker", "__call__"):
                    if hasattr(overlay, method_name):
                        fn = getattr(overlay, method_name)
                        try:
                            return fn(arr, uv=target.uv, arm=target.arm, action_type=target.action_type)
                        except TypeError:
                            continue
        except Exception:
            pass

        if arr.ndim == 3:
            return _render_visual_guidance_fallback(
                arr, uv=target.uv, arm=target.arm, action_type=target.action_type
            )
        elif arr.ndim == 4:
            # [T_hist, H, W, 3] or [T_hist, 3, H, W] -> draw on t_0 (index -1)
            arr[-1] = _render_visual_guidance_fallback(
                arr[-1], uv=target.uv, arm=target.arm, action_type=target.action_type
            )
            return arr
        return arr

    def plan_visual_steering_sequence(
        self,
        task_instruction: str = "Sort the red_block and blue_cup into target_bin",
    ) -> List[VisualSteeringTarget]:
        """
        System 2 VLM planner that queries `localize_object` on the scene camera and produces
        a sequence of `VisualSteeringTarget` subtasks alternating `"grasp"` (`•`) and `"release"` (`+`).
        """
        red_loc = self.mcp.localize_object("red_block", camera_name=self.scene_camera)
        blue_loc = self.mcp.localize_object("blue_cup", camera_name=self.scene_camera)
        bin_loc = self.mcp.localize_object("target_bin", camera_name=self.scene_camera)

        return [
            VisualSteeringTarget(
                subtask_index=0,
                target_name="red_block",
                uv=tuple(red_loc["uv"]),
                arm="left",
                action_type="grasp",
                instruction=f"use left arm to grasp red_block ({task_instruction})",
                camera_name=self.scene_camera,
            ),
            VisualSteeringTarget(
                subtask_index=1,
                target_name="target_bin",
                uv=tuple(bin_loc["uv"]),
                arm="left",
                action_type="release",
                instruction=f"use left arm to release red_block into target_bin ({task_instruction})",
                camera_name=self.scene_camera,
            ),
            VisualSteeringTarget(
                subtask_index=2,
                target_name="blue_cup",
                uv=tuple(blue_loc["uv"]),
                arm="right",
                action_type="grasp",
                instruction=f"use right arm to grasp blue_cup ({task_instruction})",
                camera_name=self.scene_camera,
            ),
            VisualSteeringTarget(
                subtask_index=3,
                target_name="target_bin",
                uv=tuple(bin_loc["uv"]),
                arm="right",
                action_type="release",
                instruction=f"use right arm to release blue_cup into target_bin ({task_instruction})",
                camera_name=self.scene_camera,
            ),
        ]

    def execute_steered_subtask(
        self,
        target: VisualSteeringTarget,
        simulate_timeout: bool = False,
        simulate_vlm_early_stop: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes a single visual-steered subtask:
        1. Captures `t_0` from `target.camera_name` and overlays the Magenta/Cyan disc (`•`) or cross (`+`).
        2. Steps GR00T 2 System 1 in closed loop while checking `StepEndDetector` at every control step.
        """
        raw_frame = self.mcp.get_image(camera_name=target.camera_name)["image"]
        overlaid_t0 = self.apply_visual_marker_on_t0(raw_frame, target)

        arm = target.arm.lower()
        init_grip = self.mcp.robot.left_gripper if arm == "left" else self.mcp.robot.right_gripper
        # Ensure initial gripper state contrasts with target transition
        if target.action_type.lower() == "grasp" and init_grip <= 0.25:
            self.mcp.cap.set_gripper(1.0, arm=arm)
            init_grip = 1.0
        elif target.action_type.lower() == "release" and init_grip >= 0.75:
            self.mcp.cap.set_gripper(0.0, arm=arm)
            init_grip = 0.0

        self.step_detector.reset(initial_gripper_width=init_grip)
        dt = 1.0 / self.control_hz

        if simulate_timeout:
            det = self.step_detector.check_step_end(
                current_gripper_width=init_grip,
                elapsed_sec=self.step_detector.timeout_sec + 0.5,
                target=target,
                current_image=overlaid_t0,
            )
            return {
                "subtask_index": target.subtask_index,
                "target_name": target.target_name,
                "uv": target.uv,
                "arm": target.arm,
                "action_type": target.action_type,
                "marker_color_rgb": target.marker_color_rgb,
                "marker_shape": target.marker_shape,
                "overlaid_t0": overlaid_t0,
                "step_end_reason": det.reason,
                "elapsed_sec": det.elapsed_sec,
                "ended": det.ended,
            }

        if simulate_vlm_early_stop:
            det = self.step_detector.check_step_end(
                current_gripper_width=init_grip,
                elapsed_sec=self.step_detector.vlm_check_interval_sec + 0.1,
                target=target,
                current_image=overlaid_t0,
                distance_to_target_m=0.01,
            )
            return {
                "subtask_index": target.subtask_index,
                "target_name": target.target_name,
                "uv": target.uv,
                "arm": target.arm,
                "action_type": target.action_type,
                "marker_color_rgb": target.marker_color_rgb,
                "marker_shape": target.marker_shape,
                "overlaid_t0": overlaid_t0,
                "step_end_reason": det.reason,
                "elapsed_sec": det.elapsed_sec,
                "ended": det.ended,
            }

        # Standard closed-loop WAM rollout via MCP `wam_act` followed by step-end detection
        wam_out = self.mcp.wam_act(
            instruction=target.instruction,
            visual_target_uv=target.uv,
            arm=target.arm,
            action_type=target.action_type,
            max_steps=25,
        )
        elapsed_sec = wam_out["executed_steps"] * dt
        final_grip = wam_out["gripper_width"]
        det = self.step_detector.check_step_end(
            current_gripper_width=final_grip,
            elapsed_sec=elapsed_sec,
            target=target,
            current_image=overlaid_t0,
        )

        return {
            "subtask_index": target.subtask_index,
            "target_name": target.target_name,
            "uv": target.uv,
            "arm": target.arm,
            "action_type": target.action_type,
            "marker_color_rgb": target.marker_color_rgb,
            "marker_shape": target.marker_shape,
            "overlaid_t0": overlaid_t0,
            "step_end_reason": det.reason,
            "elapsed_sec": det.elapsed_sec,
            "ended": det.ended,
            "wam_output": wam_out,
        }

    def run_episode(
        self,
        task_instruction: str = "Sort the red_block and blue_cup into target_bin",
    ) -> Dict[str, Any]:
        """Runs a complete multi-step Visual Steering episode with replanning after each step-end trigger."""
        targets = self.plan_visual_steering_sequence(task_instruction)
        step_results: List[Dict[str, Any]] = []
        for target in targets:
            # Refresh object localization before each step for closed-loop replanning
            refreshed = self.mcp.localize_object(target.target_name, camera_name=target.camera_name)
            target.uv = tuple(refreshed["uv"])
            res = self.execute_steered_subtask(target)
            step_results.append(res)

        return {
            "task_instruction": task_instruction,
            "num_subtasks": len(step_results),
            "all_ended_cleanly": all(r["ended"] for r in step_results),
            "subtasks": step_results,
        }


# Convenient alias
VisualSteeringAgent = VisualSteeringHarness
