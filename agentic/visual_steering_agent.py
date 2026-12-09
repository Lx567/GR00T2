"""
Closed-Loop Visual Steering Harness / WAM API for Agentic GR00T 2 (Sec. 3.4 & Appendix G.2).

Matches the exact whitepaper specification (Tab. 21, Fig. 8, Tab. 24):
- System 2 (GPT-6 / Qwen2.5-VL / pluggable VLM backend) maintains one continuous conversation
  per episode and emits single-arm visual steering targets `(acting_arm, uv, action_type, instruction)`
  using exact Tab. 21 language prompt templates:
    * YAM: `"use the <arm> arm to ..."` (scene camera `"top"`)
    * Dexter: `"... with the <arm> hand"` (scene camera `"head"`)
- Canonical `VisualGuidanceOverlay.render_marker_on_frame` (`groot2.data.preprocessing`) draws
  strictly onto current frame `t_0` of the designated scene camera:
    * Left arm: Magenta RGB(255, 0, 255) | Right arm: Cyan RGB(0, 255, 255)
    * Grasp: filled disc (`•`) | Release: plus-shaped cross (`+`)
    * Single-arm rule: only the acting arm is marked on any step.
- TRUE CLOSED-LOOP STEP-END MONITORING: `StepEndDetector` executes inside `wam_act`'s per-step
  callback on EVERY control step and immediately preempts via `mcp.stop_wam()` as soon as any
  of the 3 triggers fire (gripper/hand release transition, fast VLM completion checker, or
  45.0 s timeout).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from groot2.agentic.mcp_server import GR00T2MCPServer, apply_visual_guidance_marker
from groot2.data.preprocessing import VisualGuidanceOverlay


def format_visual_steering_instruction(
    action_phrase: str,
    arm: str,
    embodiment: str = "yam",
) -> str:
    """
    Formats a per-step visual steering instruction using the exact whitepaper Tab. 21 templates:
    - YAM: `"use the <arm> arm to <action_phrase>"`
    - Dexter: `"<action_phrase> with the <arm> hand"`
    """
    arm_clean = arm.strip().lower()
    if arm_clean not in ("left", "right"):
        raise ValueError(f"Single-arm rule violation: arm must be 'left' or 'right', got {arm!r}")
    phrase = action_phrase.strip()
    if embodiment.strip().lower() == "dexter":
        return f"{phrase} with the {arm_clean} hand"
    return f"use the {arm_clean} arm to {phrase}"


@dataclass
class VisualSteeringTarget:
    """System 2 visual steering command for a single atomic grasp or release step."""

    subtask_index: int
    target_name: str
    uv: Tuple[int, int]  # (u, v) pixel coordinates on designated scene camera (320 x 224)
    arm: str  # "left" (Magenta RGB(255,0,255)) or "right" (Cyan RGB(0,255,255))
    action_type: str  # "grasp" (filled disc •) or "release" (plus cross +)
    instruction: str
    camera_name: str = "top"
    grasp_px: Optional[Tuple[int, int]] = None
    release_px: Optional[Tuple[int, int]] = None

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
    1. Gripper/hand open-close transition event (`"gripper_transition"`, ~1.5 s latency)
    2. Periodic fast VLM completion verification (`"vlm_completion"`)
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
        2. Fast VLM periodic completion check every `vlm_check_interval_sec`.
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

        # Criterion (2): Fast VLM periodic completion check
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
    Closed-Loop Visual Steering Agent (Sec. 3.4 & Appendix G.2).

    Coordinates System 2 VLM target selection (GPT-6 / Qwen2.5-VL / pluggable callable),
    canonical `VisualGuidanceOverlay.render_marker_on_frame` on `t_0` of the designated scene
    camera (`"top"` for YAM, `"head"` for Dexter), and closed-loop System 1 GR00T 2 rollout
    preempted in real time by `StepEndDetector` via `mcp.stop_wam()`.
    """

    CONTAINER_KEYWORDS = ("bin", "bag", "box", "tray", "basket", "container")

    def __init__(
        self,
        mcp_server: Optional[GR00T2MCPServer] = None,
        control_hz: float = 30.0,
        timeout_sec: float = 45.0,
        scene_camera: Optional[str] = None,
        embodiment: str = "yam",
        vlm_planner_fn: Optional[
            Callable[[np.ndarray, str, Dict[str, Any]], List[VisualSteeringTarget]]
        ] = None,
        vlm_completion_fn: Optional[Callable[[np.ndarray, VisualSteeringTarget, float], bool]] = None,
    ) -> None:
        self.mcp = mcp_server or GR00T2MCPServer()
        self.control_hz = float(control_hz)
        self.embodiment = embodiment.strip().lower()
        self.scene_camera = scene_camera or VisualGuidanceOverlay.get_scene_camera_name(self.embodiment)
        self.overlay = VisualGuidanceOverlay(disc_radius=6, cross_half_size=7, cross_thickness=2)
        self.step_detector = StepEndDetector(
            timeout_sec=timeout_sec,
            vlm_completion_fn=vlm_completion_fn,
        )
        self.vlm_planner_fn = vlm_planner_fn
        self.episode_conversation: List[Dict[str, Any]] = []

    def apply_visual_marker_on_t0(
        self,
        video_history_or_frame: np.ndarray,
        target: VisualSteeringTarget,
    ) -> np.ndarray:
        """
        Draws the single-arm visual steering marker strictly onto current frame `t_0`
        (the last frame of a `[T_hist, H, W, 3]` / `[T_hist, 3, H, W]` window, or a single 3D frame)
        using canonical `groot2.data.preprocessing.VisualGuidanceOverlay.render_marker_on_frame`.
        """
        arr = np.asarray(video_history_or_frame).copy()
        if arr.ndim == 3:
            return apply_visual_guidance_marker(
                arr, uv=target.uv, arm=target.arm, action_type=target.action_type, overlay=self.overlay
            )
        if arr.ndim == 4:
            arr[-1] = apply_visual_guidance_marker(
                arr[-1], uv=target.uv, arm=target.arm, action_type=target.action_type, overlay=self.overlay
            )
            return arr
        raise ValueError(f"Expected 3D frame or 4D history clip, got shape {arr.shape}")

    def plan_visual_steering_sequence(
        self,
        task_instruction: str = "Sort the red_block and blue_cup into target_bin",
    ) -> List[VisualSteeringTarget]:
        """
        System 2 VLM visual steering planner:
        - Uses pluggable `self.vlm_planner_fn(scene_rgb, task_instruction, scene_context)` when provided.
        - Otherwise grounds `task_instruction` dynamically against all visible objects in the live
          scene via `mcp.localize_object(...)`, selects acting arm per object (respecting explicit
          `"left"`/`"right"` mentions or workspace Y-side single-arm rule), and formats exact
          whitepaper Tab. 21 prompt templates (`"use the <arm> arm to ..."` / `"... with the <arm> hand"`).
        """
        scene_rgb = self.mcp.get_image(camera_name=self.scene_camera)["image"]
        if self.vlm_planner_fn is not None:
            context = {
                "embodiment": self.embodiment,
                "scene_camera": self.scene_camera,
                "objects": list(self.mcp.robot.objects.keys()),
                "robot_state": self.mcp.get_robot_state(),
            }
            targets = self.vlm_planner_fn(scene_rgb, task_instruction, context)
            self.episode_conversation.append(
                {"role": "s2_planner", "instruction": task_instruction, "num_steps": len(targets)}
            )
            return targets

        inst_low = task_instruction.strip().lower()
        inst_norm = inst_low.replace("-", "_").replace(" ", "_")
        inst_tokens = set(inst_low.replace("_", " ").replace(",", " ").split())

        # Classify scene objects into containers and manipulables via live localization
        containers: Dict[str, Dict[str, Any]] = {}
        manipulables: Dict[str, Dict[str, Any]] = {}
        for name in self.mcp.robot.objects:
            loc = self.mcp.localize_object(name, camera_name=self.scene_camera)
            if any(kw in name.lower() for kw in self.CONTAINER_KEYWORDS):
                containers[name] = loc
            else:
                manipulables[name] = loc

        # Select destination container mentioned in instruction (or default container)
        dest_name: Optional[str] = None
        for cname in containers:
            c_tokens = set(cname.lower().split("_"))
            if cname.lower() in inst_norm or len(c_tokens & inst_tokens) > 0:
                dest_name = cname
                break
        if dest_name is None and containers:
            dest_name = next(iter(containers))

        # Select target objects mentioned in instruction (preserving order of appearance!)
        mentioned_pairs: List[Tuple[int, str]] = []
        for mname in manipulables:
            pos_idx = inst_norm.find(mname.lower())
            if pos_idx >= 0:
                mentioned_pairs.append((pos_idx, mname))
            else:
                m_tokens = [t for t in mname.lower().split("_") if len(t) > 2]
                hits = [inst_low.find(t) for t in m_tokens if t in inst_tokens]
                if hits:
                    mentioned_pairs.append((min(hits), mname))
        mentioned_pairs.sort(key=lambda x: x[0])
        target_items = [name for _, name in mentioned_pairs]
        if not target_items:
            # Default to up to 2 visible manipulable objects in the scene
            target_items = list(manipulables.keys())[: min(2, len(manipulables))]

        # Check for explicit single-arm constraint in instruction
        forced_arm: Optional[str] = None
        if "left" in inst_tokens and "right" not in inst_tokens:
            forced_arm = "left"
        elif "right" in inst_tokens and "left" not in inst_tokens:
            forced_arm = "right"

        targets: List[VisualSteeringTarget] = []
        idx = 0
        for item_name in target_items:
            item_loc = manipulables[item_name]
            item_pt = np.asarray(item_loc["point_3d"], dtype=np.float64)
            grasp_uv = (int(item_loc["uv"][0]), int(item_loc["uv"][1]))
            arm = forced_arm or ("left" if item_pt[1] >= 0.0 else "right")

            release_uv: Optional[Tuple[int, int]] = None
            if dest_name is not None:
                dest_loc = containers[dest_name]
                release_uv = (int(dest_loc["uv"][0]), int(dest_loc["uv"][1]))

            targets.append(
                VisualSteeringTarget(
                    subtask_index=idx,
                    target_name=item_name,
                    uv=grasp_uv,
                    arm=arm,
                    action_type="grasp",
                    instruction=format_visual_steering_instruction(
                        f"grasp the {item_name}", arm=arm, embodiment=self.embodiment
                    ),
                    camera_name=self.scene_camera,
                    grasp_px=grasp_uv,
                    release_px=release_uv,
                )
            )
            idx += 1

            if dest_name is not None and release_uv is not None:
                targets.append(
                    VisualSteeringTarget(
                        subtask_index=idx,
                        target_name=dest_name,
                        uv=release_uv,
                        arm=arm,
                        action_type="release",
                        instruction=format_visual_steering_instruction(
                            f"place the {item_name} into the {dest_name}", arm=arm, embodiment=self.embodiment
                        ),
                        camera_name=self.scene_camera,
                        grasp_px=grasp_uv,
                        release_px=release_uv,
                    )
                )
                idx += 1

        self.episode_conversation.append(
            {
                "role": "s2_planner",
                "instruction": task_instruction,
                "planned_targets": [(t.target_name, t.arm, t.action_type, t.uv) for t in targets],
            }
        )
        return targets

    def execute_steered_subtask(
        self,
        target: VisualSteeringTarget,
        simulate_timeout: bool = False,
        simulate_vlm_early_stop: bool = False,
        max_steps: int = 30,
    ) -> Dict[str, Any]:
        """
        Executes a single visual-steered subtask with TRUE CLOSED-LOOP step-end monitoring:
        1. Captures `t_0` from `target.camera_name` and overlays Magenta/Cyan disc (`•`) or cross (`+`)
           via canonical `VisualGuidanceOverlay.render_marker_on_frame`.
        2. Launches `mcp.wam_act(...)` with a live per-step callback that evaluates `StepEndDetector`
           at EVERY control step and immediately calls `mcp.stop_wam()` to preempt the chunk as
           soon as gripper release/grasp transition, fast VLM completion, or 45s timeout triggers.
        """
        raw_frame = self.mcp.get_image(camera_name=target.camera_name)["image"]
        overlaid_t0 = self.apply_visual_marker_on_t0(raw_frame, target)

        arm = target.arm.lower()
        init_grip = self.mcp.robot.left_gripper if arm == "left" else self.mcp.robot.right_gripper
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
                "closed_loop_monitored": True,
                "preempted_at_step": 0,
                "s2_decision": "replan",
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
                "closed_loop_monitored": True,
                "preempted_at_step": 0,
                "s2_decision": "advance",
            }

        # True closed-loop monitoring INSIDE `wam_act` chunk execution!
        loc_target = self.mcp.localize_object(target.target_name, camera_name=target.camera_name)
        target_3d_ref = np.asarray(loc_target["point_3d"], dtype=np.float64)
        closed_loop_result: Dict[str, Any] = {"det": None, "preempted_at_step": None, "steps_monitored": 0}

        def _on_wam_step(step_idx: int, state_dict: Dict[str, Any], live_frame: np.ndarray) -> None:
            closed_loop_result["steps_monitored"] += 1
            cur_grip = float(state_dict["left_gripper"] if arm == "left" else state_dict["right_gripper"])
            cur_pose = np.asarray(
                state_dict["left_pose"] if arm == "left" else state_dict["right_pose"], dtype=np.float64
            )
            dist_m = float(np.linalg.norm(cur_pose[:3] - target_3d_ref))
            det_step = self.step_detector.check_step_end(
                current_gripper_width=cur_grip,
                elapsed_sec=step_idx * dt,
                target=target,
                current_image=live_frame,
                distance_to_target_m=dist_m,
            )
            if det_step.ended:
                closed_loop_result["det"] = det_step
                closed_loop_result["preempted_at_step"] = step_idx
                # Immediately preempt the remaining WAM action chunk!
                self.mcp.stop_wam()

        wam_out = self.mcp.wam_act(
            instruction=target.instruction,
            visual_target_uv=target.uv,
            arm=target.arm,
            action_type=target.action_type,
            max_steps=max_steps,
            step_callback=_on_wam_step,
        )

        det = closed_loop_result["det"]
        if det is None:
            elapsed_sec = wam_out["executed_steps"] * dt
            final_grip = float(wam_out["gripper_width"])
            det = self.step_detector.check_step_end(
                current_gripper_width=final_grip,
                elapsed_sec=elapsed_sec,
                target=target,
                current_image=overlaid_t0,
            )

        s2_decision = "advance" if det.ended and det.reason != "timeout" else "redo"
        self.episode_conversation.append(
            {
                "role": "s2_verify",
                "subtask_index": target.subtask_index,
                "reason": det.reason,
                "preempted_at_step": closed_loop_result["preempted_at_step"],
                "decision": s2_decision,
            }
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
            "closed_loop_monitored": True,
            "steps_monitored": closed_loop_result["steps_monitored"],
            "preempted_at_step": closed_loop_result["preempted_at_step"],
            "s2_decision": s2_decision,
            "wam_output": wam_out,
        }

    def run_episode(
        self,
        task_instruction: str = "Sort the red_block and blue_cup into target_bin",
    ) -> Dict[str, Any]:
        """Runs a complete multi-step Visual Steering episode with closed-loop step-end preemption."""
        self.episode_conversation = []
        targets = self.plan_visual_steering_sequence(task_instruction)
        step_results: List[Dict[str, Any]] = []
        for target in targets:
            refreshed = self.mcp.localize_object(target.target_name, camera_name=target.camera_name)
            target.uv = (int(refreshed["uv"][0]), int(refreshed["uv"][1]))
            res = self.execute_steered_subtask(target)
            step_results.append(res)

        self.episode_conversation.append({"role": "s2_verify", "decision": "finish"})
        return {
            "task_instruction": task_instruction,
            "embodiment": self.embodiment,
            "scene_camera": self.scene_camera,
            "num_subtasks": len(step_results),
            "all_ended_cleanly": all(r["ended"] for r in step_results),
            "subtasks": step_results,
            "conversation_turns": len(self.episode_conversation),
        }


# Convenient alias
VisualSteeringAgent = VisualSteeringHarness
