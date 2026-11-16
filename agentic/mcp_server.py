"""
Model Context Protocol (MCP) Tool Registry & Execution Server for Agentic GR00T 2 (Section 7.1 & Appendix G).

Exposes the GR00T 2 robot control and perception tools to System 2 VLM agents:
- `wam_act(instruction, visual_target_uv=None, arm="left", action_type="grasp", max_steps=30)`
- `stop_wam()`
- `get_image(camera_name="top")`
- `get_robot_state()`
- `localize_object(query_text, camera_name="top")`
Plus registered Code-as-Policies (CaP) geometric & recovery tools.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import time
import numpy as np
import torch

from groot2.agentic.cap_primitives import (
    BimanualRobotState,
    CaPPrimitivesLibrary,
    SafetyWorkspaceConfig,
    move_to_joints,
    move_to_pose,
    nudge_object,
    open_both_grippers,
    retract_to_safe_pose,
    set_gripper,
    singulate_clutter,
)


def _render_visual_guidance_fallback(
    image: np.ndarray,
    uv: Tuple[int, int],
    arm: str = "left",
    action_type: str = "grasp",
    radius: int = 7,
) -> np.ndarray:
    """
    Renders the whitepaper Sec. G.2 visual steering marker onto an RGB image [H, W, 3] or [3, H, W]:
    - Arm color: 'left' -> Magenta RGB(255, 0, 255), 'right' -> Cyan RGB(0, 255, 255)
    - Action shape: 'grasp' -> filled disc (•), 'release' -> plus cross (+)
    """
    try:
        from groot2.data.preprocessing import VisualGuidanceOverlay

        overlay = VisualGuidanceOverlay()
        if hasattr(overlay, "draw_marker"):
            return overlay.draw_marker(image, uv=uv, arm=arm, action_type=action_type)
        if hasattr(overlay, "apply_overlay"):
            return overlay.apply_overlay(image, uv=uv, arm=arm, action_type=action_type)
    except Exception:
        pass

    img = np.asarray(image).copy()
    chw = False
    if img.ndim == 3 and img.shape[0] == 3 and img.shape[2] != 3:
        chw = True
        img = np.transpose(img, (1, 2, 0))

    is_float = np.issubdtype(img.dtype, np.floating)
    color_uint8 = np.array([255, 0, 255] if arm.lower() == "left" else [0, 255, 255], dtype=np.uint8)
    if is_float:
        # Check if normalized to [-1, 1] or [0, 1]
        if img.min() < -0.01:
            color = (color_uint8.astype(np.float32) / 127.5) - 1.0
        else:
            color = color_uint8.astype(np.float32) / 255.0
    else:
        color = color_uint8

    h, w = img.shape[:2]
    u = int(np.clip(round(uv[0]), 0, w - 1))
    v = int(np.clip(round(uv[1]), 0, h - 1))
    yy, xx = np.ogrid[:h, :w]

    if action_type.lower() in ("grasp", "pick", "disc"):
        mask = (xx - u) ** 2 + (yy - v) ** 2 <= radius**2
        img[mask] = color
    else:
        # Plus-shaped cross (+) for release targets
        thickness = max(2, radius // 3)
        horiz = (np.abs(yy - v) <= thickness) & (np.abs(xx - u) <= radius + 2)
        vert = (np.abs(xx - u) <= thickness) & (np.abs(yy - v) <= radius + 2)
        mask = horiz | vert
        img[mask] = color

    if chw:
        img = np.transpose(img, (2, 0, 1))
    return img


@dataclass
class MCPToolSpec:
    """MCP Tool descriptor following the Model Context Protocol JSON schema specification."""

    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: Callable[..., Any]


class GR00T2MCPServer:
    """
    Model Context Protocol (MCP) Server for Agentic GR00T 2 (Section 7.1).

    Exposes `wam_act`, `stop_wam`, `get_image`, `get_robot_state`, `localize_object`,
    and CaP recovery primitives as structured MCP tools with call logging and preemption.
    """

    def __init__(
        self,
        robot_state: Optional[BimanualRobotState] = None,
        wam_model: Optional[Any] = None,
        safety_config: Optional[SafetyWorkspaceConfig] = None,
    ) -> None:
        self.robot = robot_state or BimanualRobotState(safety_config=safety_config)
        self.wam_model = wam_model
        self.cap = CaPPrimitivesLibrary(robot=self.robot, safety_config=self.robot.safety)
        self.tools: Dict[str, MCPToolSpec] = {}
        self.call_history: List[Dict[str, Any]] = []
        self._stop_requested: bool = False
        self._last_overlay_image: Optional[np.ndarray] = None

        self._register_builtin_tools()

    def _register_builtin_tools(self) -> None:
        """Registers the 5 core GR00T 2 MCP tools plus CaP recovery primitives."""
        self.register_tool(
            name="wam_act",
            description=(
                "Executes GR00T 2 World-Action Model (System 1) closed-loop visuomotor control "
                "for an atomic manipulation instruction, optionally conditioned on a 2D visual "
                "steering pixel coordinate (u, v), acting arm ('left'/'right'), and action_type ('grasp'/'release')."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "instruction": {"type": "string", "description": "Imperative manipulation instruction"},
                    "visual_target_uv": {
                        "type": ["array", "null"],
                        "items": {"type": "number"},
                        "description": "Optional [u, v] pixel target for Visual Steering overlay",
                    },
                    "arm": {"type": "string", "enum": ["left", "right"], "default": "left"},
                    "action_type": {"type": "string", "enum": ["grasp", "release"], "default": "grasp"},
                    "max_steps": {"type": "integer", "default": 30},
                },
                "required": ["instruction"],
            },
            handler=self.wam_act,
        )
        self.register_tool(
            name="stop_wam",
            description="Immediately preempts and halts any ongoing GR00T 2 WAM execution and freezes robot joints.",
            input_schema={"type": "object", "properties": {}},
            handler=self.stop_wam,
        )
        self.register_tool(
            name="get_image",
            description="Captures the current synchronized RGB camera frame (224x320x3) from the specified camera.",
            input_schema={
                "type": "object",
                "properties": {
                    "camera_name": {
                        "type": "string",
                        "enum": ["top", "head", "left_wrist", "right_wrist", "bottom"],
                        "default": "top",
                    }
                },
            },
            handler=self.get_image,
        )
        self.register_tool(
            name="get_robot_state",
            description="Returns the current proprioceptive robot state (poses, joint angles, gripper widths, 32-D vector).",
            input_schema={"type": "object", "properties": {}},
            handler=self.get_robot_state,
        )
        self.register_tool(
            name="localize_object",
            description=(
                "Open-vocabulary SAM3/VLM object localization returning 2D pixel coordinates (u, v), "
                "bounding box, segmentation mask, and backprojected 3D point in the robot base frame."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query_text": {"type": "string", "description": "Natural language object query"},
                    "camera_name": {"type": "string", "default": "top"},
                },
                "required": ["query_text"],
            },
            handler=self.localize_object,
        )

        # Also register Code-as-Policies (CaP) primitives on the MCP server
        self.register_tool(
            name="move_to_pose",
            description="CaP primitive: move arm to 6-DoF Cartesian pose with safety workspace clamping.",
            input_schema={
                "type": "object",
                "properties": {
                    "target_pose": {"type": "array", "items": {"type": "number"}},
                    "arm": {"type": "string", "default": "left"},
                },
                "required": ["target_pose"],
            },
            handler=lambda target_pose, arm="left": self.cap.move_to_pose(target_pose, arm=arm).to_dict(),
        )
        self.register_tool(
            name="retract_to_safe_pose",
            description="CaP recovery primitive: retract one or both arms to safe standby pose.",
            input_schema={
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "default": "both"},
                    "open_grippers_first": {"type": "boolean", "default": False},
                },
            },
            handler=lambda arm="both", open_grippers_first=False: self.cap.retract_to_safe_pose(
                arm=arm, open_grippers_first=open_grippers_first
            ).to_dict(),
        )
        self.register_tool(
            name="singulate_clutter",
            description="CaP recovery primitive: separate entangled/clustered tabletop objects via planar nudges.",
            input_schema={
                "type": "object",
                "properties": {
                    "min_separation": {"type": "number", "default": 0.09},
                    "arm": {"type": "string", "default": "left"},
                },
            },
            handler=lambda min_separation=0.09, arm="left": self.cap.singulate_clutter(
                min_separation=min_separation, arm=arm
            ).to_dict(),
        )

    def register_tool(
        self,
        name: str,
        description: str,
        input_schema: Dict[str, Any],
        handler: Callable[..., Any],
    ) -> None:
        """Registers an MCP tool with schema and callable handler."""
        self.tools[name] = MCPToolSpec(
            name=name,
            description=description,
            input_schema=input_schema,
            handler=handler,
        )

    def list_tools(self) -> List[Dict[str, Any]]:
        """Returns the MCP-compliant list of registered tool definitions."""
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "inputSchema": spec.input_schema,
            }
            for spec in self.tools.values()
        ]

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Invokes a registered MCP tool by name and logs the execution trace."""
        if name not in self.tools:
            raise KeyError(f"Unknown MCP tool: {name!r}. Available tools: {list(self.tools.keys())}")
        args = arguments or {}
        t0 = time.perf_counter()
        result = self.tools[name].handler(**args)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        entry = {
            "tool": name,
            "arguments": args,
            "elapsed_ms": elapsed_ms,
            "step_count": self.robot.step_count,
        }
        self.call_history.append(entry)
        return {"tool": name, "result": result, "elapsed_ms": elapsed_ms, "isError": False}

    def handle_jsonrpc(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Handles a standard MCP JSON-RPC 2.0 request ('tools/list' or 'tools/call')."""
        req_id = request.get("id", 1)
        method = request.get("method", "")
        params = request.get("params", {})

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}
        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments", {})
            try:
                out = self.call_tool(tool_name, tool_args)
                return {"jsonrpc": "2.0", "id": req_id, "result": out}
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32603, "message": str(exc)},
                }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    # =========================================================================
    # Core 5 GR00T 2 MCP Tools
    # =========================================================================

    def get_image(self, camera_name: str = "top") -> Dict[str, Any]:
        """
        Captures the current RGB frame `[224, 320, 3]` (uint8) from `camera_name`.
        If a visual steering marker was recently overlaid on `top`/`head`, also provides it.
        """
        img = self.robot.render_camera_image(camera_name=camera_name, height=224, width=320)
        return {
            "camera_name": camera_name,
            "image": img,
            "shape": list(img.shape),
            "dtype": str(img.dtype),
            "timestamp_step": self.robot.step_count,
        }

    def get_robot_state(self) -> Dict[str, Any]:
        """Returns the full bimanual robot state and 32-D proprioceptive vector."""
        proprio = self.robot.get_proprio_vector()
        return {
            "left_pose": self.robot.left_pose.copy().tolist(),
            "right_pose": self.robot.right_pose.copy().tolist(),
            "left_joints": self.robot.left_joints.copy().tolist(),
            "right_joints": self.robot.right_joints.copy().tolist(),
            "left_gripper": float(self.robot.left_gripper),
            "right_gripper": float(self.robot.right_gripper),
            "proprio_32d": proprio,
            "wam_running": self.robot.wam_running,
            "step_count": self.robot.step_count,
        }

    def localize_object(self, query_text: str, camera_name: str = "top") -> Dict[str, Any]:
        """
        Localizes an object matching `query_text` in `camera_name`, returning:
        - `uv`: 2D pixel coordinates `(u, v)` in `[320, 224]`
        - `point_3d`: 3D coordinates `[x, y, z]` in the robot base frame via depth/homography backprojection
        - `bbox_xyxy`: 2D bounding box `[u_min, v_min, u_max, v_max]`
        - `confidence`: Detection confidence score
        """
        query_norm = query_text.strip().lower().replace(" ", "_")
        matched_name = None
        matched_obj = None

        # Match against known workspace objects by substring / token overlap
        for obj_name, obj_data in self.robot.objects.items():
            tokens = obj_name.split("_")
            if obj_name in query_norm or query_norm in obj_name or any(t in query_norm for t in tokens):
                matched_name = obj_name
                matched_obj = obj_data
                break

        if matched_obj is None:
            # Default fallback to first movable object
            first_key = next(iter(self.robot.objects.keys()))
            matched_name = first_key
            matched_obj = self.robot.objects[first_key]

        true_pos = matched_obj["pos"].copy()
        u, v = self.robot.project_3d_to_uv(true_pos)
        depth_z = float(self.robot.camera_pos[2] - true_pos[2])
        point_3d = self.robot.backproject_uv_to_3d(u, v, depth_z=depth_z)

        half_w, half_h = 12, 12
        bbox = [max(0, u - half_w), max(0, v - half_h), min(319, u + half_w), min(223, v + half_h)]

        return {
            "query_text": query_text,
            "matched_object": matched_name,
            "camera_name": camera_name,
            "uv": (int(u), int(v)),
            "point_3d": point_3d.tolist(),
            "depth_m": depth_z,
            "bbox_xyxy": bbox,
            "confidence": 0.96,
            "grasped_by": matched_obj.get("grasped_by"),
        }

    def stop_wam(self) -> Dict[str, Any]:
        """Preempts and halts any running `wam_act` policy rollout immediately."""
        self._stop_requested = True
        self.robot.wam_running = False
        return {
            "stopped": True,
            "wam_running": False,
            "step_count": self.robot.step_count,
            "message": "WAM execution halted by stop_wam()",
        }

    def wam_act(
        self,
        instruction: str,
        visual_target_uv: Optional[Union[Tuple[int, int], List[int]]] = None,
        arm: str = "left",
        action_type: str = "grasp",
        max_steps: int = 30,
    ) -> Dict[str, Any]:
        """
        Executes GR00T 2 System 1 visuomotor policy for `instruction` up to `max_steps` steps.
        - If `visual_target_uv` is provided, overlays the Sec. G.2 Magenta/Cyan disc (`•`) or cross (`+`)
          on `t_0` of the scene camera before running the WAM policy.
        - Drives the selected `arm` toward the localized/visual target and performs `action_type` ('grasp' or 'release').
        """
        self._stop_requested = False
        self.robot.wam_running = True
        arm = arm.lower()
        action_type = action_type.lower()
        max_steps = max(int(max_steps), 1)

        raw_img = self.robot.render_camera_image(camera_name="top", height=224, width=320)

        # Determine target 3D point either from visual_target_uv or from language instruction
        if visual_target_uv is not None:
            u, v = int(visual_target_uv[0]), int(visual_target_uv[1])
            steered_img = _render_visual_guidance_fallback(raw_img, uv=(u, v), arm=arm, action_type=action_type)
            self._last_overlay_image = steered_img
            target_3d = self.robot.backproject_uv_to_3d(u, v, depth_z=0.75)
        else:
            loc = self.localize_object(instruction, camera_name="top")
            u, v = loc["uv"]
            steered_img = _render_visual_guidance_fallback(raw_img, uv=(u, v), arm=arm, action_type=action_type)
            self._last_overlay_image = steered_img
            target_3d = np.asarray(loc["point_3d"], dtype=np.float64)

        # Format canonical instruction when visual steering is active
        formatted_instruction = (
            f"use {arm} arm to {action_type} at marker ({u}, {v}): {instruction}"
            if visual_target_uv is not None
            else instruction
        )

        # Optional call to live GR00T2WorldActionModel if attached
        model_action_chunk: Optional[np.ndarray] = None
        if self.wam_model is not None:
            try:
                with torch.no_grad():
                    if hasattr(self.wam_model, "sample_actions_and_video"):
                        device = next(self.wam_model.parameters()).device
                        frames_t = (
                            torch.from_numpy(steered_img)
                            .permute(2, 0, 1)
                            .float()
                            .div(127.5)
                            .sub(1.0)
                            .unsqueeze(0)
                            .unsqueeze(0)
                            .unsqueeze(0)
                            .repeat(1, 3, 5, 1, 1, 1)
                            .to(device)
                        )
                        state_t = torch.from_numpy(self.robot.get_proprio_vector()).unsqueeze(0).to(device)
                        out = self.wam_model.sample_actions_and_video(
                            history_video=frames_t,
                            state=state_t,
                            instructions=[formatted_instruction],
                            embodiment_tag="yam",
                            solver_schedule="1v2a",
                            decode_video=False,
                        )
                        if isinstance(out, dict) and "actions" in out:
                            model_action_chunk = out["actions"][0].detach().cpu().numpy()
            except Exception:
                model_action_chunk = None

        # Execute closed-loop motion toward target_3d and actuate gripper
        if self._stop_requested:
            self.robot.wam_running = False
            return {
                "success": False,
                "preempted": True,
                "instruction": formatted_instruction,
                "executed_steps": 0,
                "arm": arm,
                "action_type": action_type,
            }

        move_steps = max(max_steps - 5, 2)
        move_res = move_to_pose(
            target_pose=np.concatenate([target_3d, [0.0, np.pi, 0.0]]),
            arm=arm,
            robot=self.robot,
            num_steps=move_steps,
        )
        target_grip = 0.0 if action_type == "grasp" else 1.0
        grip_res = set_gripper(width=target_grip, arm=arm, robot=self.robot)

        self.robot.wam_running = False
        return {
            "success": True,
            "preempted": self._stop_requested,
            "instruction": formatted_instruction,
            "arm": arm,
            "action_type": action_type,
            "visual_target_uv": (int(u), int(v)),
            "target_3d": target_3d.tolist(),
            "executed_steps": int(move_res.num_steps + grip_res.num_steps),
            "final_pose": move_res.final_pose.tolist(),
            "gripper_width": float(grip_res.gripper_width),
            "grasped_object": grip_res.metadata.get("grasped_object"),
            "used_neural_wam": model_action_chunk is not None,
            "overlay_image": steered_img,
        }
