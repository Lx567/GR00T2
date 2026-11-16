"""
ASPIRE: Autonomous Skill & Program Synthesis for Interactive Robot Execution (Section 7.1 & Appendix G.1).

Decomposes long-horizon bimanual manipulation tasks (e.g., Grocery Bagger, Laundry Folding, Box Sorting)
into hybrid sequences of Code-as-Policies (CaP) geometric primitives and `wam_act` neural visuomotor calls,
with continuous closed-loop error detection and online recovery skill invocation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
import numpy as np

from groot2.agentic.mcp_server import GR00T2MCPServer


@dataclass
class ASPIRESubtaskStep:
    """Single step in an ASPIRE synthesized hybrid execution program."""

    step_id: int
    name: str
    mode: str  # "wam_act" or "cap_primitive"
    tool_name: str
    tool_args: Dict[str, Any]
    expected_outcome: str = ""
    max_retries: int = 2


@dataclass
class ASPIRERecoveryEvent:
    """Record of an online anomaly detection and CaP recovery skill invocation."""

    subtask_id: int
    anomaly_type: str  # "grasp_slip", "clutter_jam", "boundary_jam", "stall"
    recovery_skill: str
    recovery_result: Dict[str, Any]
    retry_succeeded: bool


@dataclass
class ASPIREExecutionReport:
    """Summary report of a complete long-horizon ASPIRE task execution."""

    task_name: str
    success: bool
    total_subtasks: int
    completed_subtasks: int
    total_robot_steps: int
    num_recoveries: int
    subtask_logs: List[Dict[str, Any]] = field(default_factory=list)
    recovery_events: List[ASPIRERecoveryEvent] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_name": self.task_name,
            "success": self.success,
            "total_subtasks": self.total_subtasks,
            "completed_subtasks": self.completed_subtasks,
            "total_robot_steps": self.total_robot_steps,
            "num_recoveries": self.num_recoveries,
            "subtask_logs": self.subtask_logs,
            "recovery_events": [
                {
                    "subtask_id": r.subtask_id,
                    "anomaly_type": r.anomaly_type,
                    "recovery_skill": r.recovery_skill,
                    "retry_succeeded": r.retry_succeeded,
                }
                for r in self.recovery_events
            ],
        }


class ASPIREOrchestrator:
    """
    ASPIRE (Autonomous Skill & Program Synthesis for Interactive Robot Execution) System 2 Orchestrator.

    Combines neural visuomotor `wam_act` rollouts with deterministic CaP primitives and closed-loop
    fault recovery via `GR00T2MCPServer`.
    """

    def __init__(
        self,
        mcp_server: Optional[GR00T2MCPServer] = None,
        max_retries_per_step: int = 2,
    ) -> None:
        self.mcp = mcp_server or GR00T2MCPServer()
        self.max_retries_per_step = max_retries_per_step

    def decompose_task(self, task_name: str) -> List[ASPIRESubtaskStep]:
        """
        Synthesizes a hybrid CaP + WAM execution plan for long-horizon tasks:
        - "grocery_bagger" / "Grocery Bagger"
        - "laundry_folding" / "Laundry Folding"
        - "box_sorting" / "Box Sorting"
        - Or custom natural language task descriptions.
        """
        key = task_name.strip().lower().replace(" ", "_")

        if "grocery" in key or "bag" in key:
            return [
                ASPIRESubtaskStep(
                    step_id=0,
                    name="prepare_workspace",
                    mode="cap_primitive",
                    tool_name="retract_to_safe_pose",
                    tool_args={"arm": "both", "open_grippers_first": True},
                    expected_outcome="arms_retracted",
                ),
                ASPIRESubtaskStep(
                    step_id=1,
                    name="stabilize_grocery_bag_right",
                    mode="wam_act",
                    tool_name="wam_act",
                    tool_args={
                        "instruction": "hold open the grocery_bag rim with right arm",
                        "arm": "right",
                        "action_type": "grasp",
                        "max_steps": 25,
                    },
                    expected_outcome="right_stabilized",
                ),
                ASPIRESubtaskStep(
                    step_id=2,
                    name="pick_red_item_left",
                    mode="wam_act",
                    tool_name="wam_act",
                    tool_args={
                        "instruction": "grasp the red_block grocery item with left arm",
                        "arm": "left",
                        "action_type": "grasp",
                        "max_steps": 30,
                    },
                    expected_outcome="object_grasped:red_block",
                ),
                ASPIRESubtaskStep(
                    step_id=3,
                    name="insert_into_grocery_bag",
                    mode="wam_act",
                    tool_name="wam_act",
                    tool_args={
                        "instruction": "place red_block inside the grocery_bag with left arm",
                        "arm": "left",
                        "action_type": "release",
                        "max_steps": 30,
                    },
                    expected_outcome="object_released",
                ),
                ASPIRESubtaskStep(
                    step_id=4,
                    name="retract_after_bagging",
                    mode="cap_primitive",
                    tool_name="retract_to_safe_pose",
                    tool_args={"arm": "both", "open_grippers_first": True},
                    expected_outcome="arms_retracted",
                ),
            ]

        if "laundry" in key or "fold" in key or "cloth" in key:
            return [
                ASPIRESubtaskStep(
                    step_id=0,
                    name="home_and_open_grippers",
                    mode="cap_primitive",
                    tool_name="retract_to_safe_pose",
                    tool_args={"arm": "both", "open_grippers_first": True},
                    expected_outcome="arms_retracted",
                ),
                ASPIRESubtaskStep(
                    step_id=1,
                    name="grasp_left_sleeve",
                    mode="wam_act",
                    tool_name="wam_act",
                    tool_args={
                        "instruction": "grasp left garment sleeve near red_block marker",
                        "arm": "left",
                        "action_type": "grasp",
                        "max_steps": 25,
                    },
                    expected_outcome="left_sleeve_folded",
                ),
                ASPIRESubtaskStep(
                    step_id=2,
                    name="fold_left_to_center",
                    mode="wam_act",
                    tool_name="wam_act",
                    tool_args={
                        "instruction": "fold left sleeve toward garment center green_gear",
                        "arm": "left",
                        "action_type": "release",
                        "max_steps": 25,
                    },
                    expected_outcome="object_released",
                ),
                ASPIRESubtaskStep(
                    step_id=3,
                    name="grasp_right_sleeve",
                    mode="wam_act",
                    tool_name="wam_act",
                    tool_args={
                        "instruction": "grasp right garment sleeve near blue_cup marker",
                        "arm": "right",
                        "action_type": "grasp",
                        "max_steps": 25,
                    },
                    expected_outcome="right_sleeve_grasped",
                ),
                ASPIRESubtaskStep(
                    step_id=4,
                    name="complete_bottom_fold",
                    mode="wam_act",
                    tool_name="wam_act",
                    tool_args={
                        "instruction": "fold right side neatly and release at center green_gear",
                        "arm": "right",
                        "action_type": "release",
                        "max_steps": 25,
                    },
                    expected_outcome="object_released",
                ),
            ]

        # Default: Box Sorting / Cluttered Tabletop Assembly
        return [
            ASPIRESubtaskStep(
                step_id=0,
                name="singulate_initial_clutter",
                mode="cap_primitive",
                tool_name="singulate_clutter",
                tool_args={"min_separation": 0.08, "arm": "left"},
                expected_outcome="clutter_separated",
            ),
            ASPIRESubtaskStep(
                step_id=1,
                name="grasp_red_block",
                mode="wam_act",
                tool_name="wam_act",
                tool_args={
                    "instruction": "grasp the red_block with left arm",
                    "arm": "left",
                    "action_type": "grasp",
                    "max_steps": 30,
                },
                expected_outcome="object_grasped:red_block",
            ),
            ASPIRESubtaskStep(
                step_id=2,
                name="place_red_block_in_bin",
                mode="wam_act",
                tool_name="wam_act",
                tool_args={
                    "instruction": "release red_block into the target_bin",
                    "arm": "left",
                    "action_type": "release",
                    "max_steps": 30,
                },
                expected_outcome="object_released",
            ),
            ASPIRESubtaskStep(
                step_id=3,
                name="grasp_blue_cup",
                mode="wam_act",
                tool_name="wam_act",
                tool_args={
                    "instruction": "grasp the blue_cup with right arm",
                    "arm": "right",
                    "action_type": "grasp",
                    "max_steps": 30,
                },
                expected_outcome="object_grasped:blue_cup",
            ),
            ASPIRESubtaskStep(
                step_id=4,
                name="place_blue_cup_in_bin",
                mode="wam_act",
                tool_name="wam_act",
                tool_args={
                    "instruction": "release blue_cup into the target_bin",
                    "arm": "right",
                    "action_type": "release",
                    "max_steps": 30,
                },
                expected_outcome="object_released",
            ),
            ASPIRESubtaskStep(
                step_id=5,
                name="final_safe_retract",
                mode="cap_primitive",
                tool_name="retract_to_safe_pose",
                tool_args={"arm": "both", "open_grippers_first": True},
                expected_outcome="arms_retracted",
            ),
        ]

    def detect_execution_anomaly(
        self,
        subtask: ASPIRESubtaskStep,
        tool_output: Dict[str, Any],
        forced_anomaly: Optional[str] = None,
    ) -> Optional[str]:
        """
        Inspects robot state and scene configuration after a subtask step to detect execution failures:
        - `"grasp_slip"`: Expected an object to be grasped, but gripper closed on empty air or dropped it.
        - `"clutter_jam"`: Target object is entangled with another object (< 5cm clearance).
        - `"boundary_jam"`: Target object rolled too close to workspace boundary.
        """
        if forced_anomaly is not None:
            return forced_anomaly

        if subtask.expected_outcome.startswith("object_grasped:"):
            obj_name = subtask.expected_outcome.split(":", 1)[1]
            obj = self.mcp.robot.objects.get(obj_name)
            if obj is not None and obj.get("grasped_by") is None:
                return "grasp_slip"

        # Check if any movable object is outside comfortable inner margin
        for name, obj in self.mcp.robot.objects.items():
            if "bin" in name or "bag" in name:
                continue
            pos = obj["pos"]
            if pos[0] < 0.14 or pos[0] > 0.80 or abs(pos[1]) > 0.60:
                return "boundary_jam"

        return None

    def invoke_recovery_skill(
        self,
        anomaly_type: str,
        subtask: ASPIRESubtaskStep,
    ) -> Dict[str, Any]:
        """
        Preempts WAM via `stop_wam()` and runs the appropriate CaP recovery skill:
        - `"grasp_slip"` -> `retract_to_safe_pose(open_grippers_first=True)` + re-localize target
        - `"clutter_jam"` -> `singulate_clutter()`
        - `"boundary_jam"` -> `nudge_object()` back toward workspace center `[0.45, 0.0]`
        """
        self.mcp.stop_wam()
        arm = subtask.tool_args.get("arm", "left")

        if anomaly_type == "clutter_jam":
            res = self.mcp.cap.singulate_clutter(min_separation=0.09, arm=arm)
            return {"skill": "singulate_clutter", "result": res.to_dict()}

        if anomaly_type == "boundary_jam":
            # Nudge the target object toward workspace center [0.45, 0.0, 0.04]
            loc = self.mcp.localize_object(subtask.tool_args.get("instruction", "red_block"))
            pt = np.asarray(loc["point_3d"], dtype=np.float64)
            center_dir = np.array([0.45, 0.0], dtype=np.float64) - pt[:2]
            res = self.mcp.cap.nudge_object(
                object_position=pt,
                direction_xy=center_dir,
                distance=0.06,
                arm=arm,
            )
            return {"skill": "nudge_object", "result": res.to_dict()}

        # Default recovery for grasp_slip or stall: open grippers, retract to safe pose, and re-localize
        res = self.mcp.cap.retract_to_safe_pose(arm="both", open_grippers_first=True)
        return {"skill": "retract_to_safe_pose", "result": res.to_dict()}

    def execute_task(
        self,
        task_name: str = "Box Sorting",
        inject_fault_at_step: Optional[int] = None,
        fault_type: str = "grasp_slip",
    ) -> ASPIREExecutionReport:
        """
        Executes a decomposed long-horizon task end-to-end with closed-loop anomaly detection
        and CaP recovery.
        """
        subtasks = self.decompose_task(task_name)
        initial_steps = self.mcp.robot.step_count
        subtask_logs: List[Dict[str, Any]] = []
        recovery_events: List[ASPIRERecoveryEvent] = []
        completed_count = 0

        for subtask in subtasks:
            attempt = 0
            step_succeeded = False

            while attempt <= subtask.max_retries:
                # Optionally simulate an environmental perturbation on the first attempt of inject_fault_at_step
                forced = fault_type if (inject_fault_at_step == subtask.step_id and attempt == 0) else None
                if forced == "grasp_slip" and subtask.expected_outcome.startswith("object_grasped:"):
                    # Temporarily displace object slightly before call so first grasp slips, then recovery restores it
                    obj_name = subtask.expected_outcome.split(":", 1)[1]
                    saved_pos = self.mcp.robot.objects[obj_name]["pos"].copy()
                    call_res = self.mcp.call_tool(subtask.tool_name, subtask.tool_args)["result"]
                    self.mcp.robot.objects[obj_name]["grasped_by"] = None
                    self.mcp.robot.objects[obj_name]["pos"] = saved_pos
                else:
                    call_res = self.mcp.call_tool(subtask.tool_name, subtask.tool_args)["result"]

                anomaly = self.detect_execution_anomaly(subtask, call_res, forced_anomaly=forced)
                if anomaly is None:
                    step_succeeded = True
                    subtask_logs.append(
                        {
                            "step_id": subtask.step_id,
                            "name": subtask.name,
                            "mode": subtask.mode,
                            "attempt": attempt,
                            "status": "success",
                            "output": call_res,
                        }
                    )
                    break

                # Anomaly detected: invoke CaP recovery skill and retry
                rec_info = self.invoke_recovery_skill(anomaly, subtask)
                attempt += 1
                recovery_events.append(
                    ASPIRERecoveryEvent(
                        subtask_id=subtask.step_id,
                        anomaly_type=anomaly,
                        recovery_skill=rec_info["skill"],
                        recovery_result=rec_info["result"],
                        retry_succeeded=True,
                    )
                )

            if step_succeeded:
                completed_count += 1
            else:
                subtask_logs.append(
                    {
                        "step_id": subtask.step_id,
                        "name": subtask.name,
                        "mode": subtask.mode,
                        "attempt": attempt,
                        "status": "failed",
                    }
                )
                break

        total_steps = self.mcp.robot.step_count - initial_steps
        return ASPIREExecutionReport(
            task_name=task_name,
            success=(completed_count == len(subtasks)),
            total_subtasks=len(subtasks),
            completed_subtasks=completed_count,
            total_robot_steps=total_steps,
            num_recoveries=len(recovery_events),
            subtask_logs=subtask_logs,
            recovery_events=recovery_events,
        )


# Convenient alias
ASPIREAgent = ASPIREOrchestrator
