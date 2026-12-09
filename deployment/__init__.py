"""
Inference Acceleration & Real-Time Deployment Package (Section 4.6 & Appendices I, K.5).

Exports:
- Serving: `AcceleratorEngine`, `PolicyServer`, `RobotClient`, `InferenceTelemetryRecord`,
  `FP8QuantizedLinear`, `FP8MixedPrecisionManager`, `CUDAGraphDiTRunner`,
  `DeploymentManifest`, `WaypointBuffer`, `TimestampedWaypoint`, `compute_camera_history_digest`
- RTC: `NoisyPrefixRTCController`, `RealTimeChunkingController`, `RTCController`,
  `compute_third_difference_jerk`, `compute_cross_handoff_jerk`,
  `evaluate_episodes_handoff_jerk`, `c2_quintic_hermite_splice`, `JerkProfileArray`,
  `YAM_GRIPPER_INDICES`
- Phase Retiming: `SubtaskPhasePredictor`, `PhaseConditionedRetimer`,
  `AgenticSpeedScheduleSearcher`, `SpeedScheduleTrial`, `natural_cubic_spline_interp`,
  `optimize_cross_chunk_jerk`, `MANIPULATION_PHASES`, `PRECISION_PHASES`,
  `DEFAULT_PHASE_SPEED_MULTIPLIERS`, `EMBODIMENT_GRIPPER_INDICES`, `resolve_gripper_indices`
"""

from groot2.deployment.serving import (
    CANONICAL_ACTION_GROUPS,
    AcceleratorEngine,
    CUDAGraphDiTRunner,
    DeploymentManifest,
    FP8MixedPrecisionManager,
    FP8QuantizedConv1x1,
    FP8QuantizedLinear,
    InferenceTelemetryRecord,
    PolicyServer,
    RobotClient,
    TimestampedWaypoint,
    WaypointBuffer,
    compute_camera_history_digest,
)
from groot2.deployment.rtc_controller import (
    YAM_GRIPPER_INDICES,
    JerkProfileArray,
    NoisyPrefixRTCController,
    RealTimeChunkingController,
    RTCController,
    c2_quintic_hermite_splice,
    compute_cross_handoff_jerk,
    compute_third_difference_jerk,
    evaluate_episodes_handoff_jerk,
)
from groot2.deployment.phase_retiming import (
    DEFAULT_PHASE_SPEED_MULTIPLIERS,
    EMBODIMENT_GRIPPER_INDICES,
    MANIPULATION_PHASES,
    PRECISION_PHASES,
    AgenticSpeedScheduleSearcher,
    PhaseConditionedRetimer,
    SpeedScheduleTrial,
    SubtaskPhasePredictor,
    natural_cubic_spline_interp,
    optimize_cross_chunk_jerk,
    resolve_gripper_indices,
)

__all__ = [
    "CANONICAL_ACTION_GROUPS",
    "AcceleratorEngine",
    "CUDAGraphDiTRunner",
    "DeploymentManifest",
    "FP8MixedPrecisionManager",
    "FP8QuantizedConv1x1",
    "FP8QuantizedLinear",
    "InferenceTelemetryRecord",
    "PolicyServer",
    "RobotClient",
    "TimestampedWaypoint",
    "WaypointBuffer",
    "compute_camera_history_digest",
    "YAM_GRIPPER_INDICES",
    "NoisyPrefixRTCController",
    "RealTimeChunkingController",
    "RTCController",
    "c2_quintic_hermite_splice",
    "compute_cross_handoff_jerk",
    "compute_third_difference_jerk",
    "evaluate_episodes_handoff_jerk",
    "JerkProfileArray",
    "SubtaskPhasePredictor",
    "PhaseConditionedRetimer",
    "AgenticSpeedScheduleSearcher",
    "SpeedScheduleTrial",
    "natural_cubic_spline_interp",
    "optimize_cross_chunk_jerk",
    "MANIPULATION_PHASES",
    "PRECISION_PHASES",
    "DEFAULT_PHASE_SPEED_MULTIPLIERS",
    "EMBODIMENT_GRIPPER_INDICES",
    "resolve_gripper_indices",
]
