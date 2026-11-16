"""
Inference Acceleration & Real-Time Deployment Package (Section 9 & Appendices I, K.5).

Exports:
- `AcceleratorEngine`, `PolicyServer`, `RobotClient`, `InferenceTelemetryRecord`
- `NoisyPrefixRTCController`, `RTCController`, `compute_third_difference_jerk`, `JerkProfileArray`
- `SubtaskPhasePredictor`, `PhaseConditionedRetimer`, `MANIPULATION_PHASES`, `DEFAULT_PHASE_SPEED_MULTIPLIERS`
"""

from groot2.deployment.serving import (
    AcceleratorEngine,
    InferenceTelemetryRecord,
    PolicyServer,
    RobotClient,
)
from groot2.deployment.rtc_controller import (
    JerkProfileArray,
    NoisyPrefixRTCController,
    RTCController,
    compute_third_difference_jerk,
)
from groot2.deployment.phase_retiming import (
    DEFAULT_PHASE_SPEED_MULTIPLIERS,
    MANIPULATION_PHASES,
    PhaseConditionedRetimer,
    SubtaskPhasePredictor,
)

__all__ = [
    "AcceleratorEngine",
    "InferenceTelemetryRecord",
    "PolicyServer",
    "RobotClient",
    "NoisyPrefixRTCController",
    "RTCController",
    "compute_third_difference_jerk",
    "JerkProfileArray",
    "SubtaskPhasePredictor",
    "PhaseConditionedRetimer",
    "MANIPULATION_PHASES",
    "DEFAULT_PHASE_SPEED_MULTIPLIERS",
]
