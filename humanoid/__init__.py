"""
Humanoid Whole-Body Loco-Manipulation Package (Section 8 & Appendix H).

Exports:
- `SONICMotionTokenizer`, `SONICWholeBodyController`, `UnitreeG1Config`, `UNITREE_G1_JOINT_NAMES`
- `UnitreeG1LocoManipulationCoordinator`, `S2S1S0Coordinator`, `HumanoidLocoManipulator`,
  `S2SubtaskPlan`, `S1PredictionChunk`
- `CMAESReal2SimOptimizer`, `Real2SimSceneParams`, `PhysicalValidityGateResult`
"""

from groot2.humanoid.sonic_controller import (
    SONICMotionTokenizer,
    SONICWholeBodyController,
    UNITREE_G1_JOINT_NAMES,
    UnitreeG1Config,
)
from groot2.humanoid.loco_manipulation import (
    HumanoidLocoManipulator,
    S1PredictionChunk,
    S2S1S0Coordinator,
    S2SubtaskPlan,
    UnitreeG1LocoManipulationCoordinator,
)
from groot2.humanoid.cma_es_real2sim import (
    CMAESReal2SimOptimizer,
    PhysicalValidityGateResult,
    Real2SimSceneParams,
)

__all__ = [
    "SONICMotionTokenizer",
    "SONICWholeBodyController",
    "UnitreeG1Config",
    "UNITREE_G1_JOINT_NAMES",
    "UnitreeG1LocoManipulationCoordinator",
    "S2S1S0Coordinator",
    "HumanoidLocoManipulator",
    "S2SubtaskPlan",
    "S1PredictionChunk",
    "CMAESReal2SimOptimizer",
    "Real2SimSceneParams",
    "PhysicalValidityGateResult",
]
