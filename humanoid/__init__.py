"""
Humanoid Whole-Body Loco-Manipulation Package (Sec. 3.5 & Appendix H).

Exports:
- `FiniteScalarQuantizer`, `UniversalTokenModule`, `SONICMotionTokenizer`,
  `SONICWholeBodyController`, `UnitreeG1Config`, `UNITREE_G1_JOINT_NAMES`,
  `UNITREE_G1_TORQUE_LIMITS`, `resolve_unitree_g1_mjcf_path`
- `UnitreeG1LocoManipulationCoordinator`, `S2S1S0Coordinator`, `HumanoidLocoManipulator`,
  `S2SubtaskPlan`, `S1PredictionChunk`
- `MuJoCoReal2SimGraspSimulator`, `CMAESReal2SimOptimizer`, `Real2SimSceneParams`,
  `PhysicalValidityGateResult`
"""

from groot2.humanoid.sonic_controller import (
    FiniteScalarQuantizer,
    SONICMotionTokenizer,
    SONICWholeBodyController,
    UNITREE_G1_JOINT_NAMES,
    UNITREE_G1_TORQUE_LIMITS,
    UnitreeG1Config,
    UniversalTokenModule,
    resolve_unitree_g1_mjcf_path,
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
    MuJoCoReal2SimGraspSimulator,
    PhysicalValidityGateResult,
    Real2SimSceneParams,
)

__all__ = [
    "FiniteScalarQuantizer",
    "UniversalTokenModule",
    "SONICMotionTokenizer",
    "SONICWholeBodyController",
    "UnitreeG1Config",
    "UNITREE_G1_JOINT_NAMES",
    "UNITREE_G1_TORQUE_LIMITS",
    "resolve_unitree_g1_mjcf_path",
    "UnitreeG1LocoManipulationCoordinator",
    "S2S1S0Coordinator",
    "HumanoidLocoManipulator",
    "S2SubtaskPlan",
    "S1PredictionChunk",
    "MuJoCoReal2SimGraspSimulator",
    "CMAESReal2SimOptimizer",
    "Real2SimSceneParams",
    "PhysicalValidityGateResult",
]
