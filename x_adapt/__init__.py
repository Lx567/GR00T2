"""X-Adapt Cross-Embodiment Adaptation Suite of GR00T 2 (Section 5 & Appendix B/E).

Exports all 4 cross-embodiment zero-teleop adaptation pipelines:
1. retargeting (Sec. B.1.2): Egocentric Human / VR / Motion Capture -> 7-DoF Arm + 22-DoF Sharpa Hand
2. umi_transfer (Sec. B.2 & E.3): Gripper UMI -> YAM Bimanual Robot
3. dexumi (Sec. B.3, B.4, E.6): DexUMI Force-Compliant Exoskeleton & WAM-Native Inpainting
4. human_to_sim (Sec. B.5): Human-to-Sim-to-Real via V2D, CHORD RL, SAPG & Perturbation SFT Harvesting
"""

from groot2.x_adapt.dexumi import (
    AdaptiveCompliancePolicy,
    DexUMIToDexterTransfer,
    FingertipForceTorqueProjector,
    WAMNativeGreenScreenInpainter,
    XHAND1Kinematics,
    XHAND1KinematicSpec,
)
from groot2.x_adapt.human_to_sim import (
    CHORDRewardConfig,
    CHORDRewardFunction,
    PerturbationAugmentedSFTHarvester,
    PerturbationEvent,
    SAPGTrainer,
    V2DContactWrenchReconstructor,
    V2DReconstructionResult,
)
from groot2.x_adapt.retargeting import (
    Arm7DoFIKSolver,
    BimanualPalmBoxRetargetingPipeline,
    GravityAlignedBaseFrame,
    PalmBoxCoordinateFrame,
    PalmBoxFrameResult,
    Sharpa22DoFRetargeter,
    SharpaHandSpec,
    TrackerToWristCalibrator,
    make_se3,
    pose_to_6d_vector,
    se3_inverse,
    skew_symmetric,
    so3_exp,
    so3_log,
    vector_6d_to_pose,
)
from groot2.x_adapt.umi_transfer import (
    FisheyeToPinholeConfig,
    FisheyeToPinholeWarper,
    GraspSiteAligner,
    UMIToYAMCoTrainingMixer,
    rotation_matrix_to_6d_ortho,
)

__all__ = [
    # retargeting (Sec. B.1.2)
    "skew_symmetric",
    "so3_exp",
    "so3_log",
    "make_se3",
    "se3_inverse",
    "pose_to_6d_vector",
    "vector_6d_to_pose",
    "GravityAlignedBaseFrame",
    "TrackerToWristCalibrator",
    "PalmBoxFrameResult",
    "PalmBoxCoordinateFrame",
    "SharpaHandSpec",
    "Sharpa22DoFRetargeter",
    "Arm7DoFIKSolver",
    "BimanualPalmBoxRetargetingPipeline",
    # umi_transfer (Sec. B.2 & E.3)
    "FisheyeToPinholeConfig",
    "FisheyeToPinholeWarper",
    "GraspSiteAligner",
    "rotation_matrix_to_6d_ortho",
    "UMIToYAMCoTrainingMixer",
    # dexumi (Sec. B.3, B.4, E.6)
    "XHAND1KinematicSpec",
    "XHAND1Kinematics",
    "FingertipForceTorqueProjector",
    "AdaptiveCompliancePolicy",
    "WAMNativeGreenScreenInpainter",
    "DexUMIToDexterTransfer",
    # human_to_sim (Sec. B.5)
    "V2DReconstructionResult",
    "V2DContactWrenchReconstructor",
    "CHORDRewardConfig",
    "CHORDRewardFunction",
    "SAPGTrainer",
    "PerturbationEvent",
    "PerturbationAugmentedSFTHarvester",
]
