"""GR00T 2 Reinforcement Learning Post-Training Suite (Section 6, Appendix F, Appendix K.3).

Exports:
- Direct RL with Coefficients-Preserving Sampling & Context-Memory GRPO (`grpo_cps`, Eqs. 10-15)
- GRPO-Induced Self-Imitation (`self_imitation`, Eq. 16)
- Online SAC Residual RL for Real-World Adaptation (`residual_rl`, Eqs. 17-18)
- DreamDojo Action-Conditioned Neural World Simulator (`dreamdojo_env`, Eqs. 19-20)
- Distributed Online RL Infrastructure (`online_infra`, Sec. K.3)
"""

from groot2.rl.dreamdojo_env import (
    ConditioningLatentNoiseAugmenter,
    DreamDojoEnv,
    DreamDojoLatentWorldModel,
    MultiViewCanvasTiler,
    VideoMAERewardDetector,
    update_context_sliding_tail,
)
from groot2.rl.grpo_cps import (
    CoefficientsPreservingSampler,
    ContextGroupEntry,
    CPSStepOutput,
    GRPOCPSLossOutput,
    GRPOCPSTrainer,
    GRPORolloutTrajectory,
    JointPassTransition,
    JointVelocityPolicyAdapter,
    PersistentContextMemoryTable,
    RolloutChunkStep,
    SceneSeedContextGrouper,
    compute_flow_data_and_noise_estimates,
    compute_grpo_cps_loss,
    compute_l2_weight_anchor_loss,
    decoupled_2v4a_cps_rollout_step,
)
from groot2.rl.online_infra import (
    PrioritizedTrajectoryEntry,
    SharedExperienceBuffer,
    StatefulRLRecoveryManager,
)
from groot2.rl.residual_rl import (
    BoundedResidualAccumulator,
    ClippedDoubleQCritic,
    FrozenGR00T2FeatureAssembler,
    OnlineResidualSACTrainer,
    ResidualActorLossOutput,
    ResidualGaussianActor,
    ResidualTransition,
    SymmetricReplayMixBuffer,
    compute_demo_regularized_actor_loss,
    se3_exp_map,
    se3_pose6d_compose,
    so3_exp_map,
    so3_log_map,
)
from groot2.rl.self_imitation import (
    SelfImitationLossOutput,
    SelfImitationSample,
    SelfImitationTrainer,
    SuccessTrajectoryFilter,
    compute_self_imitation_loss,
    compute_trajectory_smoothness_cost,
)

__all__ = [
    # grpo_cps (Eqs. 10-15)
    "compute_flow_data_and_noise_estimates",
    "CPSStepOutput",
    "CoefficientsPreservingSampler",
    "SceneSeedContextGrouper",
    "ContextGroupEntry",
    "PersistentContextMemoryTable",
    "JointPassTransition",
    "RolloutChunkStep",
    "GRPORolloutTrajectory",
    "compute_l2_weight_anchor_loss",
    "JointVelocityPolicyAdapter",
    "decoupled_2v4a_cps_rollout_step",
    "GRPOCPSLossOutput",
    "compute_grpo_cps_loss",
    "GRPOCPSTrainer",
    # self_imitation (Eq. 16)
    "SelfImitationSample",
    "SelfImitationLossOutput",
    "compute_trajectory_smoothness_cost",
    "SuccessTrajectoryFilter",
    "compute_self_imitation_loss",
    "SelfImitationTrainer",
    # residual_rl (Eqs. 17-18)
    "so3_exp_map",
    "so3_log_map",
    "se3_exp_map",
    "se3_pose6d_compose",
    "BoundedResidualAccumulator",
    "FrozenGR00T2FeatureAssembler",
    "ResidualGaussianActor",
    "ClippedDoubleQCritic",
    "ResidualTransition",
    "SymmetricReplayMixBuffer",
    "ResidualActorLossOutput",
    "compute_demo_regularized_actor_loss",
    "OnlineResidualSACTrainer",
    # dreamdojo_env (Eqs. 19-20)
    "MultiViewCanvasTiler",
    "ConditioningLatentNoiseAugmenter",
    "update_context_sliding_tail",
    "DreamDojoLatentWorldModel",
    "VideoMAERewardDetector",
    "DreamDojoEnv",
    # online_infra (Sec. K.3)
    "PrioritizedTrajectoryEntry",
    "SharedExperienceBuffer",
    "StatefulRLRecoveryManager",
]
