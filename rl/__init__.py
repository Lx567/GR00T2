"""GR00T 2 Reinforcement Learning Post-Training Suite (Sec. 3.3, 4.1, 4.5.3 & App. F).

Exports:
- Direct RL with Coefficients-Preserving Sampling, Flow-SDE & Context-Memory GRPO (`grpo_cps`, Eqs. 10-15)
- GRPO-Induced Self-Imitation (`self_imitation`, Eq. 16)
- Online SAC Residual RL for Real-World Adaptation (`residual_rl`, Eqs. 17-18)
- DreamDojo Action-Conditioned Rectified-Flow DiT Neural World Simulator (`dreamdojo_env`, Eqs. 19-20)
- Lance-Backed Distributed Online RL Infrastructure & Stateful Recovery (`online_infra`, App. F.3)
"""

from groot2.rl.dreamdojo_env import (
    ConditioningLatentNoiseAugmenter,
    DreamDojoEmbodimentAdapter,
    DreamDojoEnv,
    DreamDojoLatentWorldModel,
    MultiViewCanvasTiler,
    VideoMAERewardDetector,
    build_3d_sinusoidal_pos_embed,
    build_dreamdojo_dit_config,
    update_context_sliding_tail,
)
from groot2.rl.grpo_cps import (
    CoefficientsPreservingSampler,
    ContextGroupEntry,
    CPSStepOutput,
    FlowSDESampler,
    GRPOCPSLossOutput,
    GRPOCPSTrainer,
    GRPORolloutTrajectory,
    JointPassTransition,
    JointVelocityPolicyAdapter,
    PersistentContextMemoryTable,
    RolloutChunkStep,
    SceneSeedContextGrouper,
    compute_early_success_mask,
    compute_flow_data_and_noise_estimates,
    compute_grpo_cps_loss,
    compute_l2_weight_anchor_loss,
    consistent_replay_context,
    decoupled_2v4a_cps_rollout_step,
    verify_consistent_replay,
)
from groot2.rl.online_infra import (
    DeltaWeightSync,
    DynamicGPUPoolAllocator,
    PrioritizedTrajectoryEntry,
    RecordRecoveryClassification,
    SharedExperienceBuffer,
    StatefulRLRecoveryManager,
)
from groot2.rl.residual_rl import (
    BoundedResidualAccumulator,
    ClippedDoubleQCritic,
    EnsembleQCritic,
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
    # grpo_cps (Eqs. 10-15, Flow-SDE, Consistent Replay)
    "compute_flow_data_and_noise_estimates",
    "CPSStepOutput",
    "CoefficientsPreservingSampler",
    "FlowSDESampler",
    "SceneSeedContextGrouper",
    "ContextGroupEntry",
    "PersistentContextMemoryTable",
    "JointPassTransition",
    "RolloutChunkStep",
    "GRPORolloutTrajectory",
    "compute_early_success_mask",
    "compute_l2_weight_anchor_loss",
    "consistent_replay_context",
    "verify_consistent_replay",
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
    "EnsembleQCritic",
    "ClippedDoubleQCritic",
    "ResidualTransition",
    "SymmetricReplayMixBuffer",
    "ResidualActorLossOutput",
    "compute_demo_regularized_actor_loss",
    "OnlineResidualSACTrainer",
    # dreamdojo_env (Eqs. 19-20)
    "MultiViewCanvasTiler",
    "DreamDojoEmbodimentAdapter",
    "ConditioningLatentNoiseAugmenter",
    "update_context_sliding_tail",
    "build_dreamdojo_dit_config",
    "DreamDojoLatentWorldModel",
    "build_3d_sinusoidal_pos_embed",
    "VideoMAERewardDetector",
    "DreamDojoEnv",
    # online_infra (App. F.3 Fig. 48)
    "PrioritizedTrajectoryEntry",
    "SharedExperienceBuffer",
    "DeltaWeightSync",
    "DynamicGPUPoolAllocator",
    "RecordRecoveryClassification",
    "StatefulRLRecoveryManager",
]
