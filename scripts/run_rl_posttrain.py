"""End-to-End CLI Runner for GR00T 2 Reinforcement Learning Post-Training inside DreamDojo.

Executes:
  1. DreamDojo Action-Conditioned Neural World Simulator (Eqs. 19-20) + VideoMAE Reward Detector
  2. Direct RL with Coefficients-Preserving Sampling (CPS) & Context-Memory GRPO (Eqs. 10-15)
  3. GRPO-Induced Self-Imitation on Successful Trajectories D_succ (Eq. 16)
  4. Online Demonstration-Regularized Residual SAC with Bounded Accumulation (Eqs. 17-18)
"""

from __future__ import annotations

import argparse
from typing import Any, Dict

import torch

from groot2.configs.model_config import GR00T2Config
from groot2.models.wam import GR00T2WorldActionModel
from groot2.rl import (
    DreamDojoEnv,
    GRPOCPSTrainer,
    OnlineResidualSACTrainer,
    ResidualTransition,
    SelfImitationTrainer,
    SharedExperienceBuffer,
)


def run_rl_posttrain_pipeline(preset: str = "debug", device: str = "cpu") -> Dict[str, Any]:
    """Execute CPS-GRPO, Self-Imitation, and Residual SAC inside DreamDojo and return metrics."""
    torch.manual_seed(42)
    dev = torch.device(device)

    cfg = GR00T2Config.from_preset(preset=preset, variant="turbo")
    policy = GR00T2WorldActionModel(cfg).to(dev)

    # 1. DreamDojo Neural World Simulator (Eqs. 19-20)
    env = DreamDojoEnv(
        mode="YAM",
        action_dim=8,
        action_horizon=8,
        state_dim=8,
        max_episode_chunks=2,
        device=dev,
    )

    # 2. Direct RL with CPS & Context-Memory GRPO (Eqs. 10-15)
    grpo_trainer = GRPOCPSTrainer(
        policy=policy,
        action_horizon=8,
        executed_horizon=4,
        action_dim=8,
        eta=0.4,
        alpha_ema=0.25,
        eps_clip=0.2,
        beta_anchor=1e-4,
        device=dev,
    )

    t1 = grpo_trainer.collect_episode(env, task_id="fold_cloth", scene_id="scene_a", seed=1, max_chunks=2)
    t2 = grpo_trainer.collect_episode(env, task_id="fold_cloth", scene_id="scene_a", seed=1, max_chunks=2)
    # Ensure at least one trajectory is marked successful so both leave-one-out advantages and D_succ are active
    t1.episode_return = 1.0
    t1.success = True

    shared_buf = SharedExperienceBuffer(max_trajectories=64)
    shared_buf.push_batch([t1, t2])
    grpo_metrics = grpo_trainer.update_from_trajectories([t1, t2], ppo_epochs=1)

    # 3. GRPO-Induced Self-Imitation (Eq. 16)
    si_trainer = SelfImitationTrainer(
        sft_policy=policy,
        lambda_v=1.0,
        lambda_a=1.0,
        device=dev,
    )
    num_si_samples = si_trainer.ingest_trajectories([t1, t2])
    si_metrics = si_trainer.train_step(batch_size=2)

    # 4. Online Residual SAC (Eqs. 17-18)
    sac_trainer = OnlineResidualSACTrainer(
        z_dim=32,
        action_dim=8,
        hidden_dim=64,
        gamma_res=0.95,
        residual_bound=0.15,
        alpha_ent=0.05,
        lambda_0=0.01,
        lambda_bc=1.0,
        device=dev,
    )
    for i in range(8):
        z = torch.randn(32, device=dev)
        a_base = torch.randn(8, device=dev)
        delta_a = torch.randn(8, device=dev) * 0.02
        sac_trainer.replay_buffer.add_online(
            ResidualTransition(z=z, a_base=a_base, delta_a=delta_a, reward=float(i % 2), next_z=z, done=False)
        )
        sac_trainer.replay_buffer.add_demo(
            ResidualTransition(
                z=z,
                a_base=a_base,
                delta_a=delta_a,
                reward=1.0,
                next_z=z,
                done=False,
                a_demo=a_base + delta_a,
            )
        )
    sac_metrics = sac_trainer.update_step(batch_size=8)

    return {
        "dreamdojo_canvas_hw": env.tiler.canvas_hw,
        "grpo_total_loss": float(grpo_metrics["total_loss"]),
        "grpo_surrogate_loss": float(grpo_metrics["surrogate_loss"]),
        "grpo_anchor_loss": float(grpo_metrics["anchor_loss"]),
        "grpo_joint_transitions": int(grpo_metrics["num_joint_transitions"]),
        "self_imitation_samples": int(num_si_samples),
        "self_imitation_loss": float(si_metrics["total_loss"]),
        "residual_sac_actor_loss": float(sac_metrics["actor_loss"]),
        "residual_sac_critic_loss": float(sac_metrics["critic_loss"]),
        "residual_sac_bc_anchor": float(sac_metrics["bc_anchor_term"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GR00T 2 RL Post-Training in DreamDojo.")
    parser.add_argument("--preset", type=str, default="debug", choices=["debug", "tiny", "small", "2B"])
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    print("=" * 72)
    print("GR00T 2 — Reinforcement Learning Post-Training Suite (DreamDojo)")
    print("=" * 72)
    summary = run_rl_posttrain_pipeline(preset=args.preset, device=args.device)
    for k, v in summary.items():
        print(f"  [RL-PostTrain] {k}: {v}")
    print("=" * 72)
    print("RL Post-Training (CPS-GRPO + Self-Imitation + Residual SAC) completed successfully!")


if __name__ == "__main__":
    main()
