"""GRPO-Induced Self-Imitation Post-Training (Section F.1.1, Eq. 16).

Implements the two-stage GRPO -> Self-Imitation pipeline from the GR00T 2 whitepaper:
1. Harvests online RL rollout trajectories from a GRPO-CPS policy and filters for
   successful episodes D_succ = {tau : R(tau) == 1}, optionally ranking and pruning
   by completion speed (episode length T) and action smoothness (third-difference jerk).
2. Fine-tunes a fresh SFT-initialized GR00T 2 policy on D_succ using the joint
   video-action flow-matching objective Eq. (16):
       L_SI(theta) = lambda_v * L_video(theta; D_succ) + lambda_a * L_action(theta; D_succ).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from groot2.rl.grpo_cps import GRPORolloutTrajectory, JointVelocityPolicyAdapter


@dataclass
class SelfImitationSample:
    """Single chunk training transition extracted from a successful trajectory tau in D_succ."""

    obs: Dict[str, Any]
    target_action: torch.Tensor  # Clean action chunk [H, D_action]
    target_video_latents: torch.Tensor  # Clean future video latents [C_lat, T_lat, H_lat, W_lat] or [B, ...]
    episode_length: int
    smoothness_cost: float


@dataclass
class SelfImitationLossOutput:
    """Breakdown of the Eq. (16) Self-Imitation joint flow-matching loss."""

    total_loss: torch.Tensor
    video_loss: torch.Tensor
    action_loss: torch.Tensor
    lambda_v: float
    lambda_a: float
    num_samples: int


def compute_trajectory_smoothness_cost(actions: torch.Tensor) -> float:
    """Compute mean squared third-difference jerk (or lower-order finite difference if short)."""
    if actions.ndim == 3:
        # Flatten chunks into continuous sequence [T_total, D_action]
        seq = actions.reshape(-1, actions.shape[-1]).to(dtype=torch.float32)
    else:
        seq = actions.to(dtype=torch.float32)

    T = seq.shape[0]
    if T >= 4:
        diff3 = seq[3:] - 3.0 * seq[2:-1] + 3.0 * seq[1:-2] - seq[:-3]
        return float(diff3.pow(2).mean().item())
    if T >= 2:
        diff1 = seq[1:] - seq[:-1]
        return float(diff1.pow(2).mean().item())
    return 0.0


class SuccessTrajectoryFilter:
    """Filters rollout trajectories into D_succ = {tau : R(tau) == 1} with quality ranking."""

    def __init__(
        self,
        success_return_threshold: float = 1.0,
        top_k_fraction: float = 1.0,
        speed_weight: float = 1.0,
        smoothness_weight: float = 0.1,
    ) -> None:
        self.success_return_threshold = float(success_return_threshold)
        self.top_k_fraction = float(max(0.01, min(1.0, top_k_fraction)))
        self.speed_weight = float(speed_weight)
        self.smoothness_weight = float(smoothness_weight)

    def filter_successful_trajectories(
        self,
        trajectories: Sequence[GRPORolloutTrajectory],
    ) -> List[GRPORolloutTrajectory]:
        """Retain only successful trajectories D_succ = {tau : R(tau) == 1} ranked by speed & smoothness."""
        succ_with_scores: List[Tuple[float, GRPORolloutTrajectory]] = []
        for traj in trajectories:
            is_succ = traj.success or (traj.episode_return >= self.success_return_threshold - 1e-5)
            if not is_succ or traj.length == 0:
                continue
            chunk_actions = torch.stack([s.full_action.detach().cpu() for s in traj.steps], dim=0)
            jerk_cost = compute_trajectory_smoothness_cost(chunk_actions)
            quality_cost = self.speed_weight * float(traj.length) + self.smoothness_weight * jerk_cost
            succ_with_scores.append((quality_cost, traj))

        succ_with_scores.sort(key=lambda item: item[0])
        if not succ_with_scores:
            return []

        keep_count = max(1, int(round(len(succ_with_scores) * self.top_k_fraction)))
        return [traj for _, traj in succ_with_scores[:keep_count]]

    def extract_samples(
        self,
        trajectories: Sequence[GRPORolloutTrajectory],
        default_video_latent_shape: Tuple[int, ...] = (1, 16, 2, 6, 8),
    ) -> List[SelfImitationSample]:
        """Extract chunk-level (obs, target_action, target_video_latents) samples from D_succ."""
        succ_trajs = self.filter_successful_trajectories(trajectories)
        samples: List[SelfImitationSample] = []

        for traj in succ_trajs:
            chunk_actions = torch.stack([s.full_action.detach().cpu() for s in traj.steps], dim=0)
            smoothness_cost = compute_trajectory_smoothness_cost(chunk_actions)

            for step in traj.steps:
                act = step.full_action.detach()
                if act.ndim == 2:
                    act = act.unsqueeze(0)

                if step.target_video_latents is not None:
                    vid_target = step.target_video_latents.detach()
                elif step.predicted_video_latents is not None:
                    vid_target = step.predicted_video_latents.detach()
                else:
                    vid_target = torch.zeros(default_video_latent_shape, dtype=act.dtype, device=act.device)

                if vid_target.ndim == len(default_video_latent_shape) - 1:
                    vid_target = vid_target.unsqueeze(0)

                samples.append(
                    SelfImitationSample(
                        obs=step.obs,
                        target_action=act,
                        target_video_latents=vid_target,
                        episode_length=traj.length,
                        smoothness_cost=smoothness_cost,
                    )
                )
        return samples


def compute_self_imitation_loss(
    policy: nn.Module,
    samples: Sequence[SelfImitationSample],
    lambda_v: float = 1.0,
    lambda_a: float = 1.0,
) -> SelfImitationLossOutput:
    """Compute Eq. (16) Self-Imitation joint flow-matching loss on D_succ:

        L_SI(theta) = lambda_v * L_video(theta; D_succ) + lambda_a * L_action(theta; D_succ)

    Under standard linear flow matching:
        a^(tau) = (1 - tau) * a_0 + tau * eps_a,   target velocity v_a* = eps_a - a_0
        z^(tau) = (1 - tau) * z_0 + tau * eps_v,   target velocity v_v* = eps_v - z_0
        L_action = E[ || v_theta^action - (eps_a - a_0) ||_2^2 ]
        L_video  = E[ || v_theta^video  - (eps_v - z_0) ||_2^2 ]
    """
    device = next(policy.parameters()).device
    adapter = JointVelocityPolicyAdapter(policy)

    if not samples:
        zero = torch.tensor(0.0, dtype=torch.float32, device=device, requires_grad=True)
        return SelfImitationLossOutput(
            total_loss=zero,
            video_loss=zero.detach(),
            action_loss=zero.detach(),
            lambda_v=float(lambda_v),
            lambda_a=float(lambda_a),
            num_samples=0,
        )

    video_losses: List[torch.Tensor] = []
    action_losses: List[torch.Tensor] = []

    for sample in samples:
        a_0 = sample.target_action.to(device=device, dtype=torch.float32)
        z_0 = sample.target_video_latents.to(device=device, dtype=torch.float32)
        B = a_0.shape[0]

        # Sample flow noise level tau ~ U(0, 1)
        tau_scalar = float(torch.rand(1, device=device).item())
        eps_a = torch.randn_like(a_0)
        eps_v = torch.randn_like(z_0)

        a_noisy = (1.0 - tau_scalar) * a_0 + tau_scalar * eps_a
        z_noisy = (1.0 - tau_scalar) * z_0 + tau_scalar * eps_v

        target_v_action = eps_a - a_0
        target_v_video = eps_v - z_0

        pred_v_action, pred_v_video = adapter.predict_joint_velocities(
            obs=sample.obs,
            a_k=a_noisy,
            z_k=z_noisy,
            sigma_k=tau_scalar,
        )

        # Align shapes if video latent shapes differ in temporal frames
        if pred_v_video.shape != target_v_video.shape:
            target_v_video = target_v_video.reshape_as(pred_v_video) if target_v_video.numel() == pred_v_video.numel() else torch.zeros_like(pred_v_video)

        action_losses.append(F.mse_loss(pred_v_action, target_v_action))
        video_losses.append(F.mse_loss(pred_v_video, target_v_video))

    l_video = torch.stack(video_losses).mean()
    l_action = torch.stack(action_losses).mean()
    total = float(lambda_v) * l_video + float(lambda_a) * l_action

    return SelfImitationLossOutput(
        total_loss=total,
        video_loss=l_video,
        action_loss=l_action,
        lambda_v=float(lambda_v),
        lambda_a=float(lambda_a),
        num_samples=len(samples),
    )


class SelfImitationTrainer:
    """Trainer for GRPO-Induced Self-Imitation (Sec. F.1.1, Eq. 16).

    Distills successful rollouts D_succ = {tau : R(tau) == 1} collected by an online
    GRPO policy back into a fresh SFT-initialized GR00T 2 policy via joint flow matching.
    """

    def __init__(
        self,
        sft_policy: nn.Module,
        lambda_v: float = 1.0,
        lambda_a: float = 1.0,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 1.0,
        top_k_fraction: float = 1.0,
        default_video_latent_shape: Tuple[int, ...] = (1, 16, 2, 6, 8),
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.policy = sft_policy.to(self.device)
        self.lambda_v = float(lambda_v)
        self.lambda_a = float(lambda_a)
        self.max_grad_norm = float(max_grad_norm)
        self.default_video_latent_shape = tuple(default_video_latent_shape)

        self.trajectory_filter = SuccessTrajectoryFilter(
            success_return_threshold=1.0,
            top_k_fraction=top_k_fraction,
        )
        self.successful_buffer: List[SelfImitationSample] = []

        self.optimizer = torch.optim.AdamW(
            [p for p in self.policy.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=weight_decay,
        )

    def ingest_trajectories(
        self,
        trajectories: Sequence[GRPORolloutTrajectory],
    ) -> int:
        """Filter successful trajectories R(tau) == 1 and append their chunks to D_succ."""
        new_samples = self.trajectory_filter.extract_samples(
            trajectories=trajectories,
            default_video_latent_shape=self.default_video_latent_shape,
        )
        self.successful_buffer.extend(new_samples)
        return len(new_samples)

    def train_step(
        self,
        batch_size: int = 8,
        samples_override: Optional[Sequence[SelfImitationSample]] = None,
    ) -> Dict[str, float]:
        """Run one gradient step of Eq. (16) joint flow-matching on D_succ."""
        pool = list(samples_override) if samples_override is not None else self.successful_buffer
        if not pool:
            return {
                "total_loss": 0.0,
                "video_loss": 0.0,
                "action_loss": 0.0,
                "num_samples": 0.0,
                "buffer_size": float(len(self.successful_buffer)),
            }

        if len(pool) <= batch_size:
            batch = pool
        else:
            perm = torch.randperm(len(pool))[:batch_size].tolist()
            batch = [pool[i] for i in perm]

        self.optimizer.zero_grad()
        loss_out = compute_self_imitation_loss(
            policy=self.policy,
            samples=batch,
            lambda_v=self.lambda_v,
            lambda_a=self.lambda_a,
        )
        loss_out.total_loss.backward()
        if self.max_grad_norm > 0.0:
            nn.utils.clip_grad_norm_(
                [p for p in self.policy.parameters() if p.requires_grad],
                self.max_grad_norm,
            )
        self.optimizer.step()

        return {
            "total_loss": float(loss_out.total_loss.item()),
            "video_loss": float(loss_out.video_loss.item()),
            "action_loss": float(loss_out.action_loss.item()),
            "num_samples": float(loss_out.num_samples),
            "buffer_size": float(len(self.successful_buffer)),
        }
