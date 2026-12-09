"""GRPO-Induced Self-Imitation Post-Training (App. F.1.1, Eq. 16).

Implements the two-stage GRPO -> Self-Imitation pipeline from the GR00T 2 whitepaper:
1. Harvests online RL rollout trajectories from a GRPO-CPS policy and filters for
   successful episodes `D_succ = {tau : R(tau) == 1}`, optionally ranking and pruning
   by completion speed (episode length `T`) and action smoothness (third-difference jerk).
2. Restarts from the **same SFT initialization checkpoint** as GRPO (NOT from the GRPO
   weights; App. F.1.1 p. 86) and performs batched joint video-action Rectified-Flow
   fine-tuning directly on `GR00T2WorldActionModel` using Eq. (16):
       `L_SI(theta) = lambda_v * L_video(theta; D_succ) + lambda_a * L_action(theta; D_succ)`.

Strict Target Integrity:
  - NEVER substitutes `torch.zeros` or hallucinated `predicted_video_latents` when
    recorded/simulated ground-truth `target_video_latents` are missing!
  - Samples without valid `target_video_latents` are explicitly masked out of `L_video`
    via `video_mask` (`has_valid_video_target=False`) or dropped when `require_video_targets=True`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from groot2.rl.grpo_cps import GRPORolloutTrajectory, JointVelocityPolicyAdapter


@dataclass
class SelfImitationSample:
    """Single chunk training transition extracted from a successful trajectory `tau in D_succ`."""

    obs: Dict[str, Any]
    target_action: torch.Tensor  # Clean action chunk [1, H, D_action] or [H, D_action]
    target_video_latents: Optional[torch.Tensor]  # Recorded/simulated next-window GT latents (NEVER zeros/hallucinations)
    episode_length: int
    smoothness_cost: float
    has_valid_video_target: bool = True


@dataclass
class SelfImitationLossOutput:
    """Breakdown of the Eq. (16) Self-Imitation joint flow-matching loss."""

    total_loss: torch.Tensor
    video_loss: torch.Tensor
    action_loss: torch.Tensor
    lambda_v: float
    lambda_a: float
    num_samples: int
    num_valid_video_samples: int = 0


def compute_trajectory_smoothness_cost(actions: torch.Tensor) -> float:
    """Compute mean squared third-difference jerk (or lower-order finite difference if short)."""
    if actions.ndim == 3:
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
    """Filters rollout trajectories into `D_succ = {tau : R(tau) == 1}` with quality ranking."""

    def __init__(
        self,
        success_return_threshold: float = 1.0,
        top_k_fraction: float = 1.0,
        speed_weight: float = 1.0,
        smoothness_weight: float = 0.1,
        require_video_targets: bool = False,
    ) -> None:
        self.success_return_threshold = float(success_return_threshold)
        self.top_k_fraction = float(max(0.01, min(1.0, top_k_fraction)))
        self.speed_weight = float(speed_weight)
        self.smoothness_weight = float(smoothness_weight)
        self.require_video_targets = bool(require_video_targets)

    def filter_successful_trajectories(
        self,
        trajectories: Sequence[GRPORolloutTrajectory],
    ) -> List[GRPORolloutTrajectory]:
        """Retain only successful trajectories `D_succ = {tau : R(tau) == 1}` ranked by speed & smoothness."""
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
        default_video_latent_shape: Optional[Tuple[int, ...]] = None,
        require_video_targets: Optional[bool] = None,
    ) -> List[SelfImitationSample]:
        """Extract `(obs, target_action, target_video_latents)` chunks strictly from real GT targets.

        NEVER fabricates `torch.zeros` or substitutes hallucinated `step.predicted_video_latents`
        when `step.target_video_latents` is absent! If `target_video_latents is None`:
          - When `require_video_targets=True`: skips the sample.
          - When `require_video_targets=False`: emits `target_video_latents=None` and
            `has_valid_video_target=False` so `compute_self_imitation_loss` explicitly masks
            out `L_video` for that sample.
        """
        del default_video_latent_shape  # Preserved in signature for backwards compatibility; never fabricates zeros
        req_vid = self.require_video_targets if require_video_targets is None else bool(require_video_targets)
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
                    vid_target: Optional[torch.Tensor] = step.target_video_latents.detach()
                    if vid_target.ndim in (4, 5) and vid_target.shape[0] != 1:
                        # Handle unbatched [C, T, H, W] (4D) or [V, T, C, H, W] (5D)
                        if vid_target.ndim == 4:
                            vid_target = vid_target.unsqueeze(0)
                    has_valid_vid = True
                else:
                    if req_vid:
                        continue
                    vid_target = None
                    has_valid_vid = False

                samples.append(
                    SelfImitationSample(
                        obs=step.obs,
                        target_action=act,
                        target_video_latents=vid_target,
                        episode_length=traj.length,
                        smoothness_cost=smoothness_cost,
                        has_valid_video_target=has_valid_vid,
                    )
                )
        return samples


def _sample_signature(sample: SelfImitationSample) -> Tuple[Any, ...]:
    obs = sample.obs
    emb = str(obs.get("embodiment", obs.get("embodiment_tag", "yam")))
    h_in = obs.get("history_video", obs.get("multiview_latents", obs.get("z_hist", obs.get("context_latents", None))))
    p_in = obs.get("proprio_state", obs.get("state", None))
    return (
        emb,
        tuple(sample.target_action.shape),
        tuple(sample.target_video_latents.shape) if sample.target_video_latents is not None else None,
        sample.has_valid_video_target,
        tuple(h_in.shape) if isinstance(h_in, torch.Tensor) else None,
        tuple(p_in.shape) if isinstance(p_in, torch.Tensor) else None,
    )


def compute_self_imitation_loss(
    policy: nn.Module,
    samples: Sequence[SelfImitationSample],
    lambda_v: float = 1.0,
    lambda_a: float = 1.0,
    use_shifted_flow_schedule: bool = True,
) -> SelfImitationLossOutput:
    """Compute batched Eq. (16) Self-Imitation joint Rectified-Flow loss on `D_succ`:

        `L_SI(theta) = lambda_v * L_video(theta; D_succ) + lambda_a * L_action(theta; D_succ)`

    Runs real batched forward passes directly on `GR00T2WorldActionModel` (via non-blind
    `JointVelocityPolicyAdapter`), adapting ground-truth `target_video_latents` cleanly into
    the WAM's multi-view latent space BEFORE flow interpolation so `L_video` NEVER sees zero
    fallbacks or shape-mismatch corruption. Samples lacking valid video targets are explicitly
    masked out of `L_video` via `video_mask`.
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
            num_valid_video_samples=0,
        )

    # Group homogeneous samples so we run real batched forward passes
    groups: Dict[Tuple[Any, ...], List[SelfImitationSample]] = {}
    for s in samples:
        groups.setdefault(_sample_signature(s), []).append(s)

    per_sample_action_losses: List[torch.Tensor] = []
    per_sample_video_losses: List[torch.Tensor] = []
    video_valid_flags: List[torch.Tensor] = []
    num_valid_video = 0
    is_wam = adapter._is_groot2_wam()
    flow_sched = getattr(policy, "flow_schedule", None) if use_shifted_flow_schedule else None

    for grp_samples in groups.values():
        B = len(grp_samples)
        obs_list = [s.obs for s in grp_samples]
        a_0 = torch.cat(
            [
                (s.target_action if s.target_action.ndim == 3 else s.target_action.unsqueeze(0)).to(
                    device=device, dtype=torch.float32
                )
                for s in grp_samples
            ],
            dim=0,
        )

        # Sample flow timesteps (RectifiedFlowSchedule shifted logit-normal if available, else U(0, 1))
        if flow_sched is not None and hasattr(flow_sched, "sample_decoupled_sigmas"):
            sigma_v, sigma_a = flow_sched.sample_decoupled_sigmas(
                batch_size=B, device=device, dtype=torch.float32
            )
        else:
            sigma_v = torch.rand((B,), device=device, dtype=torch.float32)
            sigma_a = sigma_v

        eps_a = torch.randn_like(a_0)
        sa_b = sigma_a.view(B, 1, 1)
        a_noisy = (1.0 - sa_b) * a_0 + sa_b * eps_a
        target_v_action = eps_a - a_0

        has_vid = bool(
            grp_samples[0].has_valid_video_target and grp_samples[0].target_video_latents is not None
        )

        if has_vid:
            raw_z0 = torch.cat(
                [
                    s.target_video_latents.to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
                    for s in grp_samples
                ],
                dim=0,
            )
            if is_wam:
                # Adapt ground-truth video latents cleanly into WAM 6D space BEFORE interpolation
                first_obs = obs_list[0]
                embodiment = first_obs.get("embodiment", first_obs.get("embodiment_tag", "yam"))
                spec = policy.router.get_spec(embodiment)
                canvas_mode = adapter._infer_canvas_mode(first_obs, spec)
                z_0_wam, _ = adapter._adapt_video_to_wam(
                    raw_z0, spec=spec, canvas_mode=canvas_mode, device=device, dtype=torch.float32
                )
                eps_v = torch.randn_like(z_0_wam)
                sv_b = sigma_v.view(B, *([1] * (z_0_wam.ndim - 1)))
                z_noisy = (1.0 - sv_b) * z_0_wam + sv_b * eps_v
                target_v_video = eps_v - z_0_wam
            else:
                eps_v = torch.randn_like(raw_z0)
                sv_b = sigma_v.view(B, *([1] * (raw_z0.ndim - 1)))
                z_noisy = (1.0 - sv_b) * raw_z0 + sv_b * eps_v
                target_v_video = eps_v - raw_z0

            pred_v_action, pred_v_video = adapter.predict_joint_velocities_batched(
                obs_list=obs_list,
                a_k_batch=a_noisy,
                z_k_batch=z_noisy,
                sigma_action_batch=sigma_a,
                sigma_video_batch=sigma_v,
            )

            if pred_v_video.shape != target_v_video.shape:
                raise ValueError(
                    f"Self-imitation video target shape mismatch: pred {tuple(pred_v_video.shape)} "
                    f"!= target {tuple(target_v_video.shape)}. Refusing silent zero fallback."
                )

            act_mse = (pred_v_action - target_v_action).pow(2).flatten(start_dim=1).mean(dim=1)
            vid_mse = (pred_v_video - target_v_video).pow(2).flatten(start_dim=1).mean(dim=1)
            per_sample_action_losses.append(act_mse)
            per_sample_video_losses.append(vid_mse)
            video_valid_flags.append(torch.ones((B,), device=device, dtype=torch.float32))
            num_valid_video += B
        else:
            # Missing video targets: run DiT with pure-noise video input at sigma_v=1.0,
            # and explicitly mask L_video = 0.0 via video_mask (NEVER train WM on zeros!).
            if is_wam:
                first_obs = obs_list[0]
                embodiment = first_obs.get("embodiment", first_obs.get("embodiment_tag", "yam"))
                spec = policy.router.get_spec(embodiment)
                h_lat = max(policy.config.patch_spatial, 2)
                w_lat = max(policy.config.patch_spatial, 2)
                z_noise_slot = torch.randn(
                    (B, spec.num_cameras, 1, policy.config.vae_latent_channels, h_lat, w_lat),
                    device=device,
                    dtype=torch.float32,
                )
            else:
                z_noise_slot = torch.randn((B, 1), device=device, dtype=torch.float32)

            sigma_v_uncond = torch.ones((B,), device=device, dtype=torch.float32)
            pred_v_action, _ = adapter.predict_joint_velocities_batched(
                obs_list=obs_list,
                a_k_batch=a_noisy,
                z_k_batch=z_noise_slot,
                sigma_action_batch=sigma_a,
                sigma_video_batch=sigma_v_uncond,
            )
            act_mse = (pred_v_action - target_v_action).pow(2).flatten(start_dim=1).mean(dim=1)
            per_sample_action_losses.append(act_mse)
            per_sample_video_losses.append(torch.zeros((B,), device=device, dtype=torch.float32))
            video_valid_flags.append(torch.zeros((B,), device=device, dtype=torch.float32))

    all_act = torch.cat(per_sample_action_losses, dim=0)
    all_vid = torch.cat(per_sample_video_losses, dim=0)
    all_vmask = torch.cat(video_valid_flags, dim=0)

    l_action = all_act.mean()
    vmask_sum = all_vmask.sum()
    if float(vmask_sum.item()) > 0.0:
        l_video = (all_vid * all_vmask).sum() / vmask_sum
    else:
        l_video = torch.zeros((), device=device, dtype=torch.float32)

    total = float(lambda_v) * l_video + float(lambda_a) * l_action

    return SelfImitationLossOutput(
        total_loss=total,
        video_loss=l_video,
        action_loss=l_action,
        lambda_v=float(lambda_v),
        lambda_a=float(lambda_a),
        num_samples=len(samples),
        num_valid_video_samples=num_valid_video,
    )


class SelfImitationTrainer:
    """Trainer for GRPO-Induced Self-Imitation (App. F.1.1, Eq. 16).

    Distills successful rollouts `D_succ = {tau : R(tau) == 1}` collected by an online
    GRPO policy back into the **same SFT initialization checkpoint** via batched joint
    video-action Rectified-Flow fine-tuning.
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
        require_video_targets: bool = False,
        sft_init_state_dict: Optional[Dict[str, torch.Tensor]] = None,
        sft_checkpoint_path: Optional[Union[str, Path]] = None,
        snapshot_sft_init: bool = True,
        default_video_latent_shape: Optional[Tuple[int, ...]] = None,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        del default_video_latent_shape  # Deprecated legacy arg; never used to fabricate zeros
        self.device = torch.device(device)
        self.policy = sft_policy.to(self.device)
        self.lambda_v = float(lambda_v)
        self.lambda_a = float(lambda_a)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)

        # Store CPU copy of SFT initialization checkpoint so Self-Imitation restarts cleanly
        # from the exact same SFT initialization as GRPO (App. F.1.1 p. 86)
        self._sft_init_state: Optional[Dict[str, torch.Tensor]] = None
        if sft_checkpoint_path is not None:
            raw = torch.load(str(sft_checkpoint_path), map_location="cpu", weights_only=False)
            if isinstance(raw, dict) and "model_state_dict" in raw:
                raw = raw["model_state_dict"]
            self._sft_init_state = {k: v.detach().cpu().clone() for k, v in raw.items()}
            self.policy.load_state_dict(self._sft_init_state, strict=False)
        elif sft_init_state_dict is not None:
            self._sft_init_state = {k: v.detach().cpu().clone() for k, v in sft_init_state_dict.items()}
            self.policy.load_state_dict(self._sft_init_state, strict=False)
        elif snapshot_sft_init:
            self._sft_init_state = {
                k: v.detach().cpu().clone() for k, v in self.policy.state_dict().items()
            }

        self.trajectory_filter = SuccessTrajectoryFilter(
            success_return_threshold=1.0,
            top_k_fraction=top_k_fraction,
            require_video_targets=require_video_targets,
        )
        self.successful_buffer: List[SelfImitationSample] = []

        self.optimizer = torch.optim.AdamW(
            [p for p in self.policy.parameters() if p.requires_grad],
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

    def reset_to_sft_init(self) -> None:
        """Reload the exact SFT initialization checkpoint and reset AdamW moments (App. F.1.1)."""
        if self._sft_init_state is None:
            raise RuntimeError(
                "No SFT initialization snapshot recorded. Pass sft_init_state_dict, "
                "sft_checkpoint_path, or snapshot_sft_init=True at construction."
            )
        self.policy.load_state_dict(
            {k: v.to(device=self.device) for k, v in self._sft_init_state.items()},
            strict=False,
        )
        self.optimizer = torch.optim.AdamW(
            [p for p in self.policy.parameters() if p.requires_grad],
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

    def ingest_trajectories(
        self,
        trajectories: Sequence[GRPORolloutTrajectory],
    ) -> int:
        """Filter successful trajectories `R(tau) == 1` and append their chunks to `D_succ`."""
        new_samples = self.trajectory_filter.extract_samples(trajectories=trajectories)
        self.successful_buffer.extend(new_samples)
        return len(new_samples)

    def train_step(
        self,
        batch_size: int = 8,
        samples_override: Optional[Sequence[SelfImitationSample]] = None,
    ) -> Dict[str, float]:
        """Run one batched gradient step of Eq. (16) joint flow-matching on `D_succ`."""
        pool = list(samples_override) if samples_override is not None else self.successful_buffer
        if not pool:
            return {
                "total_loss": 0.0,
                "video_loss": 0.0,
                "action_loss": 0.0,
                "num_samples": 0.0,
                "num_valid_video_samples": 0.0,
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
            "num_valid_video_samples": float(loss_out.num_valid_video_samples),
            "buffer_size": float(len(self.successful_buffer)),
        }
