"""Direct RL with Coefficients-Preserving Sampling (CPS) & Context-Memory GRPO.

Implements Section 6.1, Appendix F.1.1, and Appendix F.2 of the GR00T 2 whitepaper:
- Eq. (10): Clean data & noise estimates from predicted flow velocity v_theta^(k).
- Eq. (11): Coefficients-Preserving Sampling (CPS) on the executed action horizon H_e
  with exact isotropic Gaussian transition log-probability.
- Eqs. (12)-(14): Persistent Context Memory Table m_g, leave-one-out historical
  mixing baseline b_{g,i}, length-normalized batch advantage rescaling A_hat_{g,i,t},
  and EMA context memory update.
- Eq. (15): Clipped transition-level surrogate objective evaluated selectively on
  joint video-action passes K_joint = {0, 2} under the 2v4a decoupled schedule with
  stop-gradient on carried latents sg(a_t^(k), z_t^(k)).
- AutoRL Discoveries (Sec. F.2):
  (a) L2 weight anchoring to pretrained weights theta_pretrained (replaces per-step KL).
  (b) Stage-aware dense credit assignment A_hat_{g,i,t} + lambda_stage * Delta_stage_t.
  (c) Scene + seed context grouping g = (task_id, scene_id, seed_bucket).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Hashable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn


# =============================================================================
# Eq. (10): Clean Data & Noise Estimates from Flow Velocity v_theta^(k)
# =============================================================================


def _broadcast_sigma(
    sigma: Union[float, torch.Tensor], ref_tensor: torch.Tensor
) -> torch.Tensor:
    """Broadcast scalar or 1D noise level sigma_k to match ref_tensor dimensions."""
    if not isinstance(sigma, torch.Tensor):
        return torch.tensor(sigma, dtype=ref_tensor.dtype, device=ref_tensor.device)
    s = sigma.to(dtype=ref_tensor.dtype, device=ref_tensor.device)
    while s.ndim < ref_tensor.ndim:
        s = s.unsqueeze(-1)
    return s


def compute_flow_data_and_noise_estimates(
    a_k: torch.Tensor,
    v_k: torch.Tensor,
    sigma_k: Union[float, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute clean action estimate and source noise estimate per Eq. (10).

    Under linear flow interpolation a_t^(k) = (1 - sigma_k) * a_data + sigma_k * eps
    with velocity target v = eps - a_data, at denoising step k with sigma_k in [0, 1]:
        a_hat_data,t^(k) = a_t^(k) - sigma_k * v_theta^(k)(o_t, a_t^(k), sigma_k)
        eps_hat_t^(k)    = a_t^(k) + (1 - sigma_k) * v_theta^(k)(o_t, a_t^(k), sigma_k)

    Args:
        a_k: Noisy action chunk at denoising step k, shape [..., H, D_action].
        v_k: Predicted flow velocity v_theta^(k), shape [..., H, D_action].
        sigma_k: Current noise level in [0, 1] (float or broadcastable Tensor).

    Returns:
        Tuple of (a_hat_data, eps_hat), each of shape [..., H, D_action].
    """
    s_k = _broadcast_sigma(sigma_k, a_k)
    a_hat_data = a_k - s_k * v_k
    eps_hat = a_k + (1.0 - s_k) * v_k
    return a_hat_data, eps_hat


# =============================================================================
# Eq. (11): Coefficients-Preserving Sampling (CPS) on Executed Horizon H_e
# =============================================================================


@dataclass
class CPSStepOutput:
    """Output of a single Coefficients-Preserving Sampling (CPS) transition step."""

    a_next: torch.Tensor  # Full action chunk at k+1, [..., H, D_action]
    a_next_exec: torch.Tensor  # Executed slice at k+1, [..., H_e, D_action]
    mu_next: torch.Tensor  # Mean transition across full horizon, [..., H, D_action]
    mu_next_exec: torch.Tensor  # Mean transition on executed slice, [..., H_e, D_action]
    std_k: torch.Tensor  # Clipped transition std s_k on executed slice
    log_prob_exec: torch.Tensor  # Summed isotropic Gaussian log-prob over H_e * D_action, [...]
    a_hat_data: torch.Tensor  # Clean data estimate from Eq. (10), [..., H, D_action]
    eps_hat: torch.Tensor  # Source noise estimate from Eq. (10), [..., H, D_action]


class CoefficientsPreservingSampler:
    """Coefficients-Preserving Sampler (CPS) for Flow-Matching Policies (Eq. 10 & 11).

    Applies trigonometric noise mixing on the executed action horizon H_e <= H so that
    total noise variance (sigma_{k+1}^2 * cos^2(eta*pi/2) + sigma_{k+1}^2 * sin^2(eta*pi/2))
    remains matched to the flow schedule while inducing a tractable isotropic Gaussian
    transition density for policy gradient optimization. Unexecuted tail steps H_e : H
    evolve deterministically with eta = 0.
    """

    def __init__(
        self,
        eta: float = 0.5,
        s_min: float = 1e-3,
        s_max: float = 0.5,
        executed_horizon: Optional[int] = None,
    ) -> None:
        if not (0.0 <= eta <= 1.0):
            raise ValueError(f"Exploration hyperparameter eta must be in [0, 1], got {eta}")
        if s_min <= 0.0 or s_min > s_max:
            raise ValueError(f"Invalid std bounds [s_min={s_min}, s_max={s_max}]")
        self.eta = float(eta)
        self.s_min = float(s_min)
        self.s_max = float(s_max)
        self.executed_horizon = executed_horizon

    def compute_mean_and_std(
        self,
        a_k: torch.Tensor,
        v_k: torch.Tensor,
        sigma_k: Union[float, torch.Tensor],
        sigma_next: Union[float, torch.Tensor],
        executed_horizon: Optional[int] = None,
        eta: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute CPS transition mean mu_{theta,t,k} and std s_k per Eqs. (10)-(11).

        Args:
            a_k: Current noisy action chunk [..., H, D_action].
            v_k: Predicted velocity [..., H, D_action].
            sigma_k: Current noise level sigma_k in [0, 1].
            sigma_next: Next noise level sigma_{k+1} in [0, 1].
            executed_horizon: Number of executed steps H_e <= H (defaults to self.executed_horizon or H).
            eta: Optional override for exploration noise eta in [0, 1].

        Returns:
            Tuple of (mu_full, mu_exec, s_k, a_hat_data, eps_hat).
        """
        H = a_k.shape[-2]
        H_e = executed_horizon if executed_horizon is not None else (self.executed_horizon or H)
        if not (1 <= H_e <= H):
            raise ValueError(f"executed_horizon H_e={H_e} must be in [1, H={H}]")

        eta_val = self.eta if eta is None else float(eta)
        angle = 0.5 * math.pi * eta_val
        cos_term = math.cos(angle)
        sin_term = math.sin(angle)

        a_hat_data, eps_hat = compute_flow_data_and_noise_estimates(a_k, v_k, sigma_k)
        s_next = _broadcast_sigma(sigma_next, a_k)

        # Executed slice [..., :H_e, D_action] uses stochastic CPS coefficient cos(eta * pi / 2)
        a_hat_exec = a_hat_data[..., :H_e, :]
        eps_hat_exec = eps_hat[..., :H_e, :]
        s_next_exec = s_next if s_next.ndim == 0 else s_next[..., :H_e, :]
        mu_exec = (1.0 - s_next_exec) * a_hat_exec + s_next_exec * cos_term * eps_hat_exec

        # Unexecuted tail [..., H_e:H, D_action] evolves deterministically (eta = 0 => cos = 1, sin = 0)
        if H_e < H:
            a_hat_tail = a_hat_data[..., H_e:, :]
            eps_hat_tail = eps_hat[..., H_e:, :]
            s_next_tail = s_next if s_next.ndim == 0 else s_next[..., H_e:, :]
            mu_tail = (1.0 - s_next_tail) * a_hat_tail + s_next_tail * eps_hat_tail
            mu_full = torch.cat([mu_exec, mu_tail], dim=-2)
        else:
            mu_full = mu_exec

        # Clipped standard deviation s_k = clip(sigma_{k+1} * sin(eta * pi / 2), s_min, s_max)
        raw_std = s_next_exec * sin_term
        s_k = torch.clamp(raw_std, min=self.s_min, max=self.s_max)
        return mu_full, mu_exec, s_k, a_hat_data, eps_hat

    def step(
        self,
        a_k: torch.Tensor,
        v_k: torch.Tensor,
        sigma_k: Union[float, torch.Tensor],
        sigma_next: Union[float, torch.Tensor],
        executed_horizon: Optional[int] = None,
        eta: Optional[float] = None,
        deterministic: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> CPSStepOutput:
        """Sample transition a_t^(k+1) and compute exact transition log-probability (Eq. 11)."""
        H = a_k.shape[-2]
        H_e = executed_horizon if executed_horizon is not None else (self.executed_horizon or H)

        mu_full, mu_exec, s_k, a_hat_data, eps_hat = self.compute_mean_and_std(
            a_k=a_k,
            v_k=v_k,
            sigma_k=sigma_k,
            sigma_next=sigma_next,
            executed_horizon=H_e,
            eta=0.0 if deterministic else eta,
        )

        if deterministic:
            a_next_exec = mu_exec
            a_next = mu_full
        else:
            xi = torch.randn(
                mu_exec.shape,
                dtype=mu_exec.dtype,
                device=mu_exec.device,
                generator=generator,
            )
            a_next_exec = mu_exec + s_k * xi
            if H_e < H:
                a_next = torch.cat([a_next_exec, mu_full[..., H_e:, :]], dim=-2)
            else:
                a_next = a_next_exec

        log_prob_exec = self.log_prob_from_mean_std(a_next_exec, mu_exec, s_k)
        return CPSStepOutput(
            a_next=a_next,
            a_next_exec=a_next_exec,
            mu_next=mu_full,
            mu_next_exec=mu_exec,
            std_k=s_k,
            log_prob_exec=log_prob_exec,
            a_hat_data=a_hat_data,
            eps_hat=eps_hat,
        )

    @staticmethod
    def log_prob_from_mean_std(
        a_next_exec: torch.Tensor,
        mu_exec: torch.Tensor,
        s_k: torch.Tensor,
    ) -> torch.Tensor:
        """Compute isotropic Gaussian log-probability summed over H_e * D_action."""
        var = s_k * s_k
        log_scale = torch.log(s_k)
        diff_sq = (a_next_exec - mu_exec).pow(2) / var
        element_log_prob = -0.5 * (diff_sq + 2.0 * log_scale + math.log(2.0 * math.pi))
        return element_log_prob.sum(dim=(-2, -1))

    def evaluate_transition_log_prob(
        self,
        a_k: torch.Tensor,
        a_next_exec: torch.Tensor,
        v_k: torch.Tensor,
        sigma_k: Union[float, torch.Tensor],
        sigma_next: Union[float, torch.Tensor],
        executed_horizon: Optional[int] = None,
        eta: Optional[float] = None,
    ) -> torch.Tensor:
        """Evaluate log pi_theta(a_{t,exec}^(k+1) | a_t^(k), o_t) for recorded rollout actions."""
        H_e = executed_horizon if executed_horizon is not None else a_next_exec.shape[-2]
        _, mu_exec, s_k, _, _ = self.compute_mean_and_std(
            a_k=a_k,
            v_k=v_k,
            sigma_k=sigma_k,
            sigma_next=sigma_next,
            executed_horizon=H_e,
            eta=eta,
        )
        return self.log_prob_from_mean_std(a_next_exec, mu_exec, s_k)


# =============================================================================
# Eqs. (12)-(14): Persistent Context Memory Table & Leave-One-Out Advantages
# =============================================================================


class SceneSeedContextGrouper:
    """AutoRL Discovery (Sec. F.2c): Context grouping by (task_id, scene_id, seed_bucket)."""

    def __init__(self, num_seed_buckets: int = 16) -> None:
        self.num_seed_buckets = max(1, int(num_seed_buckets))

    def make_group_key(
        self,
        task_id: str,
        scene_id: str,
        seed: Optional[int] = None,
    ) -> Tuple[str, str, int]:
        bucket = 0 if seed is None else (int(seed) % self.num_seed_buckets)
        return (str(task_id), str(scene_id), bucket)


@dataclass
class ContextGroupEntry:
    """Entry in the Persistent Context Memory Table for a single context group g."""

    m_g: float = 0.0
    visit_count: int = 0


class PersistentContextMemoryTable:
    """Persistent Context Memory Table m_g & Length-Normalized Advantage Estimator (Eqs. 12-14).

    - Eq. (12): Leave-one-out group baseline mixed with historical context estimate m_g:
        h_g = 0 on first visit to g, h_g = 2 on subsequent visits
        b_{g,i} = (h_g * m_g + sum_{j != i} R_{g,j}) / (h_g + N_g - 1)
        A_{g,i} = R_{g,i} - b_{g,i}
    - Eq. (13): Length-normalized batch advantage rescaling across all rollouts (g, i):
        A_hat_{g,i,t} = c * (A_{g,i} / T_{g,i}),
        where c = (sum_{g,i} T_{g,i}) / max(sum_{g,i} |A_{g,i}|, 1e-8)
      Plus optional stage-aware dense credit assignment (Sec. F.2b):
        A_hat_{g,i,t} <- A_hat_{g,i,t} + lambda_stage * Delta_stage_{g,i,t}
    - Eq. (14): Persistent context memory update after computing advantages:
        m_g <- alpha_EMA * mu_g + (1 - alpha_EMA) * m_g,
        where mu_g = (1 / N_g) sum_i R_{g,i} and alpha_EMA = 0.25.
    """

    def __init__(
        self,
        alpha_ema: float = 0.25,
        subsequent_h_g: float = 2.0,
        default_m_g: float = 0.0,
        lambda_stage: float = 0.0,
    ) -> None:
        self.alpha_ema = float(alpha_ema)
        self.subsequent_h_g = float(subsequent_h_g)
        self.default_m_g = float(default_m_g)
        self.lambda_stage = float(lambda_stage)
        self._table: Dict[Hashable, ContextGroupEntry] = {}

    def get_entry(self, group_key: Hashable) -> ContextGroupEntry:
        if group_key not in self._table:
            self._table[group_key] = ContextGroupEntry(m_g=self.default_m_g, visit_count=0)
        return self._table[group_key]

    def get_m_g(self, group_key: Hashable) -> float:
        return self.get_entry(group_key).m_g

    def get_h_g(self, group_key: Hashable) -> float:
        entry = self.get_entry(group_key)
        return 0.0 if entry.visit_count == 0 else self.subsequent_h_g

    def compute_group_raw_advantages(
        self,
        group_key: Hashable,
        returns: Union[Sequence[float], torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Eq. (12) baselines b_{g,i} and raw advantages A_{g,i} for one context group g.

        Does NOT mutate m_g yet (call update_group_memory or compute_batch_advantages).
        """
        if isinstance(returns, torch.Tensor):
            r_tensor = returns.detach().clone().to(dtype=torch.float32)
        else:
            r_tensor = torch.tensor(list(returns), dtype=torch.float32)

        N_g = r_tensor.numel()
        if N_g == 0:
            raise ValueError(f"Group {group_key} has empty returns list")

        entry = self.get_entry(group_key)
        m_g = entry.m_g
        h_g = 0.0 if entry.visit_count == 0 else self.subsequent_h_g
        denom = h_g + float(N_g) - 1.0

        total_r = r_tensor.sum()
        baselines = torch.empty_like(r_tensor)
        for i in range(N_g):
            sum_others = total_r - r_tensor[i]
            if abs(denom) < 1e-12:
                # Graceful fallback when h_g + N_g - 1 == 0 (first visit & N_g == 1)
                baselines[i] = m_g
            else:
                baselines[i] = (h_g * m_g + sum_others) / denom

        advantages = r_tensor - baselines
        return advantages, baselines

    def update_group_memory(
        self,
        group_key: Hashable,
        returns: Union[Sequence[float], torch.Tensor],
    ) -> float:
        """Update persistent context memory m_g per Eq. (14) after computing advantages."""
        if isinstance(returns, torch.Tensor):
            mu_g = float(returns.detach().to(dtype=torch.float32).mean().item())
        else:
            vals = list(returns)
            mu_g = float(sum(vals) / max(len(vals), 1))

        entry = self.get_entry(group_key)
        entry.m_g = self.alpha_ema * mu_g + (1.0 - self.alpha_ema) * entry.m_g
        entry.visit_count += 1
        return entry.m_g

    def compute_batch_advantages(
        self,
        group_keys: Sequence[Hashable],
        returns: Sequence[float],
        lengths: Sequence[int],
        stage_deltas: Optional[Sequence[Sequence[float]]] = None,
        update_memory: bool = True,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, float]:
        """Compute Eq. (12) raw advantages, Eq. (13) length-normalized step advantages, and Eq. (14) update.

        Args:
            group_keys: Context group identifier g for each rollout in the batch (length M).
            returns: Episode outcome returns R_{g,i} for each rollout (length M).
            lengths: Trajectory length T_{g,i} (in chunks/steps) for each rollout (length M).
            stage_deltas: Optional per-step stage progress deltas Delta_stage_{g,i,t} for each rollout.
            update_memory: Whether to apply Eq. (14) update to m_g after Eq. (12).

        Returns:
            Tuple of:
              - step_advantages: List of 1D tensors [T_{g,i}] containing A_hat_{g,i,t} for each rollout.
              - raw_advantages: 1D tensor [M] of episode-level A_{g,i}.
              - scale_c: Scalar normalization factor c from Eq. (13).
        """
        M = len(group_keys)
        if not (len(returns) == M and len(lengths) == M):
            raise ValueError("group_keys, returns, and lengths must have identical length M")

        # Group rollout indices by context key g
        group_to_indices: Dict[Hashable, List[int]] = {}
        for idx, g in enumerate(group_keys):
            group_to_indices.setdefault(g, []).append(idx)

        raw_advantages = torch.zeros(M, dtype=torch.float32)

        # Eq. (12) per group, followed by Eq. (14) memory update
        for g, indices in group_to_indices.items():
            g_returns = [float(returns[i]) for i in indices]
            g_adv, _ = self.compute_group_raw_advantages(g, g_returns)
            for local_i, global_i in enumerate(indices):
                raw_advantages[global_i] = g_adv[local_i]
            if update_memory:
                self.update_group_memory(g, g_returns)

        # Eq. (13): c = (sum_{g,i} T_{g,i}) / max(sum_{g,i} |A_{g,i}|, 1e-8)
        t_tensor = torch.tensor([max(int(t), 1) for t in lengths], dtype=torch.float32)
        sum_lengths = float(t_tensor.sum().item())
        sum_abs_adv = float(raw_advantages.abs().sum().item())
        scale_c = sum_lengths / max(sum_abs_adv, 1e-8)

        per_rollout_scaled = scale_c * (raw_advantages / t_tensor)

        step_advantages: List[torch.Tensor] = []
        for i in range(M):
            T_i = max(int(lengths[i]), 1)
            base_step_adv = torch.full((T_i,), float(per_rollout_scaled[i].item()), dtype=torch.float32)
            if stage_deltas is not None and stage_deltas[i] is not None and self.lambda_stage != 0.0:
                delta_t = torch.as_tensor(stage_deltas[i], dtype=torch.float32)
                if delta_t.numel() == T_i:
                    base_step_adv = base_step_adv + self.lambda_stage * delta_t
            step_advantages.append(base_step_adv)

        return step_advantages, raw_advantages, scale_c

    def state_dict(self) -> Dict[str, Any]:
        return {
            "alpha_ema": self.alpha_ema,
            "subsequent_h_g": self.subsequent_h_g,
            "default_m_g": self.default_m_g,
            "lambda_stage": self.lambda_stage,
            "entries": {
                k: {"m_g": v.m_g, "visit_count": v.visit_count}
                for k, v in self._table.items()
            },
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.alpha_ema = float(state.get("alpha_ema", self.alpha_ema))
        self.subsequent_h_g = float(state.get("subsequent_h_g", self.subsequent_h_g))
        self.default_m_g = float(state.get("default_m_g", self.default_m_g))
        self.lambda_stage = float(state.get("lambda_stage", self.lambda_stage))
        self._table.clear()
        for k, v in state.get("entries", {}).items():
            self._table[k] = ContextGroupEntry(
                m_g=float(v["m_g"]),
                visit_count=int(v["visit_count"]),
            )


# =============================================================================
# Eq. (15) & Sec. F.2: Clipped Surrogate on Joint Passes K_joint = {0, 2}
# =============================================================================


@dataclass
class JointPassTransition:
    """Recorded transition at a single joint denoising step k in K_joint = {0, 2}."""

    step_k: int  # Denoising pass index k (e.g., 0 or 2)
    sigma_k: float  # Current noise level sigma_k
    sigma_next: float  # Next noise level sigma_{k+1}
    a_k_detached: torch.Tensor  # sg(a_t^(k)), shape [1, H, D_action] or [H, D_action]
    z_k_detached: torch.Tensor  # sg(z_t^(k)), carried video latent at step k
    a_next_exec: torch.Tensor  # Sampled executed action a_{t,exec}^(k+1), [..., H_e, D_action]
    old_log_prob: torch.Tensor  # log pi_{theta_old}(a_{t,exec}^(k+1) | sg(a_t^(k)), sg(z_t^(k)), o_t)


@dataclass
class RolloutChunkStep:
    """One environment chunk step t within a rollout trajectory."""

    obs: Dict[str, Any]  # Observation dictionary o_t
    executed_action: torch.Tensor  # Clean executed action chunk [H_e, D_action]
    full_action: torch.Tensor  # Full denoised action chunk [H, D_action]
    predicted_video_latents: Optional[torch.Tensor] = None  # Final denoised future video latents
    target_video_latents: Optional[torch.Tensor] = None  # Observed future video latents from env
    joint_transitions: List[JointPassTransition] = field(default_factory=list)
    stage_delta: float = 0.0
    reward: float = 0.0


@dataclass
class GRPORolloutTrajectory:
    """Complete episode rollout trajectory tau collected under CPS sampling."""

    group_key: Hashable  # Context group g = (task_id, scene_id, seed_bucket)
    steps: List[RolloutChunkStep] = field(default_factory=list)
    episode_return: float = 0.0
    success: bool = False
    task_id: str = "default_task"
    scene_id: str = "scene_0"
    seed: int = 0

    @property
    def length(self) -> int:
        return len(self.steps)


def compute_l2_weight_anchor_loss(
    model: nn.Module,
    pretrained_params: Dict[str, torch.Tensor],
    beta_anchor: float = 1e-4,
) -> torch.Tensor:
    """Compute AutoRL L2 weight anchoring loss beta_anchor * ||theta - theta_pretrained||_2^2 (Sec. F.2a).

    Replaces per-step KL divergence against a reference policy, eliminating reference-model
    forward passes and halving memory/compute overhead during online RL.
    """
    device = next(model.parameters()).device
    if beta_anchor <= 0.0 or not pretrained_params:
        return torch.tensor(0.0, dtype=torch.float32, device=device)

    sq_norm = torch.tensor(0.0, dtype=torch.float32, device=device)
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name in pretrained_params:
            ref = pretrained_params[name].to(device=param.device, dtype=param.dtype)
            sq_norm = sq_norm + (param - ref).pow(2).sum()
    return beta_anchor * sq_norm


class JointVelocityPolicyAdapter(nn.Module):
    """Adapter that queries flow velocity v_theta^(k) on joint passes k in K_joint = {0, 2}.

    Supports both:
    1. `GR00T2WorldActionModel` from `groot2.models.wam` (using its backbone / encoders or
       `predict_velocity` / `forward_denoising_step` methods), and
    2. Any standalone `nn.Module` policy with signature:
       `policy(obs, a_k, z_k, sigma_k) -> (v_action, v_video)` or `policy(a_k, sigma_k, obs=..., z_k=...)`.
    """

    def __init__(self, policy: nn.Module) -> None:
        super().__init__()
        self.policy = policy

    def predict_joint_velocities(
        self,
        obs: Dict[str, Any],
        a_k: torch.Tensor,
        z_k: torch.Tensor,
        sigma_k: Union[float, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict (v_action, v_video) conditioned on o_t, a_t^(k), z_t^(k), and sigma_k."""
        if hasattr(self.policy, "predict_joint_velocities"):
            return self.policy.predict_joint_velocities(obs=obs, a_k=a_k, z_k=z_k, sigma_k=sigma_k)

        if hasattr(self.policy, "forward_joint_step"):
            return self.policy.forward_joint_step(obs=obs, a_k=a_k, z_k=z_k, sigma_k=sigma_k)

        # Check if policy is GR00T2WorldActionModel with dit & router & predict_velocity
        if hasattr(self.policy, "predict_velocity") and hasattr(self.policy, "router"):
            return self._call_groot2_wam(obs, a_k, z_k, sigma_k)

        # Fallback: standard callable policy(obs, a_k, z_k, sigma_k)
        out = self.policy(obs, a_k, z_k, sigma_k)
        if isinstance(out, tuple) and len(out) >= 2:
            return out[0], out[1]
        if isinstance(out, dict):
            return out["v_action"], out.get("v_video", torch.zeros_like(z_k))
        return out, torch.zeros_like(z_k)

    def _call_groot2_wam(
        self,
        obs: Dict[str, Any],
        a_k: torch.Tensor,
        z_k: torch.Tensor,
        sigma_k: Union[float, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bridge for GR00T2WorldActionModel when invoked directly during RL rollouts."""
        B = a_k.shape[0]
        device = a_k.device
        dtype = a_k.dtype

        embodiment = obs.get("embodiment", obs.get("embodiment_tag", "yam"))
        spec = self.policy.router.get_spec(embodiment)
        cams = spec.camera_names
        n_cam = len(cams)
        c_lat = self.policy.config.vae_latent_channels
        h_lat = self.policy.config.latent_height
        w_lat = self.policy.config.latent_width

        # Ensure history video latents [B, N_cam, T_lat, C_lat, H_lat, W_lat]
        hist_in = obs.get("history_video", obs.get("z_hist", None))
        if hist_in is None or hist_in.ndim != 6 or hist_in.shape[3] != c_lat:
            hist_latents = torch.zeros(
                (B, n_cam, 2, c_lat, h_lat, w_lat), device=device, dtype=dtype
            )
        else:
            hist_latents = hist_in.to(device=device, dtype=dtype)
        _, z_hist_tokens = self.policy._ensure_video_latents(hist_latents, camera_names=cams)

        # Ensure noisy future latents [B, N_cam, T_fut, C_lat, H_lat, W_lat]
        orig_z_shape = z_k.shape
        if z_k.ndim == 6 and z_k.shape[1] == n_cam and z_k.shape[3] == c_lat:
            z_fut_in = z_k
        else:
            z_fut_in = torch.zeros(
                (B, n_cam, 1, c_lat, h_lat, w_lat), device=device, dtype=dtype
            )

        proprio = obs.get("proprio_state", obs.get("state", None))
        if proprio is None or proprio.shape[-1] != spec.state_dim:
            proprio = torch.zeros((B, spec.state_dim), dtype=dtype, device=device)
        else:
            proprio = proprio.to(device=device, dtype=dtype)
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
        state_tokens = self.policy.router.encode_state(proprio, embodiment)

        instructions = obs.get("instruction", "perform manipulation task")
        h_text = self.policy.text_encoder(instructions, batch_size=B, device=device, dtype=dtype)

        # Match action dim if caller used a custom action_dim
        orig_a_dim = a_k.shape[-1]
        if orig_a_dim == spec.action_dim:
            a_in = a_k
        elif orig_a_dim < spec.action_dim:
            a_in = torch.nn.functional.pad(a_k, (0, spec.action_dim - orig_a_dim))
        else:
            a_in = a_k[..., : spec.action_dim]

        pred = self.policy.predict_velocity(
            z_hist_tokens=z_hist_tokens,
            noisy_future_latents=z_fut_in,
            h_text=h_text,
            sigma_video=sigma_k,
            embodiment_tag=embodiment,
            state_tokens=state_tokens,
            noisy_actions=a_in,
            sigma_action=sigma_k,
            mode="joint",
            camera_names=cams,
        )
        v_act = pred["v_action"][..., :orig_a_dim]
        v_vid = pred["v_video"]
        if v_vid.shape != orig_z_shape:
            # Pool across cameras [B, N_cam, T, C, H, W] -> [B, C, T, H, W] and interpolate to orig_z_shape
            pooled_vid = v_vid.mean(dim=1).permute(0, 2, 1, 3, 4)  # [B, C, T, H, W]
            if len(orig_z_shape) == 5:
                v_vid = torch.nn.functional.interpolate(
                    pooled_vid,
                    size=orig_z_shape[2:],
                    mode="trilinear",
                    align_corners=False,
                )
                if v_vid.shape[1] != orig_z_shape[1]:
                    v_vid = v_vid.mean(dim=1, keepdim=True).expand(orig_z_shape)
            else:
                v_vid = pooled_vid.mean() * torch.ones(orig_z_shape, device=device, dtype=dtype)
        return v_act, v_vid


def decoupled_2v4a_cps_rollout_step(
    adapter: JointVelocityPolicyAdapter,
    cps_sampler: CoefficientsPreservingSampler,
    obs: Dict[str, Any],
    action_shape: Tuple[int, int, int],
    video_latent_shape: Tuple[int, ...],
    executed_horizon: int,
    sigma_schedule: Sequence[float] = (1.0, 0.75, 0.5, 0.25, 0.0),
    joint_steps: Sequence[int] = (0, 2),
    deterministic: bool = False,
    device: Union[str, torch.device] = "cpu",
) -> RolloutChunkStep:
    """Execute one 4-step `2v4a` decoupled denoising chunk with CPS on K_joint = {0, 2}.

    - At k in K_joint = {0, 2}: runs a joint video-action pass, updates both z_t^(k+1) and
      a_t^(k+1), samples executed actions stochastically with CPS (Eq. 11), and records
      detached carried latents sg(a_t^(k)), sg(z_t^(k)) and old_log_prob for Eq. (15).
    - At k in {1, 3}: runs action-only pass (reusing cached video representation z_t^(k))
      and evolves action deterministically (eta = 0).
    """
    a_k = torch.randn(action_shape, dtype=torch.float32, device=device)
    z_k = torch.randn(video_latent_shape, dtype=torch.float32, device=device)

    joint_transitions: List[JointPassTransition] = []
    num_steps = len(sigma_schedule) - 1

    with torch.no_grad():
        for k in range(num_steps):
            sigma_k = float(sigma_schedule[k])
            sigma_next = float(sigma_schedule[k + 1])
            is_joint = k in joint_steps

            a_k_detached = a_k.detach().clone()
            z_k_detached = z_k.detach().clone()

            v_action, v_video = adapter.predict_joint_velocities(
                obs=obs,
                a_k=a_k_detached,
                z_k=z_k_detached,
                sigma_k=sigma_k,
            )

            if is_joint:
                # Stochastic CPS transition on executed horizon H_e for joint pass k in {0, 2}
                cps_out = cps_sampler.step(
                    a_k=a_k_detached,
                    v_k=v_action,
                    sigma_k=sigma_k,
                    sigma_next=sigma_next,
                    executed_horizon=executed_horizon,
                    deterministic=deterministic,
                )
                a_k = cps_out.a_next
                # Update video latents via deterministic Euler step to next joint noise level
                next_joint_sigma = float(sigma_schedule[min(k + 2, num_steps)])
                z_k = z_k_detached + (next_joint_sigma - sigma_k) * v_video

                joint_transitions.append(
                    JointPassTransition(
                        step_k=k,
                        sigma_k=sigma_k,
                        sigma_next=sigma_next,
                        a_k_detached=a_k_detached,
                        z_k_detached=z_k_detached,
                        a_next_exec=cps_out.a_next_exec.detach().clone(),
                        old_log_prob=cps_out.log_prob_exec.detach().clone(),
                    )
                )
            else:
                # Action-only pass (k in {1, 3}): deterministic transition (eta = 0)
                cps_out = cps_sampler.step(
                    a_k=a_k_detached,
                    v_k=v_action,
                    sigma_k=sigma_k,
                    sigma_next=sigma_next,
                    executed_horizon=executed_horizon,
                    eta=0.0,
                    deterministic=True,
                )
                a_k = cps_out.a_next

    full_action = a_k.squeeze(0) if a_k.shape[0] == 1 else a_k
    exec_action = full_action[..., :executed_horizon, :]
    return RolloutChunkStep(
        obs=obs,
        executed_action=exec_action.detach(),
        full_action=full_action.detach(),
        predicted_video_latents=z_k.detach(),
        joint_transitions=joint_transitions,
    )


@dataclass
class GRPOCPSLossOutput:
    """Detailed breakdown of the Eq. (15) GRPO-CPS loss computation."""

    total_loss: torch.Tensor
    surrogate_loss: torch.Tensor
    anchor_loss: torch.Tensor
    mean_ratio: float
    clip_fraction: float
    num_joint_transitions: int


def compute_grpo_cps_loss(
    adapter: JointVelocityPolicyAdapter,
    cps_sampler: CoefficientsPreservingSampler,
    trajectories: Sequence[GRPORolloutTrajectory],
    step_advantages: Sequence[torch.Tensor],
    eps_clip: float = 0.2,
    beta_anchor: float = 1e-4,
    pretrained_params: Optional[Dict[str, torch.Tensor]] = None,
    joint_steps: Sequence[int] = (0, 2),
) -> GRPOCPSLossOutput:
    """Compute Eq. (15) Clipped Transition-Level Surrogate Objective on K_joint = {0, 2}.

    Evaluates:
        r_{g,i,t,k}(theta) = exp(
            log pi_theta(a_{g,i,t,exec}^(k+1) | sg(a_{g,i,t}^(k)), sg(z_{g,i,t}^(k)), o_{g,i,t})
            - log pi_{theta_old}(...)
        )
        L_GRPO(theta) = - E [ min(r * A_hat, clip(r, 1 - eps_clip, 1 + eps_clip) * A_hat) ]
                        + beta_anchor * ||theta - theta_pretrained||_2^2
    """
    device = next(adapter.parameters()).device
    surrogate_terms: List[torch.Tensor] = []
    ratios_logged: List[float] = []
    clipped_flags: List[float] = []

    for traj, adv_t in zip(trajectories, step_advantages):
        for t_idx, chunk_step in enumerate(traj.steps):
            a_hat_val = adv_t[t_idx].to(device=device, dtype=torch.float32)
            for trans in chunk_step.joint_transitions:
                if trans.step_k not in joint_steps:
                    continue
                # Stop-gradient sg(a_t^(k)) and sg(z_t^(k)) enforced via detach()
                a_k_sg = trans.a_k_detached.detach().to(device=device)
                z_k_sg = trans.z_k_detached.detach().to(device=device)
                a_next_exec = trans.a_next_exec.detach().to(device=device)
                old_log_p = trans.old_log_prob.detach().to(device=device)

                v_action, _ = adapter.predict_joint_velocities(
                    obs=chunk_step.obs,
                    a_k=a_k_sg,
                    z_k=z_k_sg,
                    sigma_k=trans.sigma_k,
                )

                new_log_p = cps_sampler.evaluate_transition_log_prob(
                    a_k=a_k_sg,
                    a_next_exec=a_next_exec,
                    v_k=v_action,
                    sigma_k=trans.sigma_k,
                    sigma_next=trans.sigma_next,
                    executed_horizon=a_next_exec.shape[-2],
                )

                log_ratio = torch.clamp(new_log_p - old_log_p, min=-20.0, max=20.0)
                ratio = torch.exp(log_ratio)
                clipped_ratio = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip)

                surr1 = ratio * a_hat_val
                surr2 = clipped_ratio * a_hat_val
                surr = torch.minimum(surr1, surr2)
                surrogate_terms.append(surr.mean())

                with torch.no_grad():
                    r_val = float(ratio.mean().item())
                    ratios_logged.append(r_val)
                    clipped_flags.append(1.0 if abs(r_val - 1.0) > eps_clip else 0.0)

    if surrogate_terms:
        surrogate_loss = -torch.stack(surrogate_terms).mean()
    else:
        surrogate_loss = torch.tensor(0.0, dtype=torch.float32, device=device, requires_grad=True)

    anchor_loss = compute_l2_weight_anchor_loss(
        model=adapter.policy,
        pretrained_params=pretrained_params or {},
        beta_anchor=beta_anchor,
    )
    total_loss = surrogate_loss + anchor_loss

    mean_ratio = sum(ratios_logged) / max(len(ratios_logged), 1)
    clip_frac = sum(clipped_flags) / max(len(clipped_flags), 1)

    return GRPOCPSLossOutput(
        total_loss=total_loss,
        surrogate_loss=surrogate_loss,
        anchor_loss=anchor_loss,
        mean_ratio=mean_ratio,
        clip_fraction=clip_frac,
        num_joint_transitions=len(surrogate_terms),
    )


class GRPOCPSTrainer:
    """End-to-End Trainer for Direct RL with CPS & Context-Memory GRPO (Eqs. 10-15, Sec. F.2).

    Coordinates:
    - Rollout collection under the 2v4a decoupled schedule with CPS exploration on H_e.
    - Persistent Context Memory Table m_g advantage calculation (Eqs. 12-14).
    - Clipped surrogate optimization on joint passes K_joint = {0, 2} + L2 weight anchoring (Eq. 15).
    """

    def __init__(
        self,
        policy: nn.Module,
        action_horizon: int = 16,
        executed_horizon: int = 8,
        action_dim: int = 8,
        video_latent_shape: Tuple[int, ...] = (1, 16, 2, 6, 8),
        eta: float = 0.5,
        s_min: float = 1e-3,
        s_max: float = 0.5,
        alpha_ema: float = 0.25,
        eps_clip: float = 0.2,
        beta_anchor: float = 1e-4,
        lambda_stage: float = 0.1,
        lr: float = 1e-4,
        max_grad_norm: float = 1.0,
        sigma_schedule: Sequence[float] = (1.0, 0.75, 0.5, 0.25, 0.0),
        joint_steps: Sequence[int] = (0, 2),
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.policy = policy.to(self.device)
        self.adapter = JointVelocityPolicyAdapter(self.policy)
        self.action_horizon = int(action_horizon)
        self.executed_horizon = int(executed_horizon)
        self.action_dim = int(action_dim)
        self.video_latent_shape = tuple(video_latent_shape)
        self.eps_clip = float(eps_clip)
        self.beta_anchor = float(beta_anchor)
        self.max_grad_norm = float(max_grad_norm)
        self.sigma_schedule = tuple(float(s) for s in sigma_schedule)
        self.joint_steps = tuple(int(k) for k in joint_steps)

        self.cps_sampler = CoefficientsPreservingSampler(
            eta=eta,
            s_min=s_min,
            s_max=s_max,
            executed_horizon=self.executed_horizon,
        )
        self.context_memory = PersistentContextMemoryTable(
            alpha_ema=alpha_ema,
            subsequent_h_g=2.0,
            default_m_g=0.0,
            lambda_stage=lambda_stage,
        )
        self.context_grouper = SceneSeedContextGrouper()

        # Snapshot frozen pretrained parameters theta_pretrained for L2 weight anchoring (Sec. F.2a)
        self.pretrained_params: Dict[str, torch.Tensor] = {
            name: param.detach().clone()
            for name, param in self.policy.named_parameters()
            if param.requires_grad
        }

        self.optimizer = torch.optim.AdamW(
            [p for p in self.policy.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=0.0,
        )

    def collect_episode(
        self,
        env: Any,
        task_id: str = "default_task",
        scene_id: str = "scene_0",
        seed: int = 0,
        max_chunks: int = 5,
        deterministic: bool = False,
    ) -> GRPORolloutTrajectory:
        """Roll out one episode in `env` (e.g., DreamDojoEnv) using 2v4a CPS sampling."""
        obs = env.reset(seed=seed, task_id=task_id, scene_id=scene_id)
        if isinstance(obs, tuple) and len(obs) == 2:
            obs = obs[0]

        group_key = self.context_grouper.make_group_key(task_id=task_id, scene_id=scene_id, seed=seed)
        traj = GRPORolloutTrajectory(
            group_key=group_key,
            task_id=task_id,
            scene_id=scene_id,
            seed=seed,
        )

        total_reward = 0.0
        for _ in range(max_chunks):
            chunk_step = decoupled_2v4a_cps_rollout_step(
                adapter=self.adapter,
                cps_sampler=self.cps_sampler,
                obs=obs,
                action_shape=(1, self.action_horizon, self.action_dim),
                video_latent_shape=self.video_latent_shape,
                executed_horizon=self.executed_horizon,
                sigma_schedule=self.sigma_schedule,
                joint_steps=self.joint_steps,
                deterministic=deterministic,
                device=self.device,
            )
            step_out = env.step(chunk_step.executed_action.detach().cpu().numpy())
            if len(step_out) == 5:
                next_obs, reward, terminated, truncated, info = step_out
                done = bool(terminated or truncated)
            else:
                next_obs, reward, done, info = step_out

            chunk_step.reward = float(reward)
            chunk_step.stage_delta = float(info.get("stage_delta", 0.0))
            if "future_latents" in info and isinstance(info["future_latents"], torch.Tensor):
                chunk_step.target_video_latents = info["future_latents"].detach()

            traj.steps.append(chunk_step)
            total_reward = max(total_reward, float(reward))
            obs = next_obs
            if done:
                break

        traj.episode_return = float(total_reward)
        traj.success = bool(traj.episode_return >= 1.0 - 1e-5)
        return traj

    def update_from_trajectories(
        self,
        trajectories: Sequence[GRPORolloutTrajectory],
        ppo_epochs: int = 2,
    ) -> Dict[str, Any]:
        """Compute Eqs. (12)-(14) advantages and optimize Eq. (15) clipped surrogate for `ppo_epochs`."""
        if not trajectories:
            raise ValueError("Cannot update GRPOCPSTrainer with empty trajectories list")

        group_keys = [t.group_key for t in trajectories]
        returns = [t.episode_return for t in trajectories]
        lengths = [max(t.length, 1) for t in trajectories]
        stage_deltas = [[s.stage_delta for s in t.steps] for t in trajectories]

        step_advantages, raw_advantages, scale_c = self.context_memory.compute_batch_advantages(
            group_keys=group_keys,
            returns=returns,
            lengths=lengths,
            stage_deltas=stage_deltas,
            update_memory=True,
        )

        last_out: Optional[GRPOCPSLossOutput] = None
        for _ in range(max(1, int(ppo_epochs))):
            self.optimizer.zero_grad()
            loss_out = compute_grpo_cps_loss(
                adapter=self.adapter,
                cps_sampler=self.cps_sampler,
                trajectories=trajectories,
                step_advantages=step_advantages,
                eps_clip=self.eps_clip,
                beta_anchor=self.beta_anchor,
                pretrained_params=self.pretrained_params,
                joint_steps=self.joint_steps,
            )
            loss_out.total_loss.backward()
            if self.max_grad_norm > 0.0:
                nn.utils.clip_grad_norm_(
                    [p for p in self.policy.parameters() if p.requires_grad],
                    self.max_grad_norm,
                )
            self.optimizer.step()
            last_out = loss_out

        assert last_out is not None
        return {
            "total_loss": float(last_out.total_loss.item()),
            "surrogate_loss": float(last_out.surrogate_loss.item()),
            "anchor_loss": float(last_out.anchor_loss.item()),
            "mean_ratio": last_out.mean_ratio,
            "clip_fraction": last_out.clip_fraction,
            "num_joint_transitions": last_out.num_joint_transitions,
            "advantage_scale_c": scale_c,
            "mean_return": float(sum(returns) / len(returns)),
            "raw_advantages": raw_advantages.detach().cpu(),
            "step_advantages": [s.detach().cpu() for s in step_advantages],
        }
