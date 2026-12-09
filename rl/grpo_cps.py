"""Direct RL with Coefficients-Preserving Sampling (CPS), Flow-SDE & Context-Memory GRPO.

Implements Section 3.3, Section 4.1, Section 4.5.3, and Appendix F.1.1, F.2, F.5 of the GR00T 2 whitepaper:
- Eq. (10): Clean data & noise estimates from predicted flow velocity `v_theta^(k)`.
- Eq. (11): Coefficients-Preserving Sampling (CPS) strictly on active executed coordinates `exec`
  (first `H_e` rows, non-padded dims) with exact deterministic Euler (`s_k = 0.0`) when
  `deterministic=True` (`eta = 0`) or `sigma_next == 0`, and exact isotropic Gaussian log-density.
- `FlowSDESampler` (App. F.5, Liu et al., 2025): Reverse Flow-SDE stochastic sampler for
  DreamDojo neural-simulation RL alongside CPS for physical-robot RL.
- Eqs. (12)-(14): Persistent Context Memory Table `m_g` (`h_g=0` first visit, `h_g=2` subsequent),
  leave-one-out historical mixing baseline `b_{g,i}`, length-normalized batch advantage rescaling
  `A_hat_{g,i,t}`, post-advantage EMA update (`alpha_EMA=0.25`), and rollout allocation helper.
- Eq. (15): Clipped transition-level surrogate objective on `K_joint = {0, 2}` under TRUE K/V-cached
  `2v4a` decoupled rollout (`k=0,2` joint passes; `k=1,3` action-only cached passes with ZERO video
  compute!), alternating joint pass selection (`k=0` vs `k=2` per minibatch), stop-grad carried
  latents, no ratio chaining, batched transition replay, and CPU-resident L2 weight anchoring.
- Consistent-Replay Safeguards (App. F.5 p. 95): `verify_consistent_replay` (disables dropout,
  preserves FP32 RoPE precision, verifies rollout vs replay log-prob parity `< 1e-4` before the
  first optimizer step) + early-success chunk masking (`compute_early_success_mask`).
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Hashable, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from groot2.configs.model_config import DEFAULT_EMBODIMENT_SPECS, EmbodimentSpec, EmbodimentTag
from groot2.rl.dreamdojo_env import DreamDojoEmbodimentAdapter, MultiViewCanvasTiler


# =============================================================================
# Eq. (10): Clean Data & Noise Estimates from Flow Velocity v_theta^(k)
# =============================================================================


def _broadcast_sigma(
    sigma: Union[float, torch.Tensor], ref_tensor: torch.Tensor
) -> torch.Tensor:
    """Broadcast scalar or 1D noise level `sigma_k` to match `ref_tensor` dimensions."""
    if not isinstance(sigma, torch.Tensor):
        return torch.tensor(float(sigma), dtype=ref_tensor.dtype, device=ref_tensor.device)
    s = sigma.to(dtype=ref_tensor.dtype, device=ref_tensor.device)
    while s.ndim < ref_tensor.ndim:
        s = s.unsqueeze(-1)
    return s


def _slice_sigma_horizon(
    s: torch.Tensor, start: Optional[int], end: Optional[int]
) -> torch.Tensor:
    """Slice sigma along the horizon axis (-2) only if it is non-singleton along that axis."""
    if s.ndim < 2 or s.shape[-2] == 1:
        return s
    return s[..., start:end, :]


def compute_flow_data_and_noise_estimates(
    a_k: torch.Tensor,
    v_k: torch.Tensor,
    sigma_k: Union[float, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute clean action estimate and source noise estimate per Eq. (10).

    Under linear flow interpolation `a_t^(k) = (1 - sigma_k) * a_data + sigma_k * eps`
    with velocity target `v = eps - a_data`:
        `a_hat_data,t^(k) = a_t^(k) - sigma_k * v_theta^(k)`
        `eps_hat_t^(k)    = a_t^(k) + (1 - sigma_k) * v_theta^(k)`
    """
    s_k = _broadcast_sigma(sigma_k, a_k)
    a_hat_data = a_k - s_k * v_k
    eps_hat = a_k + (1.0 - s_k) * v_k
    return a_hat_data, eps_hat


# =============================================================================
# Eq. (11): Coefficients-Preserving Sampling (CPS) & Flow-SDE Sampler (App. F.5)
# =============================================================================


@dataclass
class CPSStepOutput:
    """Output of a single stochastic denoising transition step (CPS or Flow-SDE)."""

    a_next: torch.Tensor  # Full action chunk at k+1, [..., H, D_action]
    a_next_exec: torch.Tensor  # Executed slice at k+1, [..., H_e, D_action]
    mu_next: torch.Tensor  # Mean transition across full horizon, [..., H, D_action]
    mu_next_exec: torch.Tensor  # Mean transition on executed slice, [..., H_e, D_action]
    std_k: torch.Tensor  # Transition std s_k (0.0 on deterministic or sigma_next==0 steps!)
    log_prob_exec: torch.Tensor  # Summed isotropic Gaussian log-prob over active exec coords, [...]
    a_hat_data: torch.Tensor  # Clean data estimate from Eq. (10), [..., H, D_action]
    eps_hat: torch.Tensor  # Source noise estimate from Eq. (10), [..., H, D_action]


def _normalize_active_action_mask(
    active_action_mask: Optional[torch.Tensor],
    ref_exec: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Broadcast optional active (non-padded) coordinate mask to `ref_exec` shape `[..., H_e, D]`."""
    if active_action_mask is None:
        return None
    m = active_action_mask.to(device=ref_exec.device, dtype=ref_exec.dtype)
    if m.ndim == 1:
        # [D] -> broadcast to [..., H_e, D]
        while m.ndim < ref_exec.ndim:
            m = m.unsqueeze(0)
        return m.expand_as(ref_exec)
    if m.ndim == 2 and ref_exec.ndim == 3:
        # Either [H, D] or [B, D]
        if m.shape[0] >= ref_exec.shape[1] and m.shape[1] == ref_exec.shape[2]:
            return m[: ref_exec.shape[1], :].unsqueeze(0).expand_as(ref_exec)
        if m.shape[0] == ref_exec.shape[0] and m.shape[1] == ref_exec.shape[2]:
            return m.unsqueeze(1).expand_as(ref_exec)
    if m.ndim == ref_exec.ndim:
        if m.shape[-2] > ref_exec.shape[-2]:
            m = m[..., : ref_exec.shape[-2], :]
        return m.expand_as(ref_exec)
    raise ValueError(
        f"Cannot broadcast active_action_mask of shape {tuple(active_action_mask.shape)} "
        f"to executed slice {tuple(ref_exec.shape)}"
    )


class CoefficientsPreservingSampler:
    """Coefficients-Preserving Sampler (CPS) for Flow-Matching Policies (Eqs. 10-11, App. F.1.1).

    Applies trigonometric noise mixing STRICTLY on active executed action coordinates (`exec`:
    first `H_e` rows and non-padded action dims):
        `mu_{theta,t,k} = (1 - sigma_{k+1}) * a_hat_data + sigma_{k+1} * cos(eta * pi / 2) * eps_hat`
        `s_k            = clip(sigma_{k+1} * sin(eta * pi / 2), s_min, s_max)`  (when stochastic)
        `s_k            = 0.0`  (when `deterministic=True`, `eta=0`, or `sigma_{k+1} == 0`)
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
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact Eq. (11) CPS transition mean `mu_{theta,t,k}` and std `s_k`.

        Returns `s_k = 0.0` whenever `deterministic=True`, `eta == 0`, or `sigma_next == 0`
        (exact deterministic Euler update, NEVER clamped up to `s_min`!).
        """
        H = a_k.shape[-2]
        H_e = executed_horizon if executed_horizon is not None else (self.executed_horizon or H)
        if not (1 <= H_e <= H):
            raise ValueError(f"executed_horizon H_e={H_e} must be in [1, H={H}]")

        eta_val = 0.0 if deterministic else (self.eta if eta is None else float(eta))
        is_det = bool(deterministic or eta_val <= 0.0)

        angle = 0.0 if is_det else (0.5 * math.pi * eta_val)
        cos_term = 1.0 if is_det else math.cos(angle)
        sin_term = 0.0 if is_det else math.sin(angle)

        a_hat_data, eps_hat = compute_flow_data_and_noise_estimates(a_k, v_k, sigma_k)
        s_next = _broadcast_sigma(sigma_next, a_k)

        a_hat_exec = a_hat_data[..., :H_e, :]
        eps_hat_exec = eps_hat[..., :H_e, :]
        s_next_exec = _slice_sigma_horizon(s_next, None, H_e)

        # Eq. (11) mean (reduces cleanly to exact Euler step when cos_term=1 or s_next=0)
        mu_exec = (1.0 - s_next_exec) * a_hat_exec + s_next_exec * cos_term * eps_hat_exec

        # Unexecuted tail [H_e:H] ALWAYS evolves deterministically (eta = 0 => cos = 1, sin = 0)
        if H_e < H:
            a_hat_tail = a_hat_data[..., H_e:, :]
            eps_hat_tail = eps_hat[..., H_e:, :]
            s_next_tail = _slice_sigma_horizon(s_next, H_e, None)
            mu_tail = (1.0 - s_next_tail) * a_hat_tail + s_next_tail * eps_hat_tail
            mu_full = torch.cat([mu_exec, mu_tail], dim=-2)
        else:
            mu_full = mu_exec

        # Exact std: 0.0 for deterministic / terminal sigma_next == 0; clipped [s_min, s_max] otherwise
        raw_std = s_next_exec * sin_term
        if is_det:
            s_k = torch.zeros_like(raw_std)
        else:
            is_zero_next = s_next_exec <= 1e-12
            clipped_std = torch.clamp(raw_std, min=self.s_min, max=self.s_max)
            s_k = torch.where(is_zero_next, torch.zeros_like(raw_std), clipped_std)

        return mu_full, mu_exec, s_k, a_hat_data, eps_hat

    @staticmethod
    def log_prob_from_mean_std(
        a_next_exec: torch.Tensor,
        mu_exec: torch.Tensor,
        s_k: torch.Tensor,
        active_action_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute isotropic Gaussian log-prob strictly over stochastic steps (`s_k > 0`) & active `exec` coords."""
        stoch_mask = s_k > 0.0
        safe_s = torch.where(stoch_mask, s_k, torch.ones_like(s_k))
        var = safe_s * safe_s
        log_scale = torch.log(safe_s)
        diff_sq = (a_next_exec - mu_exec).pow(2) / var
        element_log_prob = -0.5 * (diff_sq + 2.0 * log_scale + math.log(2.0 * math.pi))
        element_log_prob = element_log_prob * stoch_mask.to(dtype=element_log_prob.dtype)

        act_mask = _normalize_active_action_mask(active_action_mask, mu_exec)
        if act_mask is not None:
            element_log_prob = element_log_prob * act_mask
        return element_log_prob.sum(dim=(-2, -1))

    def step(
        self,
        a_k: torch.Tensor,
        v_k: torch.Tensor,
        sigma_k: Union[float, torch.Tensor],
        sigma_next: Union[float, torch.Tensor],
        executed_horizon: Optional[int] = None,
        eta: Optional[float] = None,
        deterministic: bool = False,
        active_action_mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> CPSStepOutput:
        """Sample transition `a_t^(k+1)` and compute exact Gaussian transition log-prob (Eq. 11)."""
        H = a_k.shape[-2]
        H_e = executed_horizon if executed_horizon is not None else (self.executed_horizon or H)

        mu_full, mu_exec, s_k, a_hat_data, eps_hat = self.compute_mean_and_std(
            a_k=a_k,
            v_k=v_k,
            sigma_k=sigma_k,
            sigma_next=sigma_next,
            executed_horizon=H_e,
            eta=eta,
            deterministic=deterministic,
        )

        act_mask = _normalize_active_action_mask(active_action_mask, mu_exec)
        if deterministic or not bool((s_k > 0.0).any().item()):
            a_next_exec = mu_exec
            a_next = mu_full
        else:
            xi = torch.randn(
                mu_exec.shape,
                dtype=mu_exec.dtype,
                device=mu_exec.device,
                generator=generator,
            )
            noise = s_k * xi
            if act_mask is not None:
                noise = noise * act_mask
            a_next_exec = mu_exec + noise
            if H_e < H:
                a_next = torch.cat([a_next_exec, mu_full[..., H_e:, :]], dim=-2)
            else:
                a_next = a_next_exec

        log_prob_exec = self.log_prob_from_mean_std(
            a_next_exec, mu_exec, s_k, active_action_mask=active_action_mask
        )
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

    def evaluate_transition_log_prob(
        self,
        a_k: torch.Tensor,
        a_next_exec: torch.Tensor,
        v_k: torch.Tensor,
        sigma_k: Union[float, torch.Tensor],
        sigma_next: Union[float, torch.Tensor],
        executed_horizon: Optional[int] = None,
        eta: Optional[float] = None,
        active_action_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Evaluate `log pi_theta(a_{t,exec}^(k+1) | a_t^(k), o_t)` for recorded rollout actions."""
        H_e = executed_horizon if executed_horizon is not None else a_next_exec.shape[-2]
        _, mu_exec, s_k, _, _ = self.compute_mean_and_std(
            a_k=a_k,
            v_k=v_k,
            sigma_k=sigma_k,
            sigma_next=sigma_next,
            executed_horizon=H_e,
            eta=eta,
            deterministic=False,
        )
        return self.log_prob_from_mean_std(
            a_next_exec, mu_exec, s_k, active_action_mask=active_action_mask
        )


class FlowSDESampler:
    """Flow-SDE Stochastic Sampler for DreamDojo Neural-Sim RL (App. F.5, Liu et al., 2025).

    Discretizes the reverse-time Rectified Flow SDE (`x_t = (1-sigma)*x0 + sigma*eps`,
    `v = eps - x0`, score `nabla log p_t(x_t) = -eps_hat / sigma_t`) on active executed
    coordinates `exec` while keeping unexecuted rows `[H_e:H]` and video denoising 100%
    deterministic:
        `g_k = noise_level * sqrt(sigma_k / max(1 - sigma_k, sigma_eps))`
        `s_k = clip(g_k * sqrt(dt), s_min, s_max)`  (0.0 when `deterministic` or `sigma_next == 0`)
        `mu_{k+1} = a_k - dt * v_k - (0.5 * s_k^2 / max(sigma_k, sigma_eps)) * eps_hat`
        `a_{k+1,exec} = mu_{k+1,exec} + s_k * xi`,  `xi ~ N(0, I)`
    """

    def __init__(
        self,
        noise_level: float = 0.7,
        s_min: float = 1e-3,
        s_max: float = 0.5,
        sigma_eps: float = 1e-2,
        executed_horizon: Optional[int] = None,
    ) -> None:
        if noise_level < 0.0:
            raise ValueError(f"noise_level must be >= 0, got {noise_level}")
        if s_min <= 0.0 or s_min > s_max:
            raise ValueError(f"Invalid std bounds [s_min={s_min}, s_max={s_max}]")
        self.noise_level = float(noise_level)
        self.s_min = float(s_min)
        self.s_max = float(s_max)
        self.sigma_eps = float(sigma_eps)
        self.executed_horizon = executed_horizon

    def compute_mean_and_std(
        self,
        a_k: torch.Tensor,
        v_k: torch.Tensor,
        sigma_k: Union[float, torch.Tensor],
        sigma_next: Union[float, torch.Tensor],
        executed_horizon: Optional[int] = None,
        noise_level: Optional[float] = None,
        deterministic: bool = False,
        eta: Optional[float] = None,  # Accepted for drop-in parity with CPS caller sites
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        H = a_k.shape[-2]
        H_e = executed_horizon if executed_horizon is not None else (self.executed_horizon or H)
        if not (1 <= H_e <= H):
            raise ValueError(f"executed_horizon H_e={H_e} must be in [1, H={H}]")

        nl = 0.0 if deterministic else (
            self.noise_level if noise_level is None else float(noise_level)
        )
        if eta is not None and float(eta) <= 0.0:
            nl = 0.0
        is_det = bool(deterministic or nl <= 0.0)

        a_hat_data, eps_hat = compute_flow_data_and_noise_estimates(a_k, v_k, sigma_k)
        s_curr = _broadcast_sigma(sigma_k, a_k)
        s_next = _broadcast_sigma(sigma_next, a_k)
        dt = torch.clamp(s_curr - s_next, min=0.0)

        s_curr_exec = _slice_sigma_horizon(s_curr, None, H_e)
        s_next_exec = _slice_sigma_horizon(s_next, None, H_e)
        dt_exec = _slice_sigma_horizon(dt, None, H_e)
        a_k_exec = a_k[..., :H_e, :]
        v_k_exec = v_k[..., :H_e, :]
        eps_hat_exec = eps_hat[..., :H_e, :]

        if is_det:
            s_k = torch.zeros_like(s_next_exec)
        else:
            denom = torch.clamp(1.0 - s_curr_exec, min=self.sigma_eps)
            g_k = nl * torch.sqrt(torch.clamp(s_curr_exec, min=0.0) / denom)
            raw_std = g_k * torch.sqrt(dt_exec)
            is_zero = (s_next_exec <= 1e-12) | (dt_exec <= 1e-12)
            s_k = torch.where(
                is_zero,
                torch.zeros_like(raw_std),
                torch.clamp(raw_std, min=self.s_min, max=self.s_max),
            )

        # Fokker-Planck exact reverse Flow-SDE drift with score = -eps_hat / sigma_k
        score_drift_scale = 0.5 * (s_k * s_k) / torch.clamp(s_curr_exec, min=self.sigma_eps)
        mu_exec = a_k_exec - dt_exec * v_k_exec - score_drift_scale * eps_hat_exec

        if H_e < H:
            dt_tail = _slice_sigma_horizon(dt, H_e, None)
            mu_tail = a_k[..., H_e:, :] - dt_tail * v_k[..., H_e:, :]
            mu_full = torch.cat([mu_exec, mu_tail], dim=-2)
        else:
            mu_full = mu_exec

        return mu_full, mu_exec, s_k, a_hat_data, eps_hat

    @staticmethod
    def log_prob_from_mean_std(
        a_next_exec: torch.Tensor,
        mu_exec: torch.Tensor,
        s_k: torch.Tensor,
        active_action_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return CoefficientsPreservingSampler.log_prob_from_mean_std(
            a_next_exec=a_next_exec,
            mu_exec=mu_exec,
            s_k=s_k,
            active_action_mask=active_action_mask,
        )

    def step(
        self,
        a_k: torch.Tensor,
        v_k: torch.Tensor,
        sigma_k: Union[float, torch.Tensor],
        sigma_next: Union[float, torch.Tensor],
        executed_horizon: Optional[int] = None,
        noise_level: Optional[float] = None,
        eta: Optional[float] = None,
        deterministic: bool = False,
        active_action_mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> CPSStepOutput:
        H = a_k.shape[-2]
        H_e = executed_horizon if executed_horizon is not None else (self.executed_horizon or H)

        mu_full, mu_exec, s_k, a_hat_data, eps_hat = self.compute_mean_and_std(
            a_k=a_k,
            v_k=v_k,
            sigma_k=sigma_k,
            sigma_next=sigma_next,
            executed_horizon=H_e,
            noise_level=noise_level,
            eta=eta,
            deterministic=deterministic,
        )
        act_mask = _normalize_active_action_mask(active_action_mask, mu_exec)
        if deterministic or not bool((s_k > 0.0).any().item()):
            a_next_exec = mu_exec
            a_next = mu_full
        else:
            xi = torch.randn(
                mu_exec.shape, dtype=mu_exec.dtype, device=mu_exec.device, generator=generator
            )
            noise = s_k * xi
            if act_mask is not None:
                noise = noise * act_mask
            a_next_exec = mu_exec + noise
            a_next = (
                torch.cat([a_next_exec, mu_full[..., H_e:, :]], dim=-2)
                if H_e < H
                else a_next_exec
            )

        log_prob_exec = self.log_prob_from_mean_std(
            a_next_exec, mu_exec, s_k, active_action_mask=active_action_mask
        )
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

    def evaluate_transition_log_prob(
        self,
        a_k: torch.Tensor,
        a_next_exec: torch.Tensor,
        v_k: torch.Tensor,
        sigma_k: Union[float, torch.Tensor],
        sigma_next: Union[float, torch.Tensor],
        executed_horizon: Optional[int] = None,
        noise_level: Optional[float] = None,
        eta: Optional[float] = None,
        active_action_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        H_e = executed_horizon if executed_horizon is not None else a_next_exec.shape[-2]
        _, mu_exec, s_k, _, _ = self.compute_mean_and_std(
            a_k=a_k,
            v_k=v_k,
            sigma_k=sigma_k,
            sigma_next=sigma_next,
            executed_horizon=H_e,
            noise_level=noise_level,
            eta=eta,
            deterministic=False,
        )
        return self.log_prob_from_mean_std(
            a_next_exec, mu_exec, s_k, active_action_mask=active_action_mask
        )


SamplerType = Union[CoefficientsPreservingSampler, FlowSDESampler]


# =============================================================================
# Eqs. (12)-(14): Persistent Context Memory Table & Leave-One-Out Advantages
# =============================================================================


class SceneSeedContextGrouper:
    """AutoRL Discovery (App. F.2.2): Context grouping by `(task_id, scene_id, seed_bucket)`."""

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
    """Entry in the Persistent Context Memory Table for a single context group `g`."""

    m_g: float = 0.0
    visit_count: int = 0


class PersistentContextMemoryTable:
    """Persistent Context Memory Table `m_g` & Length-Normalized Advantage Estimator (Eqs. 12-14).

    - Eq. (12): Leave-one-out group baseline mixed with historical context estimate `m_g`:
        `h_g = 0` on first visit to `g`, `h_g = 2` on subsequent visits
        `b_{g,i} = (h_g * m_g + sum_{j != i} R_{g,j}) / (h_g + N_g - 1)`
        `A_{g,i} = R_{g,i} - b_{g,i}`
    - Eq. (13): Length-normalized batch advantage rescaling across all rollouts `(g, i)`:
        `A_hat_{g,i,t} = c * (A_{g,i} / T_{g,i})`,
        `c = (sum_{g,i} T_{g,i}) / sum_{g,i} |A_{g,i}|` (when batch has nonzero advantage mass)
      Plus optional AutoRL stage-aware dense credit assignment (`lambda_stage * Delta_stage_{g,i,t}`).
    - Eq. (14): Persistent context memory EMA update AFTER computing advantages:
        `m_g <- alpha_EMA * mu_g + (1 - alpha_EMA) * m_g`, `alpha_EMA = 0.25`.
    """

    def __init__(
        self,
        alpha_ema: float = 0.25,
        subsequent_h_g: float = 2.0,
        default_m_g: float = 0.0,
        lambda_stage: float = 0.0,
        init_first_visit_to_mean: bool = False,
    ) -> None:
        self.alpha_ema = float(alpha_ema)
        self.subsequent_h_g = float(subsequent_h_g)
        self.default_m_g = float(default_m_g)
        self.lambda_stage = float(lambda_stage)
        self.init_first_visit_to_mean = bool(init_first_visit_to_mean)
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

    def compute_context_sampling_weights(
        self,
        candidate_keys: Sequence[Hashable],
        min_weight: float = 0.05,
        solved_threshold: float = 0.95,
    ) -> torch.Tensor:
        """Steer rollout allocation away from consistently solved contexts (App. F.2.2, p. 89)."""
        weights: List[float] = []
        for g in candidate_keys:
            entry = self.get_entry(g)
            if entry.visit_count == 0:
                weights.append(1.0)
            else:
                # Prioritize uncertain/unsolved contexts (higher weight as 1 - m_g grows)
                gap = max(0.0, 1.0 - entry.m_g)
                if entry.m_g >= solved_threshold:
                    w = min_weight
                else:
                    w = max(min_weight, gap)
                weights.append(w)
        t = torch.tensor(weights, dtype=torch.float32)
        return t / t.sum().clamp_min(1e-8)

    def compute_group_raw_advantages(
        self,
        group_key: Hashable,
        returns: Union[Sequence[float], torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Eq. (12) baselines `b_{g,i}` and raw advantages `A_{g,i}` without mutating `m_g`."""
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
        if abs(denom) < 1e-12:
            baselines = torch.full_like(r_tensor, m_g)
        else:
            baselines = (h_g * m_g + (total_r - r_tensor)) / denom

        advantages = r_tensor - baselines
        return advantages, baselines

    def update_group_memory(
        self,
        group_key: Hashable,
        returns: Union[Sequence[float], torch.Tensor],
    ) -> float:
        """Update persistent context memory `m_g` per Eq. (14) AFTER computing advantages."""
        if isinstance(returns, torch.Tensor):
            mu_g = float(returns.detach().to(dtype=torch.float32).mean().item())
        else:
            vals = list(returns)
            mu_g = float(sum(vals) / max(len(vals), 1))

        entry = self.get_entry(group_key)
        if entry.visit_count == 0 and self.init_first_visit_to_mean:
            entry.m_g = mu_g
        else:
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
        """Compute Eq. (12) raw advantages, Eq. (13) length-normalized step advantages, and Eq. (14) update."""
        M = len(group_keys)
        if not (len(returns) == M and len(lengths) == M):
            raise ValueError("group_keys, returns, and lengths must have identical length M")

        group_to_indices: Dict[Hashable, List[int]] = {}
        for idx, g in enumerate(group_keys):
            group_to_indices.setdefault(g, []).append(idx)

        raw_advantages = torch.zeros(M, dtype=torch.float32)

        for g, indices in group_to_indices.items():
            g_returns = [float(returns[i]) for i in indices]
            g_adv, _ = self.compute_group_raw_advantages(g, g_returns)
            for local_i, global_i in enumerate(indices):
                raw_advantages[global_i] = g_adv[local_i]
            if update_memory:
                self.update_group_memory(g, g_returns)

        # Eq. (13): Applied when batch has nonzero advantage mass
        t_tensor = torch.tensor([max(int(t), 1) for t in lengths], dtype=torch.float32)
        sum_lengths = float(t_tensor.sum().item())
        sum_abs_adv = float(raw_advantages.abs().sum().item())
        if sum_abs_adv > 1e-12:
            scale_c = sum_lengths / sum_abs_adv
            per_rollout_scaled = scale_c * (raw_advantages / t_tensor)
        else:
            scale_c = 0.0
            per_rollout_scaled = torch.zeros_like(raw_advantages)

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
            "init_first_visit_to_mean": self.init_first_visit_to_mean,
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
        self.init_first_visit_to_mean = bool(
            state.get("init_first_visit_to_mean", self.init_first_visit_to_mean)
        )
        self._table.clear()
        for k, v in state.get("entries", {}).items():
            self._table[k] = ContextGroupEntry(
                m_g=float(v["m_g"]),
                visit_count=int(v["visit_count"]),
            )


# =============================================================================
# Eq. (15) Data Structures, L2 Anchor & Consistent-Replay Safeguards (App. F.5)
# =============================================================================


@dataclass
class JointPassTransition:
    """Recorded transition at a single joint denoising step `k in K_joint = {0, 2}`."""

    step_k: int  # Denoising pass index k (e.g., 0 or 2)
    sigma_k: float  # Action noise level sigma_a at step k
    sigma_next: float  # Next action noise level sigma_{k+1}
    a_k_detached: torch.Tensor  # sg(a_t^(k)), shape [1, H, D_action]
    z_k_detached: torch.Tensor  # sg(z_t^(k)), carried video latent at step k
    a_next_exec: torch.Tensor  # Sampled executed action a_{t,exec}^(k+1), [..., H_e, D_action]
    old_log_prob: torch.Tensor  # log pi_{theta_old}(a_{t,exec}^(k+1) | sg(a_t^(k)), sg(z_t^(k)), o_t)
    sigma_video: Optional[float] = None  # Video noise level sigma_v at step k (defaults to sigma_k)
    active_action_mask: Optional[torch.Tensor] = None  # Optional active coordinate mask for exec slice


@dataclass
class RolloutChunkStep:
    """One environment chunk step `t` within a rollout trajectory."""

    obs: Dict[str, Any]
    executed_action: torch.Tensor  # Clean executed action chunk [H_e, D_action]
    full_action: torch.Tensor  # Full denoised action chunk [H, D_action]
    predicted_video_latents: Optional[torch.Tensor] = None
    target_video_latents: Optional[torch.Tensor] = None
    joint_transitions: List[JointPassTransition] = field(default_factory=list)
    stage_delta: float = 0.0
    reward: float = 0.0
    confirmed_success: bool = False
    telemetry: Dict[str, int] = field(default_factory=dict)
    step_modes: List[str] = field(default_factory=list)


@dataclass
class GRPORolloutTrajectory:
    """Complete episode rollout trajectory `tau` collected under CPS or Flow-SDE sampling."""

    group_key: Hashable
    steps: List[RolloutChunkStep] = field(default_factory=list)
    episode_return: float = 0.0
    success: bool = False
    task_id: str = "default_task"
    scene_id: str = "scene_0"
    seed: int = 0

    @property
    def length(self) -> int:
        return len(self.steps)


def compute_early_success_mask(traj: GRPORolloutTrajectory) -> torch.Tensor:
    """App. F.5 (p. 95): Mask out chunks strictly after the first confirmed success chunk.

    Returns a boolean mask `[T]` that is `True` up to and including the first chunk `t*`
    where `step.confirmed_success` (or `step.reward >= 1.0 - 1e-5`) holds, and `False`
    for all later chunks `t > t*`. If no chunk succeeds, all chunks remain `True`.
    """
    T = len(traj.steps)
    mask = torch.ones(T, dtype=torch.bool)
    for t_idx, step in enumerate(traj.steps):
        if step.confirmed_success or step.reward >= 1.0 - 1e-5:
            if t_idx + 1 < T:
                mask[t_idx + 1 :] = False
            break
    return mask


def compute_l2_weight_anchor_loss(
    model: nn.Module,
    pretrained_params: Dict[str, torch.Tensor],
    beta_anchor: float = 1e-4,
) -> torch.Tensor:
    """Compute AutoRL L2 weight anchoring loss `beta_anchor * ||theta - theta_pretrained||_2^2`.

    Streams reference tensors one parameter at a time from CPU so storing the pretrained
    anchor NEVER doubles GPU VRAM!
    """
    device = next(model.parameters()).device
    if beta_anchor <= 0.0 or not pretrained_params:
        return torch.tensor(0.0, dtype=torch.float32, device=device)

    sq_norm = torch.tensor(0.0, dtype=torch.float32, device=device)
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name in pretrained_params:
            ref = pretrained_params[name].to(
                device=param.device, dtype=param.dtype, non_blocking=True
            )
            sq_norm = sq_norm + (param - ref).pow(2).sum().float()
            del ref
    return float(beta_anchor) * sq_norm


@contextmanager
def consistent_replay_context(model: nn.Module) -> Iterator[None]:
    """App. F.5 (p. 95) Consistent-Replay Guard: disables all dropout & enforces FP32 RoPE precision."""
    dropout_states: List[Tuple[nn.Module, bool]] = []
    attn_dropout_vals: List[Tuple[nn.Module, float]] = []
    fp32_flags: List[Tuple[nn.Module, bool]] = []

    for mod in model.modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            dropout_states.append((mod, mod.training))
            mod.eval()
        if hasattr(mod, "attn_dropout") and isinstance(getattr(mod, "attn_dropout"), float):
            attn_dropout_vals.append((mod, float(mod.attn_dropout)))
            mod.attn_dropout = 0.0
        if hasattr(mod, "use_wan_fp32_strategy"):
            fp32_flags.append((mod, bool(mod.use_wan_fp32_strategy)))
            mod.use_wan_fp32_strategy = True

    try:
        yield
    finally:
        for mod, was_training in dropout_states:
            mod.train(was_training)
        for mod, prev_p in attn_dropout_vals:
            mod.attn_dropout = prev_p
        for mod, prev_flag in fp32_flags:
            mod.use_wan_fp32_strategy = prev_flag


# =============================================================================
# Non-Blind JointVelocityPolicyAdapter (Zero Silent Zeros, True K/V Cache!)
# =============================================================================


class JointVelocityPolicyAdapter(nn.Module):
    """Adapter bridging `GR00T2WorldActionModel` (or custom flow policies) with RL rollouts & replay.

    Key fixes over legacy stub:
      1. **ZERO silent zero-observation fallbacks**: Properly adapts BOTH 6D multi-view latents
         `[B, V, T, C, H, W]` AND 5D tiled DreamDojo canvas latents `[B, C, T, H, W]` (via
         spatial untiling + deterministic energy-preserving isometric channel projection when
         e.g. Wan 2.1 `16-ch` DreamDojo connects to Wan 2.2 Turbo `48-ch` WAM), and adapts
         `proprio_state` via canonical `DreamDojoEmbodimentAdapter` (`g_inv`). Raises a clear
         `ValueError` on missing or truly incompatible observations!
      2. **TRUE K/V-cached `mode="joint"` & `mode="action_only_cached"`** execution with
         separate `sigma_video` and `sigma_action` + `text_attention_mask` + `hist_grid_shape`.
      3. **Batched evaluation (`predict_joint_velocities_batched`)** for fast GRPO & Self-Imitation.
    """

    def __init__(self, policy: nn.Module) -> None:
        super().__init__()
        self.policy = policy
        self._channel_proj_cache: Dict[Tuple[int, int], torch.Tensor] = {}

    def _is_groot2_wam(self) -> bool:
        return hasattr(self.policy, "predict_velocity") and hasattr(self.policy, "router")

    def _get_channel_proj(
        self,
        c_in: int,
        c_out: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Deterministic orthonormal channel adapter matrix `P` of shape `[c_out, c_in]`.

        Preserves exact L2 energy (`P^T P = I` when `c_in <= c_out`) and full sensitivity
        across every channel (never zeros out features!).
        """
        key = (int(c_in), int(c_out))
        if key not in self._channel_proj_cache:
            gen = torch.Generator(device="cpu").manual_seed(20260000 + c_in * 1009 + c_out)
            rows, cols = max(c_out, c_in), min(c_out, c_in)
            mat = torch.randn((rows, cols), generator=gen, dtype=torch.float32)
            q, _ = torch.linalg.qr(mat, mode="reduced")
            proj = q[:c_out, :c_in].contiguous() if c_out >= c_in else q[:c_in, :c_out].t().contiguous()
            self._channel_proj_cache[key] = proj
        return self._channel_proj_cache[key].to(device=device, dtype=dtype)

    @staticmethod
    def _infer_canvas_mode(obs: Dict[str, Any], spec: EmbodimentSpec) -> str:
        mode = obs.get("canvas_mode", None)
        if mode is not None:
            return str(mode).upper()
        if spec.tag == EmbodimentTag.DROID or spec.num_cameras == 3:
            return "DROID"
        return "YAM"

    def _adapt_video_to_wam(
        self,
        video_tensor: torch.Tensor,
        spec: EmbodimentSpec,
        canvas_mode: str,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Adapt 5D tiled canvas or 6D multi-view video/latents to WAM 6D `[B, V, T, C_wam, H, W]`.

        NEVER substitutes `torch.zeros`! Raises `ValueError` on invalid shapes.
        """
        if not isinstance(video_tensor, torch.Tensor):
            raise ValueError(f"Visual observation must be a torch.Tensor, got {type(video_tensor).__name__}")
        if video_tensor.ndim not in (5, 6):
            raise ValueError(
                f"Visual observation must be 5D [B,C,T,H,W] or 6D [B,V,T,C,H,W], "
                f"got shape {tuple(video_tensor.shape)}"
            )

        cfg = self.policy.config
        c_wam = int(cfg.vae_latent_channels)
        c_img = int(cfg.image_channels)
        ps = int(cfg.patch_spatial)
        n_cam = int(spec.num_cameras)

        x = video_tensor.to(device=device, dtype=dtype)
        orig_shape = tuple(x.shape)
        was_5d = x.ndim == 5
        meta: Dict[str, Any] = {
            "orig_shape": orig_shape,
            "was_5d": was_5d,
            "canvas_mode": canvas_mode,
        }

        if was_5d:
            # 5D tiled canvas `[B, C, T, H, W]` (or RGB `[B, 3, T, H, W]`)
            if x.shape[1] == c_img and c_wam != c_img:
                x_lat_5d = self.policy.vae.encode_video(x)
            else:
                x_lat_5d = x
            tiler = MultiViewCanvasTiler(mode=canvas_mode)
            x6 = tiler.untile_latents(x_lat_5d, patch_align=ps)  # [B, V_tile, T, C, H_v, W_v]
            meta["orig_c"] = int(x_lat_5d.shape[1])
        else:
            # 6D multi-view `[B, V, T, C, H, W]`
            if x.shape[3] == c_img and c_wam != c_img:
                x6 = self.policy._encode_raw_video(x)
            else:
                x6 = x
            meta["orig_c"] = int(x6.shape[3])

        B, V, T, C_in, H_v, W_v = x6.shape
        # Align camera count V -> n_cam without ever zero-filling
        if V < n_cam:
            reps = (n_cam + V - 1) // V
            x6 = x6.repeat(1, reps, 1, 1, 1, 1)[:, :n_cam]
        elif V > n_cam:
            x6 = x6[:, :n_cam]

        # Align latent channels C_in -> c_wam via deterministic orthonormal projection
        if C_in != c_wam:
            proj = self._get_channel_proj(C_in, c_wam, device=device, dtype=dtype)
            x6 = torch.einsum("bvtchw,dc->bvtdhw", x6, proj).contiguous()
            meta["channel_proj_used"] = (C_in, c_wam)
        else:
            meta["channel_proj_used"] = None

        # Align spatial dims to multiples of patch_spatial
        H_adj = max(ps, ((H_v + ps - 1) // ps) * ps)
        W_adj = max(ps, ((W_v + ps - 1) // ps) * ps)
        if (H_v, W_v) != (H_adj, W_adj):
            flat = x6.reshape(B * n_cam * T, c_wam, H_v, W_v)
            resized = F.interpolate(flat, size=(H_adj, W_adj), mode="bilinear", align_corners=False)
            x6 = resized.reshape(B, n_cam, T, c_wam, H_adj, W_adj)

        return x6, meta

    def _unadapt_video_from_wam(
        self,
        v_vid_6d: torch.Tensor,
        meta: Dict[str, Any],
    ) -> torch.Tensor:
        """Map WAM predicted 6D video velocity back into caller's `z_k` shape."""
        orig_shape: Tuple[int, ...] = meta["orig_shape"]
        x = v_vid_6d

        proj_info = meta.get("channel_proj_used", None)
        if proj_info is not None:
            c_in, c_wam = proj_info
            proj = self._get_channel_proj(c_in, c_wam, device=x.device, dtype=x.dtype)
            # Exact pseudoinverse P^T: [c_wam, c_in] -> map d -> c
            x = torch.einsum("bvtdhw,dc->bvtchw", x, proj).contiguous()

        if meta["was_5d"]:
            tiler = MultiViewCanvasTiler(mode=meta["canvas_mode"])
            target_hw = (orig_shape[-2], orig_shape[-1])
            out_5d = tiler.tile_latents(x, target_canvas_hw=target_hw)
            if out_5d.shape[2] != orig_shape[2]:
                out_5d = F.interpolate(
                    out_5d, size=orig_shape[2:], mode="trilinear", align_corners=False
                )
            return out_5d

        if tuple(x.shape) == orig_shape:
            return x
        B, V, T, C, H, W = x.shape
        target_v, target_t, target_c, target_h, target_w = orig_shape[1:]
        if V < target_v:
            reps = (target_v + V - 1) // V
            x = x.repeat(1, reps, 1, 1, 1, 1)[:, :target_v]
        elif V > target_v:
            x = x[:, :target_v]
        if (H, W) != (target_h, target_w):
            flat = x.reshape(B * target_v * T, C, H, W)
            resized = F.interpolate(flat, size=(target_h, target_w), mode="bilinear", align_corners=False)
            x = resized.reshape(B, target_v, T, C, target_h, target_w)
        if T != target_t:
            x_5d = x.reshape(B * target_v, T, C, target_h, target_w).permute(0, 2, 1, 3, 4)
            x_5d = F.interpolate(x_5d, size=(target_t, target_h, target_w), mode="trilinear", align_corners=False)
            x = x_5d.permute(0, 2, 1, 3, 4).reshape(B, target_v, target_t, C, target_h, target_w)
        return x

    def _adapt_proprio_to_wam(
        self,
        obs: Dict[str, Any],
        spec: EmbodimentSpec,
        canvas_mode: str,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Map `proprio_state` / `state` to exact `spec.state_dim` via explicit canonical `g_inv`."""
        proprio = obs.get("proprio_state", obs.get("state", None))
        if proprio is None:
            raise ValueError(
                "Observation missing proprioceptive state ('proprio_state' or 'state'). "
                "Refusing to feed silent zero proprioception to GR00T2WorldActionModel."
            )
        if not isinstance(proprio, torch.Tensor):
            proprio = torch.as_tensor(proprio, dtype=dtype, device=device)
        else:
            proprio = proprio.to(device=device, dtype=dtype)

        if proprio.ndim == 1:
            proprio = proprio.unsqueeze(0)
        if proprio.ndim != 2:
            raise ValueError(f"Expected 1D or 2D proprio_state, got shape {tuple(proprio.shape)}")
        if proprio.shape[0] == 1 and batch_size > 1:
            proprio = proprio.expand(batch_size, -1).contiguous()
        elif proprio.shape[0] != batch_size:
            raise ValueError(
                f"Proprio batch size {proprio.shape[0]} != action batch size {batch_size}"
            )

        if proprio.shape[-1] == spec.state_dim:
            return proprio

        if spec.tag in (EmbodimentTag.YAM, EmbodimentTag.DROID):
            emb_adapter = DreamDojoEmbodimentAdapter(mode=canvas_mode)
            compact_declared = obs.get("dreamdojo_compact_dim", None)
            allow_compact = compact_declared is not None and int(compact_declared) == int(proprio.shape[-1])
            return emb_adapter.map_state_to_wam(
                proprio,
                target_state_dim=spec.state_dim,
                allow_compact_prefix=allow_compact,
            )

        raise ValueError(
            f"Proprioception dim {proprio.shape[-1]} does not match embodiment "
            f"'{spec.tag.value}' spec.state_dim={spec.state_dim}."
        )

    def _adapt_action_to_wam(
        self,
        a_k: torch.Tensor,
        obs: Dict[str, Any],
        spec: EmbodimentSpec,
        canvas_mode: str,
    ) -> Tuple[torch.Tensor, Optional[Tuple[int, ...]]]:
        """Map action chunk `[B, H, D_in]` -> `[B, H, spec.action_dim]` via explicit canonical mapping."""
        d_in = int(a_k.shape[-1])
        if d_in == spec.action_dim:
            return a_k, None

        if spec.tag in (EmbodimentTag.YAM, EmbodimentTag.DROID):
            emb_adapter = DreamDojoEmbodimentAdapter(mode=canvas_mode)
            idx = emb_adapter._indices_for_compact_dim(d_in, spec.action_dim)
            if idx is not None:
                a_out = emb_adapter.map_action_to_wam(a_k, target_action_dim=spec.action_dim)
                return a_out, idx
            compact_declared = obs.get("dreamdojo_compact_dim", None)
            if compact_declared is not None and d_in < spec.action_dim:
                a_out = emb_adapter.map_action_to_wam(
                    a_k, target_action_dim=spec.action_dim, allow_compact_prefix=True
                )
                return a_out, tuple(range(d_in))

        raise ValueError(
            f"Action dim {d_in} is incompatible with embodiment '{spec.tag.value}' "
            f"spec.action_dim={spec.action_dim}."
        )

    @staticmethod
    def _unadapt_action_from_wam(
        v_act_wam: torch.Tensor,
        action_indices: Optional[Tuple[int, ...]],
    ) -> torch.Tensor:
        if action_indices is None:
            return v_act_wam
        idx_t = torch.tensor(action_indices, dtype=torch.long, device=v_act_wam.device)
        return torch.index_select(v_act_wam, dim=-1, index=idx_t)

    def prepare_conditioning_cache(
        self,
        obs: Dict[str, Any],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Dict[str, Any]:
        """Encode `z_hist`, `proprio_state`, and `instruction` ONCE per rollout chunk."""
        if not self._is_groot2_wam():
            return {}

        embodiment = obs.get("embodiment", obs.get("embodiment_tag", "yam"))
        spec = self.policy.router.get_spec(embodiment)
        canvas_mode = self._infer_canvas_mode(obs, spec)
        cams = obs.get("camera_names", spec.camera_names)

        # Prefer already-untiled 6D history_video/multiview_latents when present; else untile z_hist
        hist_in = obs.get(
            "history_video",
            obs.get("multiview_latents", obs.get("z_hist", obs.get("context_latents", None))),
        )
        if hist_in is None:
            raise ValueError(
                "Observation missing visual history ('history_video', 'multiview_latents', "
                "'z_hist', or 'context_latents'). Refusing silent zero-observation fallback."
            )

        hist_6d, _ = self._adapt_video_to_wam(
            hist_in, spec=spec, canvas_mode=canvas_mode, device=device, dtype=dtype
        )
        if hist_6d.shape[0] == 1 and batch_size > 1:
            hist_6d = hist_6d.expand(batch_size, -1, -1, -1, -1, -1).contiguous()

        _, z_hist_tokens, hist_grid = self.policy._ensure_video_latents(
            hist_6d, condition_mask_value=1.0, camera_names=cams, is_latents=True
        )

        proprio_wam = self._adapt_proprio_to_wam(
            obs=obs,
            spec=spec,
            canvas_mode=canvas_mode,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )
        state_tokens = self.policy.router.encode_state(proprio_wam, embodiment)

        instructions = obs.get("instruction", "perform manipulation task")
        h_text, text_mask = self.policy.text_encoder.encode_with_mask(
            instructions, batch_size=batch_size, device=device, dtype=dtype
        )

        return {
            "embodiment": embodiment,
            "spec": spec,
            "canvas_mode": canvas_mode,
            "cams": cams,
            "z_hist_tokens": z_hist_tokens,
            "hist_grid": hist_grid,
            "state_tokens": state_tokens,
            "h_text": h_text,
            "text_mask": text_mask,
        }

    def predict_step(
        self,
        obs: Dict[str, Any],
        a_k: torch.Tensor,
        z_k: torch.Tensor,
        sigma_action: Union[float, torch.Tensor],
        sigma_video: Optional[Union[float, torch.Tensor]] = None,
        mode: str = "joint",
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        cond_cache: Optional[Dict[str, Any]] = None,
        cached_z_future_tokens: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Run one `mode='joint'` OR TRUE `mode='action_only_cached'` denoising velocity prediction."""
        sig_v = sigma_action if sigma_video is None else sigma_video

        if self._is_groot2_wam():
            B = int(a_k.shape[0])
            device = a_k.device
            dtype = a_k.dtype
            cc = cond_cache or self.prepare_conditioning_cache(obs, batch_size=B, device=device, dtype=dtype)

            spec: EmbodimentSpec = cc["spec"]
            canvas_mode: str = cc["canvas_mode"]
            z_fut_6d, z_meta = self._adapt_video_to_wam(
                z_k, spec=spec, canvas_mode=canvas_mode, device=device, dtype=dtype
            )
            a_in, act_indices = self._adapt_action_to_wam(
                a_k, obs=obs, spec=spec, canvas_mode=canvas_mode
            )

            pred = self.policy.predict_velocity(
                z_hist_tokens=cc["z_hist_tokens"],
                noisy_future_latents=z_fut_6d,
                h_text=cc["h_text"],
                sigma_video=sig_v,
                embodiment_tag=cc["embodiment"],
                state_tokens=cc["state_tokens"],
                noisy_actions=a_in,
                sigma_action=sigma_action,
                mode=mode,
                kv_cache=kv_cache,
                camera_names=cc["cams"],
                cached_z_future_tokens=cached_z_future_tokens,
                text_attention_mask=cc["text_mask"],
                hist_grid_shape=cc["hist_grid"],
            )
            v_act = self._unadapt_action_from_wam(pred["v_action"], act_indices)
            if mode == "action_only_cached":
                v_vid = torch.zeros_like(z_k)
            else:
                v_vid = self._unadapt_video_from_wam(pred["v_video"], z_meta)
            return {
                "v_action": v_act,
                "v_video": v_vid,
                "kv_cache": pred["kv_cache"],
                "z_future_tokens": pred["z_future_tokens"],
            }

        # Custom policy interface fallback
        v_act, v_vid = self._call_custom_policy(obs, a_k, z_k, sigma_action)
        return {
            "v_action": v_act,
            "v_video": v_vid if mode == "joint" else torch.zeros_like(z_k),
            "kv_cache": kv_cache,
            "z_future_tokens": cached_z_future_tokens,
        }

    def _call_custom_policy(
        self,
        obs: Dict[str, Any],
        a_k: torch.Tensor,
        z_k: torch.Tensor,
        sigma_k: Union[float, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self.policy, "predict_joint_velocities"):
            return self.policy.predict_joint_velocities(obs=obs, a_k=a_k, z_k=z_k, sigma_k=sigma_k)
        if hasattr(self.policy, "forward_joint_step"):
            return self.policy.forward_joint_step(obs=obs, a_k=a_k, z_k=z_k, sigma_k=sigma_k)
        out = self.policy(obs, a_k, z_k, sigma_k)
        if isinstance(out, tuple) and len(out) >= 2:
            return out[0], out[1]
        if isinstance(out, dict):
            return out["v_action"], out.get("v_video", torch.zeros_like(z_k))
        return out, torch.zeros_like(z_k)

    def predict_joint_velocities(
        self,
        obs: Dict[str, Any],
        a_k: torch.Tensor,
        z_k: torch.Tensor,
        sigma_k: Union[float, torch.Tensor],
        sigma_video: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict `(v_action, v_video)` in `mode='joint'`."""
        out = self.predict_step(
            obs=obs,
            a_k=a_k,
            z_k=z_k,
            sigma_action=sigma_k,
            sigma_video=sigma_k if sigma_video is None else sigma_video,
            mode="joint",
        )
        return out["v_action"], out["v_video"]

    def predict_joint_velocities_batched(
        self,
        obs_list: Sequence[Dict[str, Any]],
        a_k_batch: torch.Tensor,
        z_k_batch: torch.Tensor,
        sigma_action_batch: torch.Tensor,
        sigma_video_batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batched `mode='joint'` velocity prediction across homogeneous transitions."""
        B = len(obs_list)
        sig_v = sigma_action_batch if sigma_video_batch is None else sigma_video_batch
        if B == 1 or not self._is_groot2_wam():
            va_list: List[torch.Tensor] = []
            vv_list: List[torch.Tensor] = []
            for i in range(B):
                va_i, vv_i = self.predict_joint_velocities(
                    obs=obs_list[i],
                    a_k=a_k_batch[i : i + 1],
                    z_k=z_k_batch[i : i + 1],
                    sigma_k=sigma_action_batch[i : i + 1],
                    sigma_video=sig_v[i : i + 1],
                )
                va_list.append(va_i)
                vv_list.append(vv_i)
            return torch.cat(va_list, dim=0), torch.cat(vv_list, dim=0)

        device = a_k_batch.device
        dtype = a_k_batch.dtype
        first_obs = obs_list[0]
        embodiment = first_obs.get("embodiment", first_obs.get("embodiment_tag", "yam"))
        spec = self.policy.router.get_spec(embodiment)
        canvas_mode = self._infer_canvas_mode(first_obs, spec)
        cams = first_obs.get("camera_names", spec.camera_names)

        # Collate visual history, proprioception, and instructions across batch B
        hist_items: List[torch.Tensor] = []
        proprio_items: List[torch.Tensor] = []
        instructions: List[str] = []
        for obs_i in obs_list:
            h_raw = obs_i.get(
                "history_video",
                obs_i.get("multiview_latents", obs_i.get("z_hist", obs_i.get("context_latents", None))),
            )
            if h_raw is None:
                raise ValueError("Observation missing visual history in batched replay")
            h_6d, _ = self._adapt_video_to_wam(
                h_raw, spec=spec, canvas_mode=canvas_mode, device=device, dtype=dtype
            )
            hist_items.append(h_6d)
            p_i = self._adapt_proprio_to_wam(
                obs=obs_i, spec=spec, canvas_mode=canvas_mode, batch_size=1, device=device, dtype=dtype
            )
            proprio_items.append(p_i)
            instructions.append(str(obs_i.get("instruction", "perform manipulation task")))

        hist_6d_batch = torch.cat(hist_items, dim=0)
        proprio_batch = torch.cat(proprio_items, dim=0)

        _, z_hist_tokens, hist_grid = self.policy._ensure_video_latents(
            hist_6d_batch, condition_mask_value=1.0, camera_names=cams, is_latents=True
        )
        state_tokens = self.policy.router.encode_state(proprio_batch, embodiment)
        h_text, text_mask = self.policy.text_encoder.encode_with_mask(
            instructions, batch_size=B, device=device, dtype=dtype
        )

        z_fut_6d, z_meta = self._adapt_video_to_wam(
            z_k_batch, spec=spec, canvas_mode=canvas_mode, device=device, dtype=dtype
        )
        a_in, act_indices = self._adapt_action_to_wam(
            a_k_batch, obs=first_obs, spec=spec, canvas_mode=canvas_mode
        )

        pred = self.policy.predict_velocity(
            z_hist_tokens=z_hist_tokens,
            noisy_future_latents=z_fut_6d,
            h_text=h_text,
            sigma_video=sig_v,
            embodiment_tag=embodiment,
            state_tokens=state_tokens,
            noisy_actions=a_in,
            sigma_action=sigma_action_batch,
            mode="joint",
            camera_names=cams,
            text_attention_mask=text_mask,
            hist_grid_shape=hist_grid,
        )
        v_act = self._unadapt_action_from_wam(pred["v_action"], act_indices)
        v_vid = self._unadapt_video_from_wam(pred["v_video"], z_meta)
        return v_act, v_vid


# =============================================================================
# TRUE K/V-Cached 2v4a Decoupled Rollout Step (App. F.1.1 Fig. 46)
# =============================================================================


def decoupled_2v4a_cps_rollout_step(
    adapter: JointVelocityPolicyAdapter,
    cps_sampler: SamplerType,
    obs: Dict[str, Any],
    action_shape: Tuple[int, int, int],
    video_latent_shape: Tuple[int, ...],
    executed_horizon: int,
    sigma_schedule: Sequence[float] = (1.0, 0.75, 0.5, 0.25, 0.0),
    joint_steps: Sequence[int] = (0, 2),
    deterministic: bool = False,
    active_action_mask: Optional[torch.Tensor] = None,
    device: Union[str, torch.device] = "cpu",
    generator: Optional[torch.Generator] = None,
) -> RolloutChunkStep:
    """Execute one 4-step `2v4a` decoupled denoising chunk with TRUE K/V caching & CPS/Flow-SDE.

    - `k in K_joint = {0, 2}`: runs TRUE `mode="joint"` updating BOTH `z_k` (deterministic Euler)
      and `a_k` (CPS or Flow-SDE stochastic step strictly on active `exec` coordinates!), writing
      video+state K/V cache (`kv_cache`), and recording detached carried latents & `old_log_prob`.
    - `k in {1, 3}`: runs TRUE `mode="action_only_cached"` reusing `kv_cache` with ZERO video
      compute and exact `sigma_action = sigma_k`, evolving `a_k` deterministically (`s_k = 0.0`).
    """
    dev = torch.device(device)
    a_k = torch.randn(action_shape, dtype=torch.float32, device=dev, generator=generator)
    z_k = torch.randn(video_latent_shape, dtype=torch.float32, device=dev, generator=generator)

    joint_transitions: List[JointPassTransition] = []
    step_modes: List[str] = []
    num_steps = len(sigma_schedule) - 1
    joint_set = set(int(j) for j in joint_steps)
    sorted_joints = sorted(joint_set)

    # Precompute exact video noise level schedule across joint steps (e.g., 1.0 -> 0.5 -> 0.0 for 2v4a)
    n_joint_total = max(len(sorted_joints), 1)
    video_sigmas = [1.0 - float(i) / float(n_joint_total) for i in range(n_joint_total + 1)]
    joint_counter = 0
    sigma_v = float(video_sigmas[0])

    dit_mod = getattr(adapter.policy, "dit", None)
    if dit_mod is not None and hasattr(dit_mod, "reset_telemetry"):
        dit_mod.reset_telemetry()

    with torch.no_grad(), consistent_replay_context(adapter.policy):
        cond_cache = adapter.prepare_conditioning_cache(
            obs=obs, batch_size=int(action_shape[0]), device=dev, dtype=torch.float32
        )
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        cached_z_future_tokens: Optional[torch.Tensor] = None

        for k in range(num_steps):
            sigma_a_k = float(sigma_schedule[k])
            sigma_a_next = float(sigma_schedule[k + 1])
            is_joint = k in joint_set
            mode = "joint" if (is_joint or kv_cache is None) else "action_only_cached"
            step_modes.append(mode)

            a_k_detached = a_k.detach().clone()
            z_k_detached = z_k.detach().clone()

            pred = adapter.predict_step(
                obs=obs,
                a_k=a_k_detached,
                z_k=z_k_detached,
                sigma_action=sigma_a_k,
                sigma_video=sigma_v,
                mode=mode,
                kv_cache=kv_cache,
                cond_cache=cond_cache,
                cached_z_future_tokens=cached_z_future_tokens,
            )
            v_action = pred["v_action"]
            v_video = pred["v_video"]
            kv_cache = pred["kv_cache"]
            if mode == "joint":
                cached_z_future_tokens = pred["z_future_tokens"]

            if is_joint:
                sigma_v_curr = sigma_v
                joint_counter += 1
                sigma_v_next = float(video_sigmas[min(joint_counter, len(video_sigmas) - 1)])
                dt_v = sigma_v_curr - sigma_v_next

                # Stochastic CPS / Flow-SDE transition strictly on active executed coordinates
                step_out = cps_sampler.step(
                    a_k=a_k_detached,
                    v_k=v_action,
                    sigma_k=sigma_a_k,
                    sigma_next=sigma_a_next,
                    executed_horizon=executed_horizon,
                    deterministic=deterministic,
                    active_action_mask=active_action_mask,
                    generator=generator,
                )
                a_k = step_out.a_next

                # Video denoising stays 100% deterministic (App. F.1.1)
                z_k = z_k_detached - dt_v * v_video
                sigma_v = sigma_v_next

                joint_transitions.append(
                    JointPassTransition(
                        step_k=k,
                        sigma_k=sigma_a_k,
                        sigma_next=sigma_a_next,
                        sigma_video=sigma_v_curr,
                        a_k_detached=a_k_detached,
                        z_k_detached=z_k_detached,
                        a_next_exec=step_out.a_next_exec.detach().clone(),
                        old_log_prob=step_out.log_prob_exec.detach().clone(),
                        active_action_mask=(
                            active_action_mask.detach().clone()
                            if active_action_mask is not None
                            else None
                        ),
                    )
                )
            else:
                # TRUE action-only cached pass (k in {1, 3}): deterministic Euler (s_k = 0.0)
                step_out = cps_sampler.step(
                    a_k=a_k_detached,
                    v_k=v_action,
                    sigma_k=sigma_a_k,
                    sigma_next=sigma_a_next,
                    executed_horizon=executed_horizon,
                    eta=0.0,
                    deterministic=True,
                    active_action_mask=active_action_mask,
                )
                a_k = step_out.a_next

    telemetry = dict(dit_mod.telemetry) if (dit_mod is not None and hasattr(dit_mod, "telemetry")) else {
        "joint_passes": sum(1 for m in step_modes if m == "joint"),
        "cached_passes": sum(1 for m in step_modes if m == "action_only_cached"),
    }

    full_action = a_k.squeeze(0) if a_k.shape[0] == 1 else a_k
    exec_action = full_action[..., :executed_horizon, :]
    return RolloutChunkStep(
        obs=obs,
        executed_action=exec_action.detach(),
        full_action=full_action.detach(),
        predicted_video_latents=z_k.detach(),
        joint_transitions=joint_transitions,
        telemetry=telemetry,
        step_modes=step_modes,
    )


# =============================================================================
# Consistent-Replay Verification (App. F.5, p. 95)
# =============================================================================


@torch.no_grad()
def verify_consistent_replay(
    adapter: JointVelocityPolicyAdapter,
    sampler: SamplerType,
    trajectories: Sequence[GRPORolloutTrajectory],
    atol: float = 1e-4,
    joint_steps: Sequence[int] = (0, 2),
    raise_on_failure: bool = False,
) -> Dict[str, Any]:
    """App. F.5 (p. 95): Verify rollout vs. replay log-probabilities match under unchanged weights.

    Disables dropout and preserves FP32 RoPE precision during replay; confirms
    `max_abs_diff < atol` (default `1e-4`) before the first optimizer step.
    """
    device = next(adapter.parameters()).device
    diffs: List[float] = []
    joint_set = set(int(k) for k in joint_steps)

    with consistent_replay_context(adapter.policy):
        for traj in trajectories:
            for chunk_step in traj.steps:
                for trans in chunk_step.joint_transitions:
                    if trans.step_k not in joint_set:
                        continue
                    a_k_sg = trans.a_k_detached.detach().to(device=device)
                    z_k_sg = trans.z_k_detached.detach().to(device=device)
                    a_next_exec = trans.a_next_exec.detach().to(device=device)
                    old_log_p = trans.old_log_prob.detach().to(device=device)
                    sig_v = trans.sigma_k if trans.sigma_video is None else trans.sigma_video

                    v_action, _ = adapter.predict_joint_velocities(
                        obs=chunk_step.obs,
                        a_k=a_k_sg,
                        z_k=z_k_sg,
                        sigma_k=trans.sigma_k,
                        sigma_video=sig_v,
                    )
                    new_log_p = sampler.evaluate_transition_log_prob(
                        a_k=a_k_sg,
                        a_next_exec=a_next_exec,
                        v_k=v_action,
                        sigma_k=trans.sigma_k,
                        sigma_next=trans.sigma_next,
                        executed_horizon=a_next_exec.shape[-2],
                        active_action_mask=trans.active_action_mask,
                    )
                    diffs.append(float((new_log_p - old_log_p).abs().max().item()))

    max_diff = max(diffs) if diffs else 0.0
    mean_diff = sum(diffs) / max(len(diffs), 1)
    passed = bool(max_diff < atol)
    result = {
        "passed": passed,
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "num_checked": len(diffs),
        "atol": float(atol),
    }
    if raise_on_failure and not passed:
        raise RuntimeError(
            f"Consistent-replay log-prob verification FAILED: "
            f"max_abs_diff={max_diff:.6e} >= atol={atol:.1e} across {len(diffs)} transitions."
        )
    return result


# =============================================================================
# Eq. (15): Batched GRPO-CPS Surrogate Loss & GRPOCPSTrainer
# =============================================================================


@dataclass
class GRPOCPSLossOutput:
    """Detailed breakdown of the Eq. (15) GRPO-CPS loss computation."""

    total_loss: torch.Tensor
    surrogate_loss: torch.Tensor
    anchor_loss: torch.Tensor
    mean_ratio: float
    clip_fraction: float
    num_joint_transitions: int
    masked_out_chunks: int = 0


def _transition_batch_signature(
    obs: Dict[str, Any],
    trans: JointPassTransition,
) -> Tuple[Any, ...]:
    emb = str(obs.get("embodiment", obs.get("embodiment_tag", "yam")))
    h_in = obs.get("history_video", obs.get("multiview_latents", obs.get("z_hist", obs.get("context_latents", None))))
    p_in = obs.get("proprio_state", obs.get("state", None))
    return (
        emb,
        tuple(trans.a_k_detached.shape),
        tuple(trans.z_k_detached.shape),
        tuple(trans.a_next_exec.shape),
        tuple(h_in.shape) if isinstance(h_in, torch.Tensor) else None,
        tuple(p_in.shape) if isinstance(p_in, torch.Tensor) else None,
        trans.active_action_mask is not None,
    )


def compute_grpo_cps_loss(
    adapter: JointVelocityPolicyAdapter,
    cps_sampler: SamplerType,
    trajectories: Sequence[GRPORolloutTrajectory],
    step_advantages: Sequence[torch.Tensor],
    eps_clip: float = 0.2,
    beta_anchor: float = 1e-4,
    pretrained_params: Optional[Dict[str, torch.Tensor]] = None,
    joint_steps: Sequence[int] = (0, 2),
    apply_early_success_mask: bool = False,
    minibatch_size: int = 32,
) -> GRPOCPSLossOutput:
    """Compute Eq. (15) Clipped Transition-Level Surrogate Objective on `K_joint` (batched!).

    Features:
      - Groups transitions with matching tensor shapes into batched forward passes.
      - Enforces stop-gradient on carried latents `sg(a_t^(k))` and `sg(z_t^(k))`.
      - Never chains ratios across `k` or `t`.
      - Disables dropout and preserves FP32 RoPE during replay (App. F.5 p. 95).
      - Optionally applies physical-task early-success chunk masking (App. F.5 p. 95).
    """
    device = next(adapter.parameters()).device
    joint_set = set(int(k) for k in joint_steps)
    masked_out_chunks = 0

    # Collect eligible transitions grouped by homogeneous shape signature for batching
    grouped: Dict[Tuple[Any, ...], List[Tuple[Dict[str, Any], JointPassTransition, torch.Tensor]]] = {}
    for traj, adv_t in zip(trajectories, step_advantages):
        chunk_mask = compute_early_success_mask(traj) if apply_early_success_mask else None
        for t_idx, chunk_step in enumerate(traj.steps):
            if chunk_mask is not None and not bool(chunk_mask[t_idx].item()):
                masked_out_chunks += 1
                continue
            a_hat_val = adv_t[t_idx].to(device=device, dtype=torch.float32)
            for trans in chunk_step.joint_transitions:
                if trans.step_k not in joint_set:
                    continue
                sig = _transition_batch_signature(chunk_step.obs, trans)
                grouped.setdefault(sig, []).append((chunk_step.obs, trans, a_hat_val))

    surrogate_terms: List[torch.Tensor] = []
    ratios_logged: List[float] = []
    clipped_flags: List[float] = []
    total_transitions = 0

    mb = max(1, int(minibatch_size))

    with consistent_replay_context(adapter.policy):
        for items in grouped.values():
            for start in range(0, len(items), mb):
                chunk = items[start : start + mb]
                obs_batch = [it[0] for it in chunk]
                trans_batch = [it[1] for it in chunk]
                adv_batch = torch.stack([it[2] for it in chunk], dim=0)  # [B]

                a_k_batch = torch.cat(
                    [tr.a_k_detached.detach().to(device=device) for tr in trans_batch], dim=0
                )
                z_k_batch = torch.cat(
                    [tr.z_k_detached.detach().to(device=device) for tr in trans_batch], dim=0
                )
                a_next_batch = torch.cat(
                    [tr.a_next_exec.detach().to(device=device) for tr in trans_batch], dim=0
                )
                old_log_p_batch = torch.cat(
                    [tr.old_log_prob.detach().to(device=device).reshape(-1) for tr in trans_batch],
                    dim=0,
                )
                sig_a_batch = torch.tensor(
                    [float(tr.sigma_k) for tr in trans_batch], dtype=a_k_batch.dtype, device=device
                )
                sig_next_batch = torch.tensor(
                    [float(tr.sigma_next) for tr in trans_batch], dtype=a_k_batch.dtype, device=device
                )
                sig_v_batch = torch.tensor(
                    [
                        float(tr.sigma_k if tr.sigma_video is None else tr.sigma_video)
                        for tr in trans_batch
                    ],
                    dtype=a_k_batch.dtype,
                    device=device,
                )

                act_mask_batch: Optional[torch.Tensor] = None
                if trans_batch[0].active_action_mask is not None:
                    act_mask_batch = torch.cat(
                        [
                            tr.active_action_mask.detach().to(device=device)
                            if tr.active_action_mask.ndim == a_next_batch.ndim
                            else tr.active_action_mask.detach().to(device=device).unsqueeze(0)
                            for tr in trans_batch
                        ],
                        dim=0,
                    )

                v_action_batch, _ = adapter.predict_joint_velocities_batched(
                    obs_list=obs_batch,
                    a_k_batch=a_k_batch,
                    z_k_batch=z_k_batch,
                    sigma_action_batch=sig_a_batch,
                    sigma_video_batch=sig_v_batch,
                )

                new_log_p_batch = cps_sampler.evaluate_transition_log_prob(
                    a_k=a_k_batch,
                    a_next_exec=a_next_batch,
                    v_k=v_action_batch,
                    sigma_k=sig_a_batch,
                    sigma_next=sig_next_batch,
                    executed_horizon=a_next_batch.shape[-2],
                    active_action_mask=act_mask_batch,
                )

                log_ratio = torch.clamp(new_log_p_batch - old_log_p_batch, min=-20.0, max=20.0)
                ratio = torch.exp(log_ratio)
                clipped_ratio = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip)

                surr = torch.minimum(ratio * adv_batch, clipped_ratio * adv_batch)
                surrogate_terms.append(surr)
                total_transitions += int(surr.numel())

                with torch.no_grad():
                    r_cpu = ratio.detach().cpu().tolist()
                    ratios_logged.extend(r_cpu)
                    clipped_flags.extend(1.0 if abs(r - 1.0) > eps_clip else 0.0 for r in r_cpu)

    if surrogate_terms:
        surrogate_loss = -torch.cat(surrogate_terms, dim=0).mean()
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
        num_joint_transitions=total_transitions,
        masked_out_chunks=masked_out_chunks,
    )


class GRPOCPSTrainer:
    """End-to-End Trainer for Direct RL with CPS / Flow-SDE & Context-Memory GRPO (Eqs. 10-15).

    Supports:
      - Real-robot RL (`sampler_type="cps"`) & DreamDojo neural-sim RL (`sampler_type="flow_sde"`).
      - TRUE K/V-cached `2v4a` decoupled rollouts (`joint` on `k=0,2`, `action_only_cached` on `k=1,3`).
      - Alternating joint pass optimization (`k=0` vs `k=2` per minibatch, App. F.1.1).
      - Consistent-replay log-prob verification (`verify_replay=True`, App. F.5 p. 95).
      - Physical-task early-success chunk masking (`apply_early_success_mask=True`, App. F.5 p. 95).
      - CPU-resident `pretrained_params` L2 anchor (zero GPU VRAM doubling!).
      - Configurable episode return aggregation (`"binary"`, `"stage_progress"`, `"sum"`).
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
        sampler_type: str = "cps",
        flow_sde_noise_level: float = 0.7,
        return_aggregation: str = "binary",
        alternate_joint_pass: bool = False,
        apply_early_success_mask: bool = False,
        minibatch_size: int = 32,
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
        self.sampler_type = str(sampler_type).strip().lower()
        self.return_aggregation = str(return_aggregation).strip().lower()
        if self.return_aggregation not in ("binary", "stage_progress", "sum"):
            raise ValueError(
                f"return_aggregation must be 'binary', 'stage_progress', or 'sum', got {return_aggregation!r}"
            )
        self.alternate_joint_pass = bool(alternate_joint_pass)
        self.apply_early_success_mask = bool(apply_early_success_mask)
        self.minibatch_size = max(1, int(minibatch_size))
        self._minibatch_counter: int = 0

        if self.sampler_type == "cps":
            self.cps_sampler: SamplerType = CoefficientsPreservingSampler(
                eta=eta,
                s_min=s_min,
                s_max=s_max,
                executed_horizon=self.executed_horizon,
            )
        elif self.sampler_type in ("flow_sde", "flowsde", "sde"):
            self.cps_sampler = FlowSDESampler(
                noise_level=flow_sde_noise_level,
                s_min=s_min,
                s_max=s_max,
                executed_horizon=self.executed_horizon,
            )
        else:
            raise ValueError(f"Unsupported sampler_type {sampler_type!r}; choose 'cps' or 'flow_sde'")

        self.context_memory = PersistentContextMemoryTable(
            alpha_ema=alpha_ema,
            subsequent_h_g=2.0,
            default_m_g=0.0,
            lambda_stage=lambda_stage,
        )
        self.context_grouper = SceneSeedContextGrouper()

        # Store frozen pretrained parameters on CPU to avoid doubling GPU VRAM!
        self.pretrained_params: Dict[str, torch.Tensor] = {
            name: param.detach().cpu().clone()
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
        return_aggregation: Optional[str] = None,
        active_action_mask: Optional[torch.Tensor] = None,
    ) -> GRPORolloutTrajectory:
        """Roll out one episode in `env` using TRUE K/V-cached `2v4a` CPS/Flow-SDE sampling."""
        obs = env.reset(seed=seed, task_id=task_id, scene_id=scene_id)
        if isinstance(obs, tuple) and len(obs) == 2:
            obs = obs[0]

        agg_mode = (return_aggregation or self.return_aggregation).strip().lower()
        if agg_mode not in ("binary", "stage_progress", "sum"):
            raise ValueError(f"Unsupported return_aggregation {agg_mode!r}")

        group_key = self.context_grouper.make_group_key(task_id=task_id, scene_id=scene_id, seed=seed)
        traj = GRPORolloutTrajectory(
            group_key=group_key,
            task_id=task_id,
            scene_id=scene_id,
            seed=seed,
        )

        # Infer video latent shape from env observation if user did not customize
        eff_vid_shape = self.video_latent_shape
        if isinstance(obs, dict) and "history_video" in obs and isinstance(obs["history_video"], torch.Tensor):
            hv = obs["history_video"]
            # Use 1 future latent frame matching WAM's multi-view shape when compatible
            if hv.ndim == 6 and len(eff_vid_shape) == 5 and self.adapter._is_groot2_wam():
                eff_vid_shape = (1, hv.shape[1], 1, hv.shape[3], hv.shape[4], hv.shape[5])

        episode_return = 0.0
        any_confirmed_success = False

        for _ in range(max_chunks):
            chunk_step = decoupled_2v4a_cps_rollout_step(
                adapter=self.adapter,
                cps_sampler=self.cps_sampler,
                obs=obs,
                action_shape=(1, self.action_horizon, self.action_dim),
                video_latent_shape=eff_vid_shape,
                executed_horizon=self.executed_horizon,
                sigma_schedule=self.sigma_schedule,
                joint_steps=self.joint_steps,
                deterministic=deterministic,
                active_action_mask=active_action_mask,
                device=self.device,
            )
            step_out = env.step(chunk_step.executed_action.detach().cpu().numpy())
            if len(step_out) == 5:
                next_obs, reward, terminated, truncated, info = step_out
                done = bool(terminated or truncated)
            else:
                next_obs, reward, done, info = step_out

            r_val = float(reward)
            confirmed = bool(info.get("confirmed_success", r_val >= 1.0 - 1e-5))
            any_confirmed_success = any_confirmed_success or confirmed

            chunk_step.reward = r_val
            chunk_step.confirmed_success = confirmed
            chunk_step.stage_delta = float(info.get("stage_delta", 0.0))

            # Attach real simulated/recorded next-window ground-truth video latents (never hallucinations!)
            if "multiview_future_latents" in info and isinstance(info["multiview_future_latents"], torch.Tensor):
                chunk_step.target_video_latents = info["multiview_future_latents"].detach()
            elif "future_latents" in info and isinstance(info["future_latents"], torch.Tensor):
                chunk_step.target_video_latents = info["future_latents"].detach()

            traj.steps.append(chunk_step)

            if agg_mode == "binary":
                episode_return = max(episode_return, 1.0 if confirmed else r_val)
            elif agg_mode == "stage_progress":
                prog = float(info.get("progress", r_val))
                episode_return = max(episode_return, min(1.0, max(0.0, prog)))
            else:  # "sum"
                episode_return += r_val

            obs = next_obs
            if done:
                break

        traj.episode_return = float(episode_return)
        traj.success = bool(any_confirmed_success or (agg_mode == "binary" and episode_return >= 1.0 - 1e-5))
        return traj

    def update_from_trajectories(
        self,
        trajectories: Sequence[GRPORolloutTrajectory],
        ppo_epochs: int = 2,
        verify_replay: bool = False,
        replay_atol: float = 1e-4,
        alternate_joint_pass: Optional[bool] = None,
        apply_early_success_mask: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Compute Eqs. (12)-(14) advantages and optimize Eq. (15) clipped surrogate."""
        if not trajectories:
            raise ValueError("Cannot update GRPOCPSTrainer with empty trajectories list")

        replay_check: Optional[Dict[str, Any]] = None
        if verify_replay:
            replay_check = verify_consistent_replay(
                adapter=self.adapter,
                sampler=self.cps_sampler,
                trajectories=trajectories,
                atol=replay_atol,
                joint_steps=self.joint_steps,
                raise_on_failure=True,
            )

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

        use_alt = self.alternate_joint_pass if alternate_joint_pass is None else bool(alternate_joint_pass)
        use_early_mask = (
            self.apply_early_success_mask
            if apply_early_success_mask is None
            else bool(apply_early_success_mask)
        )

        last_out: Optional[GRPOCPSLossOutput] = None
        selected_joint_history: List[Tuple[int, ...]] = []

        for _ in range(max(1, int(ppo_epochs))):
            if use_alt and len(self.joint_steps) > 1:
                k_sel = (self.joint_steps[self._minibatch_counter % len(self.joint_steps)],)
                self._minibatch_counter += 1
            else:
                k_sel = self.joint_steps
            selected_joint_history.append(k_sel)

            self.optimizer.zero_grad()
            loss_out = compute_grpo_cps_loss(
                adapter=self.adapter,
                cps_sampler=self.cps_sampler,
                trajectories=trajectories,
                step_advantages=step_advantages,
                eps_clip=self.eps_clip,
                beta_anchor=self.beta_anchor,
                pretrained_params=self.pretrained_params,
                joint_steps=k_sel,
                apply_early_success_mask=use_early_mask,
                minibatch_size=self.minibatch_size,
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
        metrics: Dict[str, Any] = {
            "total_loss": float(last_out.total_loss.item()),
            "surrogate_loss": float(last_out.surrogate_loss.item()),
            "anchor_loss": float(last_out.anchor_loss.item()),
            "mean_ratio": last_out.mean_ratio,
            "clip_fraction": last_out.clip_fraction,
            "num_joint_transitions": last_out.num_joint_transitions,
            "masked_out_chunks": last_out.masked_out_chunks,
            "selected_joint_passes": selected_joint_history,
            "advantage_scale_c": scale_c,
            "mean_return": float(sum(returns) / len(returns)),
            "raw_advantages": raw_advantages.detach().cpu(),
            "step_advantages": [s.detach().cpu() for s in step_advantages],
        }
        if replay_check is not None:
            metrics["replay_verification"] = replay_check
        return metrics
