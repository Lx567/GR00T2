"""Online SAC Residual RL for Real-World Adaptation (Sec. 6.1.2 & F.1.2, Eqs. 17-18).

Implements:
- Detached frozen GR00T 2 representation extractor producing z_j = [z_vis, q_j, a_j^base].
- Lightweight tanh-squashed Gaussian residual actor pi_phi(delta_a_j | z_j) and
  Clipped Double-Q Critic ensemble Q_{psi_1}, Q_{psi_2} with Polyak target networks.
- Eq. (17): Bounded Residual Accumulation & SE(3) / Euclidean Action Composition:
    o_{j+1} = clip(o_j + gamma_res * delta_a_j, -B, B),
    x_j^cmd = x_j^{GR00T 2} (+) o_j
  supporting both Euclidean addition (joints/gripper) and SE(3) exponential map pose
  composition for 6-DoF end-effector targets.
- Eq. (18): Demonstration-Regularized SAC Actor Objective with 50/50 online + offline
  demonstration replay mixing:
    L_actor(phi) = E_{z ~ D_online U D_demo, delta_a ~ pi_phi}[
        alpha_ent * log pi_phi(delta_a | z) - min_m Q_{psi_m}(z, delta_a) + lambda_0 * ||mu_phi(z)||_2^2
    ] + lambda_bc * E_{(z, a_demo) ~ D_demo}[ ||(a_base + mu_phi(z)) - a_demo||_2^2 ].
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# SE(3) & SO(3) Lie Algebra Utilities for Eq. (17) Pose Composition
# =============================================================================


def _skew_symmetric(omega: torch.Tensor) -> torch.Tensor:
    """Map 3D angular velocity vector [..., 3] to 3x3 skew-symmetric matrix [..., 3, 3]."""
    wx, wy, wz = omega[..., 0], omega[..., 1], omega[..., 2]
    zeros = torch.zeros_like(wx)
    row0 = torch.stack([zeros, -wz, wy], dim=-1)
    row1 = torch.stack([wz, zeros, -wx], dim=-1)
    row2 = torch.stack([-wy, wx, zeros], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def so3_exp_map(omega: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Rodrigues' formula exponential map from so(3) [..., 3] to SO(3) [..., 3, 3]."""
    theta = torch.linalg.norm(omega, dim=-1, keepdim=True).unsqueeze(-1)  # [..., 1, 1]
    K = _skew_symmetric(omega)
    I = torch.eye(3, dtype=omega.dtype, device=omega.device).expand_as(K)

    theta_sq = theta * theta
    small = theta < eps
    # Taylor series coefficients for small angles: sin(theta)/theta ~ 1 - theta^2/6
    A = torch.where(small, 1.0 - theta_sq / 6.0, torch.sin(theta) / torch.clamp(theta, min=eps))
    B = torch.where(
        small,
        0.5 - theta_sq / 24.0,
        (1.0 - torch.cos(theta)) / torch.clamp(theta_sq, min=eps * eps),
    )
    return I + A * K + B * (K @ K)


def so3_log_map(R: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Logarithmic map from SO(3) rotation matrix [..., 3, 3] to axis-angle vector [..., 3]."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = torch.clamp((trace - 1.0) * 0.5, min=-1.0 + eps, max=1.0 - eps)
    theta = torch.acos(cos_theta).unsqueeze(-1)  # [..., 1]

    vee = torch.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        dim=-1,
    )
    small = theta < 1e-4
    scale = torch.where(small, torch.full_like(theta, 0.5), 0.5 * theta / torch.sin(theta))
    return scale * vee


def se3_exp_map(xi: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Exponential map from se(3) twist [..., 6] (v_trans[3], omega_rot[3]) to SE(3) [..., 4, 4]."""
    v = xi[..., :3]
    omega = xi[..., 3:6]
    theta = torch.linalg.norm(omega, dim=-1, keepdim=True).unsqueeze(-1)  # [..., 1, 1]
    theta_sq = theta * theta
    theta_cu = theta_sq * theta

    K = _skew_symmetric(omega)
    I = torch.eye(3, dtype=xi.dtype, device=xi.device).expand_as(K)
    R = so3_exp_map(omega, eps=eps)

    small = theta < eps
    coeff1 = torch.where(
        small,
        0.5 - theta_sq / 24.0,
        (1.0 - torch.cos(theta)) / torch.clamp(theta_sq, min=eps * eps),
    )
    coeff2 = torch.where(
        small,
        1.0 / 6.0 - theta_sq / 120.0,
        (theta - torch.sin(theta)) / torch.clamp(theta_cu, min=eps ** 3),
    )
    V = I + coeff1 * K + coeff2 * (K @ K)
    t = (V @ v.unsqueeze(-1)).squeeze(-1)  # [..., 3]

    batch_shape = xi.shape[:-1]
    T = torch.zeros((*batch_shape, 4, 4), dtype=xi.dtype, device=xi.device)
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T


def se3_pose6d_compose(pose_base: torch.Tensor, residual_twist: torch.Tensor) -> torch.Tensor:
    """Compose 6D pose [pos(3), rotvec(3)] with 6D residual twist via SE(3) exponential map.

    Computes T_cmd = T_base @ exp(hat(residual_twist)) and returns 6D [pos_cmd(3), rotvec_cmd(3)].
    """
    p_base = pose_base[..., :3]
    w_base = pose_base[..., 3:6]
    R_base = so3_exp_map(w_base)

    T_res = se3_exp_map(residual_twist)
    R_res = T_res[..., :3, :3]
    t_res = T_res[..., :3, 3]

    R_cmd = R_base @ R_res
    p_cmd = p_base + (R_base @ t_res.unsqueeze(-1)).squeeze(-1)
    w_cmd = so3_log_map(R_cmd)
    return torch.cat([p_cmd, w_cmd], dim=-1)


# =============================================================================
# Eq. (17): Bounded Residual Accumulation & Action Composition
# =============================================================================


class BoundedResidualAccumulator:
    """Accumulates bounded residual offsets inside each chunk and composes with base actions (Eq. 17).

    At step j inside an action chunk:
        o_{j+1} = clip(o_j + gamma_res * delta_a_j, -B, B)
        x_j^cmd = x_j^{GR00T 2} (+) o_j (or o_{j+1})

    Supports:
    - `mode="euclidean"`: x_j^cmd = x_j^base + o_{j+1} (for joint angles / gripper widths).
    - `mode="se3"`: 6-DoF SE(3) exponential map composition on 6D pose slices + Euclidean on gripper.
    - `mode="hybrid"`: SE(3) composition on specified `se3_slice_starts` (each 6 dims) and Euclidean
      addition on all remaining joint/gripper dimensions.
    """

    def __init__(
        self,
        action_dim: int,
        gamma_res: float = 0.5,
        bound: Union[float, Sequence[float], torch.Tensor] = 0.1,
        composition_mode: str = "euclidean",
        se3_slice_starts: Optional[Sequence[int]] = None,
    ) -> None:
        self.action_dim = int(action_dim)
        self.gamma_res = float(gamma_res)
        self.composition_mode = composition_mode.lower()
        if self.composition_mode not in ("euclidean", "se3", "hybrid"):
            raise ValueError(f"Unsupported composition_mode: {composition_mode}")

        if isinstance(bound, (int, float)):
            self.bound_tensor = torch.full((self.action_dim,), float(bound), dtype=torch.float32)
        elif isinstance(bound, torch.Tensor):
            self.bound_tensor = bound.detach().clone().to(dtype=torch.float32).view(-1)
        else:
            self.bound_tensor = torch.tensor(list(bound), dtype=torch.float32).view(-1)

        if self.bound_tensor.numel() == 1:
            self.bound_tensor = self.bound_tensor.expand(self.action_dim).clone()
        elif self.bound_tensor.numel() != self.action_dim:
            raise ValueError(
                f"Bound dimension {self.bound_tensor.numel()} != action_dim {self.action_dim}"
            )

        if se3_slice_starts is not None:
            self.se3_slice_starts = [int(s) for s in se3_slice_starts]
        elif self.composition_mode == "se3" and self.action_dim >= 6:
            self.se3_slice_starts = [0]
        else:
            self.se3_slice_starts = []

        self._offset: Optional[torch.Tensor] = None

    def reset(
        self,
        batch_size: int = 1,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Reset accumulated residual offset o_0 = 0 at the start of a chunk."""
        self._offset = torch.zeros((batch_size, self.action_dim), dtype=dtype, device=device)
        return self._offset

    def step_offset(
        self,
        delta_a_j: torch.Tensor,
        current_offset: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute Eq. (17) residual update: o_{j+1} = clip(o_j + gamma_res * delta_a_j, -B, B)."""
        if current_offset is None:
            if self._offset is None or self._offset.shape != delta_a_j.shape:
                self._offset = torch.zeros_like(delta_a_j)
            o_j = self._offset
        else:
            o_j = current_offset

        b = self.bound_tensor.to(device=delta_a_j.device, dtype=delta_a_j.dtype)
        while b.ndim < delta_a_j.ndim:
            b = b.unsqueeze(0)

        o_next = torch.clamp(o_j + self.gamma_res * delta_a_j, min=-b, max=b)
        if current_offset is None:
            self._offset = o_next
        return o_next

    def compose(
        self,
        x_base: torch.Tensor,
        offset: torch.Tensor,
    ) -> torch.Tensor:
        """Compose base GR00T 2 action x_j^{GR00T 2} with accumulated offset o_j via (+)."""
        if self.composition_mode == "euclidean" or not self.se3_slice_starts:
            return x_base + offset

        x_cmd = x_base + offset  # default Euclidean for non-SE(3) dims
        for start in self.se3_slice_starts:
            end = start + 6
            if end <= self.action_dim:
                pose_cmd = se3_pose6d_compose(
                    x_base[..., start:end],
                    offset[..., start:end],
                )
                x_cmd = torch.cat(
                    [x_cmd[..., :start], pose_cmd, x_cmd[..., end:]],
                    dim=-1,
                )
        return x_cmd

    def rollout_chunk(
        self,
        x_base_chunk: torch.Tensor,
        delta_a_chunk: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Accumulate residuals across an entire chunk [B, H, D_action] or [H, D_action].

        Returns:
            Tuple of (x_cmd_chunk, offsets_chunk).
        """
        unbatched = x_base_chunk.ndim == 2
        if unbatched:
            x_base_chunk = x_base_chunk.unsqueeze(0)
            delta_a_chunk = delta_a_chunk.unsqueeze(0)

        B, H, D = x_base_chunk.shape
        o_curr = torch.zeros((B, D), dtype=x_base_chunk.dtype, device=x_base_chunk.device)
        offsets_list: List[torch.Tensor] = []
        cmds_list: List[torch.Tensor] = []

        for j in range(H):
            o_curr = self.step_offset(delta_a_chunk[:, j, :], current_offset=o_curr)
            x_cmd_j = self.compose(x_base_chunk[:, j, :], o_curr)
            offsets_list.append(o_curr)
            cmds_list.append(x_cmd_j)

        offsets_chunk = torch.stack(offsets_list, dim=1)
        x_cmd_chunk = torch.stack(cmds_list, dim=1)
        if unbatched:
            return x_cmd_chunk.squeeze(0), offsets_chunk.squeeze(0)
        return x_cmd_chunk, offsets_chunk


# =============================================================================
# Residual Actor, Clipped Double-Q Critic & Representation Extractor
# =============================================================================


class FrozenGR00T2FeatureAssembler(nn.Module):
    """Assembles detached frozen GR00T 2 encoder representations z_j = [z_vis, q_j, a_j^base]."""

    def __init__(
        self,
        vis_dim: int,
        proprio_dim: int,
        action_dim: int,
    ) -> None:
        super().__init__()
        self.vis_dim = int(vis_dim)
        self.proprio_dim = int(proprio_dim)
        self.action_dim = int(action_dim)
        self.total_dim = self.vis_dim + self.proprio_dim + self.action_dim

    def forward(
        self,
        z_vis: torch.Tensor,
        q_j: torch.Tensor,
        a_base_j: torch.Tensor,
    ) -> torch.Tensor:
        """Concatenate detached frozen features into z_j = [sg(z_vis), sg(q_j), sg(a_j^base)]."""
        if z_vis.ndim > 2:
            # Pool spatiotemporal tokens to 1D visual feature vector per batch element
            z_vis_flat = z_vis.detach().reshape(z_vis.shape[0], -1, self.vis_dim).mean(dim=1)
        else:
            z_vis_flat = z_vis.detach()
        q_flat = q_j.detach().reshape(q_j.shape[0], -1)
        a_flat = a_base_j.detach().reshape(a_base_j.shape[0], -1)
        return torch.cat([z_vis_flat, q_flat, a_flat], dim=-1)


class ResidualGaussianActor(nn.Module):
    """Lightweight tanh-squashed Gaussian residual actor pi_phi(delta_a_j | z_j) (Sec. 6.1.2).

    Outputs both:
    - Raw Gaussian mean `mu_phi(z)` (used directly in the Eq. 18 zero-residual prior
      `lambda_0 ||mu_phi(z)||_2^2` and BC term `||(a_base + mu_phi(z)) - a_demo||_2^2`).
    - Sampled tanh-squashed residual `delta_a = max_delta * tanh(u)` with exact Jacobian-corrected
      log-density `log pi_phi(delta_a | z)`.
    """

    def __init__(
        self,
        z_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        max_delta: float = 0.1,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
    ) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.action_dim = int(action_dim)
        self.max_delta = float(max_delta)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        self.trunk = nn.Sequential(
            nn.Linear(self.z_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, self.action_dim)
        self.log_std_head = nn.Linear(hidden_dim, self.action_dim)

        # Initialize residual head near zero so initial policy matches base GR00T 2 policy
        nn.init.uniform_(self.mu_head.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.mu_head.bias)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (mu_phi(z), std_phi(z))."""
        h = self.trunk(z)
        mu = self.mu_head(h)
        log_std = torch.clamp(self.log_std_head(h), self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        return mu, std

    def sample(
        self,
        z: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample residual action delta_a ~ pi_phi(. | z) via reparameterization trick.

        Returns:
            Tuple of (delta_a, log_prob, mu_phi(z)).
        """
        mu, std = self.forward(z)
        if deterministic:
            u = mu
        else:
            eps = torch.randn_like(mu)
            u = mu + std * eps

        tanh_u = torch.tanh(u)
        delta_a = self.max_delta * tanh_u

        # Gaussian log-prob of u minus tanh change-of-variables Jacobian
        var = std * std
        log_prob_u = -0.5 * (((u - mu) ** 2) / var + 2.0 * torch.log(std) + math.log(2.0 * math.pi))
        jacobian = torch.log(torch.clamp(self.max_delta * (1.0 - tanh_u * tanh_u), min=1e-6))
        log_prob = (log_prob_u - jacobian).sum(dim=-1)
        return delta_a, log_prob, mu


class ClippedDoubleQCritic(nn.Module):
    """Clipped Double-Q Critic Ensemble Q_{psi_1}(z, delta_a), Q_{psi_2}(z, delta_a)."""

    def __init__(
        self,
        z_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        in_dim = int(z_dim) + int(action_dim)
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        z: torch.Tensor,
        delta_a: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([z, delta_a], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def min_q(self, z: torch.Tensor, delta_a: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(z, delta_a)
        return torch.minimum(q1, q2)


# =============================================================================
# Eq. (18): 50/50 Online + Demo Replay Buffer & Demonstration-Regularized SAC
# =============================================================================


@dataclass
class ResidualTransition:
    """Single step transition for Residual SAC replay buffers."""

    z: torch.Tensor  # [z_dim] detached GR00T 2 representation [z_vis, q_j, a_j^base]
    a_base: torch.Tensor  # [action_dim] base GR00T 2 action prediction
    delta_a: torch.Tensor  # [action_dim] executed residual action
    reward: float
    next_z: torch.Tensor  # [z_dim]
    done: bool
    a_demo: Optional[torch.Tensor] = None  # [action_dim] target demo action (for D_demo transitions)


class SymmetricReplayMixBuffer:
    """Dual Replay Buffer maintaining D_online and D_demo for 50/50 symmetric batch sampling."""

    def __init__(self, max_capacity: int = 100_000) -> None:
        self.max_capacity = int(max_capacity)
        self.online_buffer: List[ResidualTransition] = []
        self.demo_buffer: List[ResidualTransition] = []

    def add_online(self, transition: ResidualTransition) -> None:
        if len(self.online_buffer) >= self.max_capacity:
            self.online_buffer.pop(0)
        self.online_buffer.append(transition)

    def add_demo(self, transition: ResidualTransition) -> None:
        if transition.a_demo is None:
            transition.a_demo = (transition.a_base + transition.delta_a).detach().clone()
        if len(self.demo_buffer) >= self.max_capacity:
            self.demo_buffer.pop(0)
        self.demo_buffer.append(transition)

    def _collate(
        self,
        items: Sequence[ResidualTransition],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        z = torch.stack([t.z for t in items], dim=0).to(device=device, dtype=torch.float32)
        a_base = torch.stack([t.a_base for t in items], dim=0).to(device=device, dtype=torch.float32)
        delta_a = torch.stack([t.delta_a for t in items], dim=0).to(device=device, dtype=torch.float32)
        rewards = torch.tensor([t.reward for t in items], dtype=torch.float32, device=device)
        next_z = torch.stack([t.next_z for t in items], dim=0).to(device=device, dtype=torch.float32)
        dones = torch.tensor([1.0 if t.done else 0.0 for t in items], dtype=torch.float32, device=device)
        a_demo = torch.stack(
            [t.a_demo if t.a_demo is not None else (t.a_base + t.delta_a) for t in items],
            dim=0,
        ).to(device=device, dtype=torch.float32)
        return {
            "z": z,
            "a_base": a_base,
            "delta_a": delta_a,
            "rewards": rewards,
            "next_z": next_z,
            "dones": dones,
            "a_demo": a_demo,
        }

    def sample_50_50_batch(
        self,
        batch_size: int,
        device: Union[str, torch.device] = "cpu",
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Sample 50% online transitions and 50% offline demonstration transitions.

        Returns:
            Tuple of (combined_batch, online_batch, demo_batch).
        """
        dev = torch.device(device)
        half = max(1, batch_size // 2)
        rem = max(1, batch_size - half)

        if not self.online_buffer and not self.demo_buffer:
            raise RuntimeError("Both online_buffer and demo_buffer are empty")

        online_src = self.online_buffer if self.online_buffer else self.demo_buffer
        demo_src = self.demo_buffer if self.demo_buffer else self.online_buffer

        idx_on = torch.randint(0, len(online_src), (half,)).tolist()
        idx_de = torch.randint(0, len(demo_src), (rem,)).tolist()

        on_items = [online_src[i] for i in idx_on]
        de_items = [demo_src[i] for i in idx_de]

        online_batch = self._collate(on_items, dev)
        demo_batch = self._collate(de_items, dev)
        combined_batch = self._collate(on_items + de_items, dev)
        return combined_batch, online_batch, demo_batch


@dataclass
class ResidualActorLossOutput:
    """Breakdown of the Eq. (18) Demonstration-Regularized SAC Actor Objective."""

    total_loss: torch.Tensor
    sac_term: torch.Tensor
    zero_prior_term: torch.Tensor
    bc_anchor_term: torch.Tensor
    mean_q: float
    mean_log_prob: float


def compute_demo_regularized_actor_loss(
    actor: ResidualGaussianActor,
    critic: ClippedDoubleQCritic,
    z_combined: torch.Tensor,
    z_demo: torch.Tensor,
    a_base_demo: torch.Tensor,
    a_demo_target: torch.Tensor,
    alpha_ent: float = 0.05,
    lambda_0: float = 0.1,
    lambda_bc: float = 1.0,
) -> ResidualActorLossOutput:
    """Compute Eq. (18) Demonstration-Regularized SAC Actor Loss:

        L_actor(phi) = E_{z ~ D_online U D_demo, delta_a ~ pi_phi}[
            alpha_ent * log pi_phi(delta_a | z) - min_m Q_{psi_m}(z, delta_a) + lambda_0 * ||mu_phi(z)||_2^2
        ] + lambda_bc * E_{(z, a_demo) ~ D_demo}[ ||(a_base + mu_phi(z)) - a_demo||_2^2 ]
    """
    delta_a, log_prob, mu_all = actor.sample(z_combined, deterministic=False)
    min_q = critic.min_q(z_combined, delta_a)

    sac_term = (float(alpha_ent) * log_prob - min_q).mean()
    zero_prior_term = float(lambda_0) * mu_all.pow(2).sum(dim=-1).mean()

    mu_demo, _ = actor.forward(z_demo)
    pred_demo_action = a_base_demo + mu_demo
    bc_anchor_term = float(lambda_bc) * (pred_demo_action - a_demo_target).pow(2).sum(dim=-1).mean()

    total_loss = sac_term + zero_prior_term + bc_anchor_term
    return ResidualActorLossOutput(
        total_loss=total_loss,
        sac_term=sac_term,
        zero_prior_term=zero_prior_term,
        bc_anchor_term=bc_anchor_term,
        mean_q=float(min_q.detach().mean().item()),
        mean_log_prob=float(log_prob.detach().mean().item()),
    )


class OnlineResidualSACTrainer:
    """Complete Trainer for Online Residual SAC (Sec. 6.1.2 & F.1.2, Eqs. 17-18)."""

    def __init__(
        self,
        z_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        max_delta: float = 0.1,
        gamma_res: float = 0.5,
        residual_bound: float = 0.1,
        composition_mode: str = "euclidean",
        se3_slice_starts: Optional[Sequence[int]] = None,
        discount_gamma: float = 0.99,
        polyak_tau: float = 0.005,
        alpha_ent: float = 0.05,
        lambda_0: float = 0.1,
        lambda_bc: float = 1.0,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.z_dim = int(z_dim)
        self.action_dim = int(action_dim)
        self.discount_gamma = float(discount_gamma)
        self.polyak_tau = float(polyak_tau)
        self.alpha_ent = float(alpha_ent)
        self.lambda_0 = float(lambda_0)
        self.lambda_bc = float(lambda_bc)

        self.actor = ResidualGaussianActor(
            z_dim=self.z_dim,
            action_dim=self.action_dim,
            hidden_dim=hidden_dim,
            max_delta=max_delta,
        ).to(self.device)

        self.critic = ClippedDoubleQCritic(
            z_dim=self.z_dim,
            action_dim=self.action_dim,
            hidden_dim=hidden_dim,
        ).to(self.device)

        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        for p in self.target_critic.parameters():
            p.requires_grad = False

        self.accumulator = BoundedResidualAccumulator(
            action_dim=self.action_dim,
            gamma_res=gamma_res,
            bound=residual_bound,
            composition_mode=composition_mode,
            se3_slice_starts=se3_slice_starts,
        )
        self.replay_buffer = SymmetricReplayMixBuffer()

        self.actor_optimizer = torch.optim.AdamW(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.AdamW(self.critic.parameters(), lr=critic_lr)

    @torch.no_grad()
    def _update_target_critic(self) -> None:
        for param, target_param in zip(self.critic.parameters(), self.target_critic.parameters()):
            target_param.data.mul_(1.0 - self.polyak_tau).add_(self.polyak_tau * param.data)

    def update_step(self, batch_size: int = 32) -> Dict[str, float]:
        """Sample 50% online + 50% demo transitions and update Double-Q Critic and Eq. (18) Actor."""
        combined, _, demo = self.replay_buffer.sample_50_50_batch(
            batch_size=batch_size,
            device=self.device,
        )

        # 1. Critic TD update
        with torch.no_grad():
            next_delta_a, next_log_prob, _ = self.actor.sample(combined["next_z"], deterministic=False)
            target_min_q = self.target_critic.min_q(combined["next_z"], next_delta_a)
            td_target = combined["rewards"] + (1.0 - combined["dones"]) * self.discount_gamma * (
                target_min_q - self.alpha_ent * next_log_prob
            )

        q1, q2 = self.critic(combined["z"], combined["delta_a"])
        critic_loss = F.mse_loss(q1, td_target) + F.mse_loss(q2, td_target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # 2. Eq. (18) Actor update (freeze critic gradients during actor pass)
        for p in self.critic.parameters():
            p.requires_grad = False

        self.actor_optimizer.zero_grad()
        actor_out = compute_demo_regularized_actor_loss(
            actor=self.actor,
            critic=self.critic,
            z_combined=combined["z"],
            z_demo=demo["z"],
            a_base_demo=demo["a_base"],
            a_demo_target=demo["a_demo"],
            alpha_ent=self.alpha_ent,
            lambda_0=self.lambda_0,
            lambda_bc=self.lambda_bc,
        )
        actor_out.total_loss.backward()
        self.actor_optimizer.step()

        for p in self.critic.parameters():
            p.requires_grad = True

        # 3. Polyak target network update
        self._update_target_critic()

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_out.total_loss.item()),
            "sac_term": float(actor_out.sac_term.item()),
            "zero_prior_term": float(actor_out.zero_prior_term.item()),
            "bc_anchor_term": float(actor_out.bc_anchor_term.item()),
            "mean_q": actor_out.mean_q,
            "mean_log_prob": actor_out.mean_log_prob,
        }
