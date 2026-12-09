"""Online SAC Residual RL for Real-World Adaptation (Sec. 3.3 & App. F.1.2, Eqs. 17-18).

Implements:
- Detached frozen GR00T 2 representation extractor producing
  `z_j = [z_vis, q_j, a_j^base, o_j]` (including accumulated residual offset `o_j` per App. F.1.2 p. 87).
- Lightweight tanh-squashed Gaussian residual actor `pi_phi(delta_a_j | z_j)` and configurable
  ensemble critic `Q_{psi_1..M}` (`num_critics >= 2`, `mean_q` for Eq. 18 `Q_bar_psi` and
  `min_q` for conservative TD targets) with Polyak target networks and optional learnable
  entropy temperature (`log_alpha`).
- Exact SO(3) / SE(3) Lie algebra utilities (`so3_exp_map`, `so3_log_map`, `se3_exp_map`,
  `se3_pose6d_compose`) with exact Taylor small-angle branch (`theta < 1e-4`) and exact
  symmetric-matrix axis recovery near `theta ~ pi`.
- Eq. (17): Bounded Residual Accumulation & SE(3) / Euclidean Action Composition wired directly
  into `OnlineResidualSACTrainer` rollout, target composition, and replay observations:
      `o_{j+1} = clip(o_j + gamma_res * delta_scale * a_j, -B, B)`
      `x_j^cmd = x_j^{GR00T 2} (+) o_{j+1}`
- Eq. (18): Demonstration-Regularized SAC Actor Objective with 50/50 online + offline
  demonstration replay mixing (`collections.deque` O(1) buffers) applying BOTH the zero-residual
  prior and BC anchor strictly on the **squashed** actor mean `a_mean_squashed = max_delta * tanh(mu)`:
      `L_actor(phi) = E_{z ~ D_RL, a_tilde ~ pi_phi}[alpha * log pi_phi(a_tilde | z) - lambda_Q * Q_bar(z, a_tilde)]`
                    `+ lambda_0 * E_{z ~ D_RL}[ ||mu_squashed(z)||_2^2 ]`
                    `+ lambda_bc * E_{(z, a_demo) ~ D^+}[ ||(a_base + mu_squashed(z)) - a_demo||_2^2 ]`
"""

from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# SE(3) & SO(3) Lie Algebra Utilities for Eq. (17) Pose Composition
# =============================================================================


def _skew_symmetric(omega: torch.Tensor) -> torch.Tensor:
    """Map 3D angular velocity vector `[..., 3]` to 3x3 skew-symmetric matrix `[..., 3, 3]`."""
    wx, wy, wz = omega[..., 0], omega[..., 1], omega[..., 2]
    zeros = torch.zeros_like(wx)
    row0 = torch.stack([zeros, -wz, wy], dim=-1)
    row1 = torch.stack([wz, zeros, -wx], dim=-1)
    row2 = torch.stack([-wy, wx, zeros], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def so3_exp_map(omega: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Rodrigues' formula exponential map from `so(3)` `[..., 3]` to `SO(3)` `[..., 3, 3]`."""
    theta = torch.linalg.norm(omega, dim=-1, keepdim=True).unsqueeze(-1)  # [..., 1, 1]
    K = _skew_symmetric(omega)
    I = torch.eye(3, dtype=omega.dtype, device=omega.device).expand_as(K)

    theta_sq = theta * theta
    small = theta < eps
    A = torch.where(small, 1.0 - theta_sq / 6.0, torch.sin(theta) / torch.clamp(theta, min=eps))
    B = torch.where(
        small,
        0.5 - theta_sq / 24.0,
        (1.0 - torch.cos(theta)) / torch.clamp(theta_sq, min=eps * eps),
    )
    return I + A * K + B * (K @ K)


def so3_log_map(R: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Exact logarithmic map from `SO(3)` `[..., 3, 3]` to axis-angle vector `[..., 3]`.

    Handles all three regimes cleanly without `acos` clamping bias:
      1. Small angles (`theta < 1e-4`): exact Taylor series `0.5 * (1 + theta^2 / 6) * vee`.
      2. General angles (`1e-4 <= theta < pi - 1e-3`): `(0.5 * theta / sin(theta)) * vee`.
      3. Near-`pi` singularity (`theta >= pi - 1e-3`): extracts unit axis `u` from the
         largest-diagonal column of `(R - cos(theta)*I) / (1 - cos(theta)) = u u^T` and
         aligns sign with `vee = 2 sin(theta) u`.
    """
    orig_dtype = R.dtype
    R_work = R.to(dtype=torch.float64)

    trace = R_work[..., 0, 0] + R_work[..., 1, 1] + R_work[..., 2, 2]
    vee = torch.stack(
        [
            R_work[..., 2, 1] - R_work[..., 1, 2],
            R_work[..., 0, 2] - R_work[..., 2, 0],
            R_work[..., 1, 0] - R_work[..., 0, 1],
        ],
        dim=-1,
    )  # 2 * sin(theta) * u

    vee_norm = torch.linalg.norm(vee, dim=-1)  # 2 * sin(theta) >= 0
    sin_theta = 0.5 * vee_norm
    cos_theta = 0.5 * (trace - 1.0)
    # Exact atan2 avoids acos clamping error near 0 AND near pi!
    theta = torch.atan2(sin_theta, cos_theta)  # [...,], in [0, pi]
    theta_u = theta.unsqueeze(-1)  # [..., 1]

    # Branch 1: Small angle Taylor expansion (theta < 1e-4)
    small = theta < 1e-4
    taylor_scale = 0.5 * (1.0 + (theta_u * theta_u) / 6.0)
    w_small = taylor_scale * vee

    # Branch 2: General interior angle
    safe_sin = torch.where(sin_theta.abs() > eps, sin_theta, torch.ones_like(sin_theta))
    w_general = (0.5 * theta_u / safe_sin.unsqueeze(-1)) * vee

    # Branch 3: Near theta ~ pi (theta >= pi - 1e-2): use symmetric part 0.5*(R + R^T)
    # which cancels sin(theta)*[u]_x identically, yielding exact u u^T!
    near_pi = theta >= (math.pi - 1e-2)
    if bool(near_pi.any().item()):
        eye3 = torch.eye(3, dtype=R_work.dtype, device=R_work.device).expand_as(R_work)
        R_sym = 0.5 * (R_work + R_work.transpose(-1, -2))
        denom_pi = torch.clamp(1.0 - cos_theta, min=1e-6).unsqueeze(-1).unsqueeze(-1)
        B_mat = (R_sym - cos_theta.unsqueeze(-1).unsqueeze(-1) * eye3) / denom_pi
        diag = torch.diagonal(B_mat, dim1=-2, dim2=-1)  # [..., 3]
        best_col = torch.argmax(diag, dim=-1)  # [...]
        # Gather column `best_col` of B_mat: [..., 3]
        col_idx = best_col.unsqueeze(-1).unsqueeze(-1).expand(*R_work.shape[:-2], 3, 1)
        u_raw = torch.gather(B_mat, dim=-1, index=col_idx).squeeze(-1)
        u_norm = torch.linalg.norm(u_raw, dim=-1, keepdim=True).clamp_min(1e-12)
        u = u_raw / u_norm

        # Resolve +/- u sign ambiguity using vee = 2 sin(theta) u whenever sin(theta) > 0
        dot_vee = (u * vee).sum(dim=-1, keepdim=True)
        flip = (vee_norm.unsqueeze(-1) > 1e-7) & (dot_vee < 0.0)
        u = torch.where(flip, -u, u)
        w_pi = theta_u * u
    else:
        w_pi = w_general

    w = torch.where(small.unsqueeze(-1), w_small, torch.where(near_pi.unsqueeze(-1), w_pi, w_general))
    return w.to(dtype=orig_dtype)


def se3_exp_map(xi: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Exponential map from `se(3)` twist `[..., 6]` (`v_trans[3], omega_rot[3]`) to `SE(3)` `[..., 4, 4]`."""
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
        (theta - torch.sin(theta)) / torch.clamp(theta_cu, min=eps**3),
    )
    V = I + coeff1 * K + coeff2 * (K @ K)
    t = (V @ v.unsqueeze(-1)).squeeze(-1)

    batch_shape = xi.shape[:-1]
    T = torch.zeros((*batch_shape, 4, 4), dtype=xi.dtype, device=xi.device)
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T


def se3_pose6d_compose(pose_base: torch.Tensor, residual_twist: torch.Tensor) -> torch.Tensor:
    """Compose 6D pose `[pos(3), rotvec(3)]` with 6D residual twist via SE(3) exponential map.

    Computes `T_cmd = T_base @ exp(hat(residual_twist))` and returns `[pos_cmd(3), rotvec_cmd(3)]`.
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
    """Accumulates bounded residual offsets and composes with GR00T 2 targets (Eq. 17).

    At control step `j`:
        `o_{j+1} = clip(o_j + gamma_res * delta_scale * a_j, -B, B)`
        `x_j^cmd = x_j^{GR00T 2} (+) o_{j+1}` (or `o_j`)
    """

    def __init__(
        self,
        action_dim: int,
        gamma_res: float = 0.5,
        bound: Union[float, Sequence[float], torch.Tensor] = 0.1,
        composition_mode: str = "euclidean",
        se3_slice_starts: Optional[Sequence[int]] = None,
        delta_scale: float = 1.0,
    ) -> None:
        self.action_dim = int(action_dim)
        self.gamma_res = float(gamma_res)
        self.delta_scale = float(delta_scale)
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

    @property
    def current_offset(self) -> Optional[torch.Tensor]:
        return self._offset

    def reset(
        self,
        batch_size: int = 1,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Reset accumulated residual offset `o_0 = 0` at the start of a chunk/stage."""
        self._offset = torch.zeros((batch_size, self.action_dim), dtype=dtype, device=device)
        return self._offset

    def step_offset(
        self,
        delta_a_j: torch.Tensor,
        current_offset: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute Eq. (17) residual update: `o_{j+1} = clip(o_j + gamma_res * delta_scale * delta_a_j, -B, B)`."""
        if current_offset is None:
            if self._offset is None or self._offset.shape != delta_a_j.shape or self._offset.device != delta_a_j.device:
                self._offset = torch.zeros_like(delta_a_j)
            o_j = self._offset
        else:
            o_j = current_offset

        b = self.bound_tensor.to(device=delta_a_j.device, dtype=delta_a_j.dtype)
        while b.ndim < delta_a_j.ndim:
            b = b.unsqueeze(0)

        o_next = torch.clamp(o_j + (self.gamma_res * self.delta_scale) * delta_a_j, min=-b, max=b)
        if current_offset is None:
            self._offset = o_next.detach()
        return o_next

    def compose(
        self,
        x_base: torch.Tensor,
        offset: torch.Tensor,
    ) -> torch.Tensor:
        """Compose base GR00T 2 target `x_j^{GR00T 2}` with accumulated offset `o_j` via `(+)`."""
        if self.composition_mode == "euclidean" or not self.se3_slice_starts:
            return x_base + offset

        x_cmd = x_base + offset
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
        """Accumulate residuals across an entire chunk `[B, H, D_action]` or `[H, D_action]`."""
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
# Residual Actor, Ensemble Q Critic & Representation Extractor
# =============================================================================


class FrozenGR00T2FeatureAssembler(nn.Module):
    """Assembles detached frozen GR00T 2 representations `z_j = [z_vis, q_j, a_j^base (, o_j)]`."""

    def __init__(
        self,
        vis_dim: int,
        proprio_dim: int,
        action_dim: int,
        offset_dim: int = 0,
    ) -> None:
        super().__init__()
        self.vis_dim = int(vis_dim)
        self.proprio_dim = int(proprio_dim)
        self.action_dim = int(action_dim)
        self.offset_dim = int(offset_dim)
        self.total_dim = self.vis_dim + self.proprio_dim + self.action_dim + self.offset_dim

    def forward(
        self,
        z_vis: torch.Tensor,
        q_j: torch.Tensor,
        a_base_j: torch.Tensor,
        o_j: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Concatenate detached frozen features into `z_j` (optionally including offset `o_j`)."""
        if z_vis.ndim > 2:
            z_vis_flat = z_vis.detach().reshape(z_vis.shape[0], -1, self.vis_dim).mean(dim=1)
        else:
            z_vis_flat = z_vis.detach()
        q_flat = q_j.detach().reshape(q_j.shape[0], -1)
        a_flat = a_base_j.detach().reshape(a_base_j.shape[0], -1)
        parts = [z_vis_flat, q_flat, a_flat]
        if o_j is not None:
            parts.append(o_j.detach().reshape(o_j.shape[0], -1))
        elif self.offset_dim > 0:
            parts.append(torch.zeros((q_flat.shape[0], self.offset_dim), device=q_flat.device, dtype=q_flat.dtype))
        return torch.cat(parts, dim=-1)


class ResidualGaussianActor(nn.Module):
    """Lightweight tanh-squashed Gaussian residual actor `pi_phi(delta_a_j | z_j)` (App. F.1.2).

    CRITICAL FIX (Eq. 18):
      Exposes `squashed_mean(z) = max_delta * tanh(mu_raw(z))` matching the exact executed
      residual action scale, used for BOTH the zero-residual prior `lambda_0 ||mu_squashed||^2`
      and the BC anchor `lambda_bc ||(a_base + mu_squashed) - a_demo||^2`!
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

        nn.init.uniform_(self.mu_head.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.mu_head.bias)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return raw pre-tanh Gaussian parameters `(mu_raw(z), std(z))`."""
        h = self.trunk(z)
        mu = self.mu_head(h)
        log_std = torch.clamp(self.log_std_head(h), self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        return mu, std

    def squashed_mean(self, z: torch.Tensor) -> torch.Tensor:
        """Return executed-scale squashed mean `a_mean = max_delta * tanh(mu_raw(z))`."""
        mu_raw, _ = self.forward(z)
        return self.max_delta * torch.tanh(mu_raw)

    def sample(
        self,
        z: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample residual action `delta_a ~ pi_phi(. | z)` via reparameterization trick.

        Returns:
            Tuple of `(delta_a, log_prob, mu_squashed)` where `mu_squashed = max_delta * tanh(mu_raw)`.
        """
        mu_raw, std = self.forward(z)
        mu_squashed = self.max_delta * torch.tanh(mu_raw)

        if deterministic:
            u = mu_raw
        else:
            eps = torch.randn_like(mu_raw)
            u = mu_raw + std * eps

        tanh_u = torch.tanh(u)
        delta_a = self.max_delta * tanh_u

        var = std * std
        log_prob_u = -0.5 * (((u - mu_raw) ** 2) / var + 2.0 * torch.log(std) + math.log(2.0 * math.pi))
        jacobian = torch.log(torch.clamp(self.max_delta * (1.0 - tanh_u * tanh_u), min=1e-6))
        log_prob = (log_prob_u - jacobian).sum(dim=-1)
        return delta_a, log_prob, mu_squashed


class EnsembleQCritic(nn.Module):
    """Configurable Ensemble Q-Critic `Q_{psi_1..M}(z, delta_a)` (`num_critics >= 2`, App. F.1.2).

    Provides both:
      - `mean_q(z, delta_a)`: ensemble mean `Q_bar_psi` used in Eq. (18) actor objective.
      - `min_q(z, delta_a)`: conservative minimum across critics for TD target bootstrapping.
      - Backwards-compatible `q1` and `q2` attributes and tuple `forward()`.
    """

    def __init__(
        self,
        z_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_critics: int = 2,
    ) -> None:
        super().__init__()
        self.num_critics = max(2, int(num_critics))
        in_dim = int(z_dim) + int(action_dim)
        self.critics = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(self.num_critics)
            ]
        )

    @property
    def q1(self) -> nn.Module:
        return self.critics[0]

    @property
    def q2(self) -> nn.Module:
        return self.critics[1]

    def all_q(self, z: torch.Tensor, delta_a: torch.Tensor) -> torch.Tensor:
        """Return stacked Q-values `[num_critics, B]`."""
        x = torch.cat([z, delta_a], dim=-1)
        return torch.stack([net(x).squeeze(-1) for net in self.critics], dim=0)

    def forward(
        self,
        z: torch.Tensor,
        delta_a: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        """Return tuple `(q_1, q_2, ..., q_M)` (exact 2-tuple when `num_critics == 2`)."""
        x = torch.cat([z, delta_a], dim=-1)
        return tuple(net(x).squeeze(-1) for net in self.critics)

    def min_q(self, z: torch.Tensor, delta_a: torch.Tensor) -> torch.Tensor:
        return self.all_q(z, delta_a).min(dim=0).values

    def mean_q(self, z: torch.Tensor, delta_a: torch.Tensor) -> torch.Tensor:
        return self.all_q(z, delta_a).mean(dim=0)


# Backwards-compatible canonical class name
ClippedDoubleQCritic = EnsembleQCritic


# =============================================================================
# Eq. (18): O(1) Deque 50/50 Online + Demo Replay Buffer & Demo-Regularized SAC
# =============================================================================


@dataclass
class ResidualTransition:
    """Single step transition for Residual SAC replay buffers (including optional offset `o_j`)."""

    z: torch.Tensor  # [z_dim] detached GR00T 2 representation
    a_base: torch.Tensor  # [action_dim] base GR00T 2 action prediction
    delta_a: torch.Tensor  # [action_dim] executed residual action
    reward: float
    next_z: torch.Tensor  # [z_dim]
    done: bool
    a_demo: Optional[torch.Tensor] = None  # [action_dim] target demo action (for D_demo)
    offset: Optional[torch.Tensor] = None  # [action_dim] accumulated offset o_j (App. F.1.2)
    next_offset: Optional[torch.Tensor] = None  # [action_dim] updated offset o_{j+1}
    x_cmd: Optional[torch.Tensor] = None  # [action_dim] composed target x_base (+) o_{j+1}


class SymmetricReplayMixBuffer:
    """Dual `O(1)` Deque Replay Buffer maintaining `D_online` and `D_demo` for 50/50 batch sampling."""

    def __init__(self, max_capacity: int = 100_000) -> None:
        self.max_capacity = max(1, int(max_capacity))
        self.online_buffer: Deque[ResidualTransition] = deque(maxlen=self.max_capacity)
        self.demo_buffer: Deque[ResidualTransition] = deque(maxlen=self.max_capacity)

    def add_online(self, transition: ResidualTransition) -> None:
        self.online_buffer.append(transition)

    def add_demo(self, transition: ResidualTransition) -> None:
        if transition.a_demo is None:
            transition.a_demo = (transition.a_base + transition.delta_a).detach().clone()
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
        offset = torch.stack(
            [t.offset if t.offset is not None else torch.zeros_like(t.delta_a) for t in items],
            dim=0,
        ).to(device=device, dtype=torch.float32)
        next_offset = torch.stack(
            [t.next_offset if t.next_offset is not None else torch.zeros_like(t.delta_a) for t in items],
            dim=0,
        ).to(device=device, dtype=torch.float32)
        x_cmd = torch.stack(
            [t.x_cmd if t.x_cmd is not None else (t.a_base + t.delta_a) for t in items],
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
            "offset": offset,
            "next_offset": next_offset,
            "x_cmd": x_cmd,
        }

    def sample_50_50_batch(
        self,
        batch_size: int,
        device: Union[str, torch.device] = "cpu",
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Sample 50% online transitions and 50% offline demonstration transitions."""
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
    critic: EnsembleQCritic,
    z_combined: torch.Tensor,
    z_demo: torch.Tensor,
    a_base_demo: torch.Tensor,
    a_demo_target: torch.Tensor,
    alpha_ent: Union[float, torch.Tensor] = 0.05,
    lambda_0: float = 0.1,
    lambda_bc: float = 1.0,
    lambda_q: float = 1.0,
    critic_reduction: str = "mean",
) -> ResidualActorLossOutput:
    """Compute exact Eq. (18) Demonstration-Regularized SAC Actor Loss on SQUASHED means:

        `mu_sq(z) = max_delta * tanh(mu_raw(z))`
        `L_actor(phi) = E[alpha * log pi(a_tilde | z) - lambda_Q * Q_bar(z, a_tilde)]`
                      `+ lambda_0 * E[ ||mu_sq(z)||_2^2 ]`
                      `+ lambda_bc * E_{D^+}[ ||(a_base + mu_sq(z)) - a_demo||_2^2 ]`
    """
    delta_a, log_prob, mu_all_squashed = actor.sample(z_combined, deterministic=False)
    if critic_reduction == "min":
        q_val = critic.min_q(z_combined, delta_a)
    else:
        q_val = critic.mean_q(z_combined, delta_a)

    alpha_val = alpha_ent.detach() if isinstance(alpha_ent, torch.Tensor) else float(alpha_ent)
    sac_term = (alpha_val * log_prob - float(lambda_q) * q_val).mean()

    # CRITICAL FIX: Apply BOTH zero-prior and BC anchor on squashed mean `max_delta * tanh(mu)`!
    zero_prior_term = float(lambda_0) * mu_all_squashed.pow(2).sum(dim=-1).mean()

    mu_demo_squashed = actor.squashed_mean(z_demo)
    pred_demo_action = a_base_demo + mu_demo_squashed
    bc_anchor_term = float(lambda_bc) * (pred_demo_action - a_demo_target).pow(2).sum(dim=-1).mean()

    total_loss = sac_term + zero_prior_term + bc_anchor_term
    return ResidualActorLossOutput(
        total_loss=total_loss,
        sac_term=sac_term,
        zero_prior_term=zero_prior_term,
        bc_anchor_term=bc_anchor_term,
        mean_q=float(q_val.detach().mean().item()),
        mean_log_prob=float(log_prob.detach().mean().item()),
    )


class OnlineResidualSACTrainer:
    """Complete Trainer for Online Residual SAC (Sec. 3.3 & App. F.1.2, Eqs. 17-18).

    Features:
      - Wired `BoundedResidualAccumulator` (Eq. 17) across rollout (`act_step`, `rollout_chunk`),
        target composition `x_cmd = x_base (+) o_j`, and replay observations (`include_offset_in_obs`).
      - Exact squashed-mean Eq. (18) BC anchor and zero-residual prior (no 10x scale bug!).
      - Configurable ensemble critic (`num_critics >= 2`), optional learnable entropy temperature
        (`auto_alpha=True`), gradient clipping, and `O(1)` deque replay buffers.
    """

    def __init__(
        self,
        z_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        max_delta: float = 0.1,
        gamma_res: float = 0.5,
        delta_scale: float = 1.0,
        residual_bound: float = 0.1,
        composition_mode: str = "euclidean",
        se3_slice_starts: Optional[Sequence[int]] = None,
        num_critics: int = 2,
        discount_gamma: float = 0.99,
        polyak_tau: float = 0.005,
        alpha_ent: float = 0.05,
        auto_alpha: bool = False,
        target_entropy: Optional[float] = None,
        alpha_lr: float = 3e-4,
        lambda_q: float = 1.0,
        lambda_0: float = 0.1,
        lambda_bc: float = 1.0,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        max_grad_norm: float = 1.0,
        include_offset_in_obs: bool = False,
        critic_reduction: str = "mean",
        replay_capacity: int = 100_000,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.z_dim = int(z_dim)
        self.action_dim = int(action_dim)
        self.include_offset_in_obs = bool(include_offset_in_obs)
        self.effective_obs_dim = self.z_dim + (self.action_dim if self.include_offset_in_obs else 0)
        self.num_critics = max(2, int(num_critics))
        self.discount_gamma = float(discount_gamma)
        self.polyak_tau = float(polyak_tau)
        self.auto_alpha = bool(auto_alpha)
        self.target_entropy = (
            float(target_entropy) if target_entropy is not None else -float(self.action_dim)
        )
        self.lambda_q = float(lambda_q)
        self.lambda_0 = float(lambda_0)
        self.lambda_bc = float(lambda_bc)
        self.max_grad_norm = float(max_grad_norm)
        self.critic_reduction = str(critic_reduction).strip().lower()

        self.log_alpha = nn.Parameter(
            torch.tensor(math.log(max(float(alpha_ent), 1e-6)), dtype=torch.float32, device=self.device),
            requires_grad=self.auto_alpha,
        )
        self.alpha_optimizer: Optional[torch.optim.Optimizer] = (
            torch.optim.AdamW([self.log_alpha], lr=alpha_lr) if self.auto_alpha else None
        )

        self.actor = ResidualGaussianActor(
            z_dim=self.effective_obs_dim,
            action_dim=self.action_dim,
            hidden_dim=hidden_dim,
            max_delta=max_delta,
        ).to(self.device)

        self.critic = EnsembleQCritic(
            z_dim=self.effective_obs_dim,
            action_dim=self.action_dim,
            hidden_dim=hidden_dim,
            num_critics=self.num_critics,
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
            delta_scale=delta_scale,
        )
        self.replay_buffer = SymmetricReplayMixBuffer(max_capacity=replay_capacity)

        self.actor_optimizer = torch.optim.AdamW(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.AdamW(self.critic.parameters(), lr=critic_lr)

    @property
    def alpha_ent(self) -> float:
        return float(self.log_alpha.detach().exp().item())

    def _augment_obs(self, z: torch.Tensor, offset: Optional[torch.Tensor]) -> torch.Tensor:
        """Append accumulated offset `o_j` to observation `z_j` when `include_offset_in_obs=True`."""
        if not self.include_offset_in_obs:
            return z
        if offset is None:
            offset = torch.zeros((*z.shape[:-1], self.action_dim), dtype=z.dtype, device=z.device)
        else:
            offset = offset.to(device=z.device, dtype=z.dtype)
        return torch.cat([z, offset], dim=-1)

    def reset_chunk(self, batch_size: int = 1) -> torch.Tensor:
        """Reset `BoundedResidualAccumulator` to `o_0 = 0` at the start of a precision stage/chunk."""
        return self.accumulator.reset(batch_size=batch_size, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def act_step(
        self,
        z: torch.Tensor,
        x_base: torch.Tensor,
        deterministic: bool = False,
        current_offset: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Execute one Eq. (17) residual step: sample `delta_a`, accumulate `o_{j+1}`, compose `x_cmd`."""
        z_t = z.to(device=self.device, dtype=torch.float32)
        x_b = x_base.to(device=self.device, dtype=torch.float32)
        unbatched = z_t.ndim == 1
        if unbatched:
            z_t = z_t.unsqueeze(0)
            x_b = x_b.unsqueeze(0)

        if current_offset is None:
            if (
                self.accumulator.current_offset is None
                or self.accumulator.current_offset.shape != x_b.shape
                or self.accumulator.current_offset.device != self.device
            ):
                o_prev = self.accumulator.reset(batch_size=x_b.shape[0], device=self.device, dtype=x_b.dtype)
            else:
                o_prev = self.accumulator.current_offset.clone()
        else:
            o_prev = current_offset.to(device=self.device, dtype=x_b.dtype)
            if o_prev.ndim == 1:
                o_prev = o_prev.unsqueeze(0)

        obs_in = self._augment_obs(z_t, o_prev)
        delta_a, log_prob, mu_sq = self.actor.sample(obs_in, deterministic=deterministic)
        o_next = self.accumulator.step_offset(
            delta_a, current_offset=None if current_offset is None else o_prev
        )
        x_cmd = self.accumulator.compose(x_b, o_next)

        if unbatched:
            return {
                "delta_a": delta_a.squeeze(0),
                "offset_prev": o_prev.squeeze(0),
                "offset_next": o_next.squeeze(0),
                "x_cmd": x_cmd.squeeze(0),
                "log_prob": log_prob.squeeze(0),
                "mu_squashed": mu_sq.squeeze(0),
            }
        return {
            "delta_a": delta_a,
            "offset_prev": o_prev,
            "offset_next": o_next,
            "x_cmd": x_cmd,
            "log_prob": log_prob,
            "mu_squashed": mu_sq,
        }

    @torch.no_grad()
    def rollout_chunk(
        self,
        z_chunk: torch.Tensor,
        x_base_chunk: torch.Tensor,
        deterministic: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Roll out residual actor + Eq. (17) accumulator across an entire horizon `[B, H, ...]`."""
        unbatched = z_chunk.ndim == 2
        z_seq = z_chunk.unsqueeze(0) if unbatched else z_chunk
        x_seq = x_base_chunk.unsqueeze(0) if unbatched else x_base_chunk
        B, H, _ = z_seq.shape
        self.reset_chunk(batch_size=B)

        deltas, offsets, cmds = [], [], []
        for j in range(H):
            step_out = self.act_step(z_seq[:, j, :], x_seq[:, j, :], deterministic=deterministic)
            deltas.append(step_out["delta_a"])
            offsets.append(step_out["offset_next"])
            cmds.append(step_out["x_cmd"])

        delta_t = torch.stack(deltas, dim=1)
        offset_t = torch.stack(offsets, dim=1)
        cmd_t = torch.stack(cmds, dim=1)
        if unbatched:
            return {
                "delta_a": delta_t.squeeze(0),
                "offsets": offset_t.squeeze(0),
                "x_cmd": cmd_t.squeeze(0),
            }
        return {"delta_a": delta_t, "offsets": offset_t, "x_cmd": cmd_t}

    def record_transition(
        self,
        z: torch.Tensor,
        a_base: torch.Tensor,
        delta_a: torch.Tensor,
        reward: float,
        next_z: torch.Tensor,
        done: bool,
        offset: Optional[torch.Tensor] = None,
        next_offset: Optional[torch.Tensor] = None,
        x_cmd: Optional[torch.Tensor] = None,
        is_demo: bool = False,
        a_demo: Optional[torch.Tensor] = None,
    ) -> None:
        """Store a transition (including accumulated offsets `o_j`, `o_{j+1}` and `x_cmd`)."""
        tr = ResidualTransition(
            z=z.detach().clone(),
            a_base=a_base.detach().clone(),
            delta_a=delta_a.detach().clone(),
            reward=float(reward),
            next_z=next_z.detach().clone(),
            done=bool(done),
            a_demo=a_demo.detach().clone() if a_demo is not None else None,
            offset=offset.detach().clone() if offset is not None else None,
            next_offset=next_offset.detach().clone() if next_offset is not None else None,
            x_cmd=x_cmd.detach().clone() if x_cmd is not None else None,
        )
        if is_demo:
            self.replay_buffer.add_demo(tr)
        else:
            self.replay_buffer.add_online(tr)

    @torch.no_grad()
    def _update_target_critic(self) -> None:
        for param, target_param in zip(self.critic.parameters(), self.target_critic.parameters()):
            target_param.data.mul_(1.0 - self.polyak_tau).add_(self.polyak_tau * param.data)

    def update_step(self, batch_size: int = 32) -> Dict[str, float]:
        """Sample 50% online + 50% demo transitions and update Ensemble Critic, Eq. (18) Actor, and Alpha."""
        combined, _, demo = self.replay_buffer.sample_50_50_batch(
            batch_size=batch_size,
            device=self.device,
        )

        obs_combined = self._augment_obs(combined["z"], combined["offset"])
        obs_next = self._augment_obs(combined["next_z"], combined["next_offset"])
        obs_demo = self._augment_obs(demo["z"], demo["offset"])
        alpha_detached = self.log_alpha.detach().exp()

        # 1. Ensemble Critic TD update (all M critics trained against conservative min-Q bootstrap target)
        with torch.no_grad():
            next_delta_a, next_log_prob, _ = self.actor.sample(obs_next, deterministic=False)
            target_min_q = self.target_critic.min_q(obs_next, next_delta_a)
            td_target = combined["rewards"] + (1.0 - combined["dones"]) * self.discount_gamma * (
                target_min_q - alpha_detached * next_log_prob
            )

        q_preds = self.critic.all_q(obs_combined, combined["delta_a"])  # [M, B]
        critic_loss = (q_preds - td_target.unsqueeze(0)).pow(2).mean(dim=1).sum()

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        if self.max_grad_norm > 0.0:
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()

        # 2. Eq. (18) Actor update on squashed mean `max_delta * tanh(mu)` (freeze critic params)
        for p in self.critic.parameters():
            p.requires_grad = False

        self.actor_optimizer.zero_grad()
        actor_out = compute_demo_regularized_actor_loss(
            actor=self.actor,
            critic=self.critic,
            z_combined=obs_combined,
            z_demo=obs_demo,
            a_base_demo=demo["a_base"],
            a_demo_target=demo["a_demo"],
            alpha_ent=alpha_detached,
            lambda_0=self.lambda_0,
            lambda_bc=self.lambda_bc,
            lambda_q=self.lambda_q,
            critic_reduction=self.critic_reduction,
        )
        actor_out.total_loss.backward()
        if self.max_grad_norm > 0.0:
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()

        for p in self.critic.parameters():
            p.requires_grad = True

        # 3. Optional learnable entropy temperature update (SAC automatic alpha tuning)
        alpha_loss_val = 0.0
        if self.auto_alpha and self.alpha_optimizer is not None:
            with torch.no_grad():
                _, log_p_alpha, _ = self.actor.sample(obs_combined, deterministic=False)
            alpha_loss = -(self.log_alpha.exp() * (log_p_alpha + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            alpha_loss_val = float(alpha_loss.item())

        # 4. Polyak target network update
        self._update_target_critic()

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_out.total_loss.item()),
            "sac_term": float(actor_out.sac_term.item()),
            "zero_prior_term": float(actor_out.zero_prior_term.item()),
            "bc_anchor_term": float(actor_out.bc_anchor_term.item()),
            "alpha_ent": self.alpha_ent,
            "alpha_loss": alpha_loss_val,
            "mean_q": actor_out.mean_q,
            "mean_log_prob": actor_out.mean_log_prob,
        }
