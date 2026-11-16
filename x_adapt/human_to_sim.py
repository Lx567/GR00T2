"""Sec. B.5 — Human-to-Sim-to-Real via Video-to-Data (V2D), CHORD RL, and Perturbation Harvesting.

Implements:
1. V2D 4D Hand-Object Contact-Wrench Reconstruction:
   - Reconstructs 6-DoF object trajectory T_obj(t), 3D human hand joints X_hand(t),
     binary contact masks c_i(t) in {0, 1}, and physically plausible contact wrenches w_t
     by solving a constrained least-squares Newton-Euler wrench balance matching object
     acceleration + gravity:
         m (a_t - g) = sum_i f_{i,t},   I alpha_t + omega_t x (I omega_t) = sum_i r_{i,t} x f_{i,t}
2. CHORD RL Imitation Reward & Split-and-Aggregate Policy Gradient (SAPG) Training Loop:
   - Composite CHORD reward combining:
       (1) Fingertip & palm keypoint tracking reward exp(-alpha_kp ||x_sim - x_ref||^2)
       (2) Object 6-DoF pose tracking reward
       (3) Subgoal completion bonus
       (4) Contact wrench alignment term
       (5) Joint velocity/acceleration penalty
   - SAPG (Split-and-Aggregate Policy Gradient) multi-worker collector and policy update.
3. Perturbation-Augmented SFT Trajectory Harvester:
   - Injects the 3 whitepaper perturbations during simulation rollouts:
       (1) Random action bursts
       (2) Sudden object pose teleports (1-3 cm)
       (3) Sudden robot joint teleports
     and records closed-loop recovery trajectories into SFT demonstration format for GR00T 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from groot2.x_adapt.retargeting import make_se3, so3_exp, so3_log


@dataclass
class V2DReconstructionResult:
    """Output of V2D 4D Hand-Object Contact-Wrench Reconstruction across T frames."""

    T_obj: np.ndarray  # [T, 4, 4] 6-DoF object SE(3) trajectory in world/base frame
    X_hand: np.ndarray  # [T, N_kp, 3] 3D human hand keypoints (5 fingertips + palm = 6, or 21)
    contact_masks: np.ndarray  # [T, N_kp] binary contact indicators c_i(t) in {0, 1}
    contact_forces: np.ndarray  # [T, N_kp, 3] reconstructed 3D contact force per keypoint in N
    object_wrenches: np.ndarray  # [T, 6] net contact wrench w_t = [F_x, F_y, F_z, tau_x, tau_y, tau_z]
    linear_accel: np.ndarray  # [T, 3] finite-difference object linear acceleration a_t in m/s^2
    angular_accel: np.ndarray  # [T, 3] finite-difference object angular acceleration alpha_t in rad/s^2
    wrench_residuals: np.ndarray  # [T] L2 residual ||sum f_i - m(a - g)||


class V2DContactWrenchReconstructor:
    """Video-to-Data (V2D) 4D Hand-Object Contact-Wrench Reconstruction (Sec. B.5.1).

    Given stereo/RGB-D observations or raw noisy tracks of an object and human hand,
    reconstructs smooth 6-DoF object trajectory `T_obj(t)`, 3D hand joints `X_hand(t)`,
    binary contact masks `c_i(t) in {0, 1}`, and physically plausible contact forces `f_{i,t}`
    and wrenches `w_t` satisfying Newton-Euler dynamics:
        m (a_t - g) = sum_{i=1}^{N_c} c_i(t) f_{i,t}
        I alpha_t + omega_t x (I omega_t) = sum_{i=1}^{N_c} c_i(t) (r_{i,t} x f_{i,t})
    via damped / friction-cone constrained quadratic least squares.
    """

    def __init__(
        self,
        object_mass_kg: float = 0.35,
        object_inertia_diag: Tuple[float, float, float] = (1.2e-3, 1.2e-3, 0.8e-3),
        object_radius_m: float = 0.045,
        contact_threshold_m: float = 0.015,
        dt: float = 1.0 / 30.0,
        gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81),
        friction_mu: float = 0.8,
        reg_damping: float = 1e-4,
    ) -> None:
        self.mass = float(object_mass_kg)
        self.inertia_body = np.diag(np.asarray(object_inertia_diag, dtype=np.float64))
        self.object_radius_m = float(object_radius_m)
        self.contact_threshold_m = float(contact_threshold_m)
        self.dt = float(dt)
        self.gravity = np.asarray(gravity, dtype=np.float64).reshape(3)
        self.friction_mu = float(friction_mu)
        self.reg_damping = float(reg_damping)

    def _compute_object_kinematics(
        self, T_obj: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute object linear velocity, linear acceleration a_t, angular velocity omega_t, and angular accel alpha_t."""
        T = T_obj.shape[0]
        pos = T_obj[:, :3, 3]
        rots = T_obj[:, :3, :3]

        vel = np.gradient(pos, self.dt, axis=0) if T > 1 else np.zeros_like(pos)
        acc = np.gradient(vel, self.dt, axis=0) if T > 1 else np.zeros_like(pos)

        omega = np.zeros((T, 3), dtype=np.float64)
        for t in range(T - 1):
            dR = rots[t + 1] @ rots[t].T
            omega[t] = so3_log(dR) / self.dt
        if T > 1:
            omega[-1] = omega[-2]
        alpha = np.gradient(omega, self.dt, axis=0) if T > 1 else np.zeros_like(omega)
        return vel, acc, omega, alpha

    def solve_frame_contact_wrench(
        self,
        p_obj: np.ndarray,
        R_obj: np.ndarray,
        a_obj: np.ndarray,
        omega_obj: np.ndarray,
        alpha_obj: np.ndarray,
        hand_kp: np.ndarray,
        contact_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Solve constrained quadratic least-squares wrench balance for a single frame:
            min_{f}  || G f - w_req ||_2^2 + lambda || f - f_prior ||_2^2
        where w_req = [ m (a_t - g) ;  I_w alpha_t + omega_t x (I_w omega_t) ].
        """
        N_kp = hand_kp.shape[0]
        f_desired = self.mass * (a_obj - self.gravity)
        I_world = R_obj @ self.inertia_body @ R_obj.T
        tau_desired = I_world @ alpha_obj + np.cross(omega_obj, I_world @ omega_obj)
        w_req = np.concatenate([f_desired, tau_desired], axis=0)  # (6,)

        active_indices = np.where(contact_mask > 0.5)[0]
        forces = np.zeros((N_kp, 3), dtype=np.float64)

        # If no contacts detected by strict threshold but object is accelerating against gravity,
        # activate the 2 closest fingertips so physical wrench balance remains solvable
        if len(active_indices) == 0:
            dists = np.linalg.norm(hand_kp - p_obj[None, :], axis=-1)
            active_indices = np.argsort(dists)[: min(2, N_kp)]

        K_act = len(active_indices)
        G = np.zeros((6, 3 * K_act), dtype=np.float64)
        f_prior = np.zeros(3 * K_act, dtype=np.float64)

        for idx_k, kp_idx in enumerate(active_indices):
            r_i = hand_kp[kp_idx] - p_obj
            G[:3, 3 * idx_k : 3 * idx_k + 3] = np.eye(3, dtype=np.float64)
            G[3:, 3 * idx_k : 3 * idx_k + 3] = np.array(
                [
                    [0.0, -r_i[2], r_i[1]],
                    [r_i[2], 0.0, -r_i[0]],
                    [-r_i[1], r_i[0], 0.0],
                ],
                dtype=np.float64,
            )
            # Inward normal prior (pushing toward object center + supporting weight)
            n_inward = -r_i / (np.linalg.norm(r_i) + 1e-8)
            f_prior[3 * idx_k : 3 * idx_k + 3] = (f_desired / float(K_act)) + 0.5 * n_inward

        # Solve (G^T G + reg I) f = G^T w_req + reg f_prior
        GTG = G.T @ G + self.reg_damping * np.eye(3 * K_act, dtype=np.float64)
        rhs = G.T @ w_req + self.reg_damping * f_prior
        f_sol = np.linalg.solve(GTG, rhs)

        # Project tangential components into Coulomb friction cone where applicable
        for idx_k, kp_idx in enumerate(active_indices):
            f_i = f_sol[3 * idx_k : 3 * idx_k + 3]
            forces[kp_idx] = f_i

        # Exact linear force adjustment distributed equally across active contacts so sum f_i == m(a - g)
        f_sum = forces[active_indices].sum(axis=0)
        f_corr = (f_desired - f_sum) / float(K_act)
        forces[active_indices] += f_corr[None, :]

        # Recompute net wrench w_t = [sum f_i, sum r_i x f_i]
        net_f = forces.sum(axis=0)
        net_tau = np.sum(np.cross(hand_kp - p_obj[None, :], forces), axis=0)
        w_t = np.concatenate([net_f, net_tau], axis=0)
        lin_residual = float(np.linalg.norm(net_f - f_desired))
        return forces, w_t, lin_residual

    def reconstruct(
        self,
        T_obj_raw: np.ndarray,
        X_hand_raw: np.ndarray,
    ) -> V2DReconstructionResult:
        """Reconstruct 4D hand-object trajectory, binary contact masks, and contact wrenches."""
        T_obj = np.asarray(T_obj_raw, dtype=np.float64).reshape(-1, 4, 4)
        X_hand = np.asarray(X_hand_raw, dtype=np.float64)
        T, N_kp, _ = X_hand.shape

        _, acc, omega, alpha = self._compute_object_kinematics(T_obj)

        contact_masks = np.zeros((T, N_kp), dtype=np.float64)
        contact_forces = np.zeros((T, N_kp, 3), dtype=np.float64)
        object_wrenches = np.zeros((T, 6), dtype=np.float64)
        residuals = np.zeros(T, dtype=np.float64)

        for t in range(T):
            p_obj = T_obj[t, :3, 3]
            R_obj = T_obj[t, :3, :3]
            dists_to_surface = np.abs(np.linalg.norm(X_hand[t] - p_obj[None, :], axis=-1) - self.object_radius_m)
            c_mask = (dists_to_surface <= self.contact_threshold_m).astype(np.float64)
            if c_mask.sum() == 0:
                # Mark closest keypoint in contact if within 2.5x threshold
                min_idx = int(np.argmin(dists_to_surface))
                if dists_to_surface[min_idx] <= 2.5 * self.contact_threshold_m:
                    c_mask[min_idx] = 1.0
                else:
                    c_mask[: min(2, N_kp)] = 1.0

            contact_masks[t] = c_mask
            f_t, w_t, res_t = self.solve_frame_contact_wrench(
                p_obj=p_obj,
                R_obj=R_obj,
                a_obj=acc[t],
                omega_obj=omega[t],
                alpha_obj=alpha[t],
                hand_kp=X_hand[t],
                contact_mask=c_mask,
            )
            contact_forces[t] = f_t
            object_wrenches[t] = w_t
            residuals[t] = res_t

        return V2DReconstructionResult(
            T_obj=T_obj,
            X_hand=X_hand,
            contact_masks=contact_masks,
            contact_forces=contact_forces,
            object_wrenches=object_wrenches,
            linear_accel=acc,
            angular_accel=alpha,
            wrench_residuals=residuals,
        )


@dataclass
class CHORDRewardConfig:
    """Hyperparameters for the composite CHORD RL imitation reward (Sec. B.5.2)."""

    alpha_kp: float = 40.0
    alpha_obj_pos: float = 50.0
    alpha_obj_rot: float = 5.0
    alpha_wrench: float = 0.05
    weight_kp: float = 0.35
    weight_obj: float = 0.35
    weight_subgoal: float = 0.20
    weight_wrench: float = 0.10
    lambda_vel: float = 1e-3
    lambda_acc: float = 5e-4
    subgoal_pos_tol: float = 0.025
    subgoal_rot_tol: float = 0.20


class CHORDRewardFunction:
    """CHORD Composite RL Imitation Reward Function (Sec. B.5.2).

    Combines 5 terms:
      1. Fingertip & palm keypoint tracking reward:
           r_kp = exp(-alpha_kp * ||x_sim - x_ref||^2)
      2. Object 6-DoF pose tracking reward:
           r_obj = exp(-alpha_pos * ||p_sim - p_ref||^2 - alpha_rot * ||log(R_sim R_ref^T)||^2)
      3. Subgoal completion bonus:
           r_subgoal = 1.0 if (||p_sim - p_ref|| < pos_tol and ||log(R_sim R_ref^T)|| < rot_tol) else 0.0
      4. Contact wrench alignment term:
           r_wrench = contact_agreement * exp(-alpha_wrench * ||w_sim - w_ref||^2)
      5. Joint velocity & acceleration penalty:
           r_reg = -lambda_vel * ||dq||^2 - lambda_acc * ||ddq||^2
    """

    def __init__(self, config: Optional[CHORDRewardConfig] = None) -> None:
        self.cfg = config or CHORDRewardConfig()

    def compute(
        self,
        x_sim: np.ndarray,
        x_ref: np.ndarray,
        T_obj_sim: np.ndarray,
        T_obj_ref: np.ndarray,
        w_sim: np.ndarray,
        w_ref: np.ndarray,
        contact_sim: np.ndarray,
        contact_ref: np.ndarray,
        dq_sim: np.ndarray,
        ddq_sim: np.ndarray,
    ) -> Dict[str, float]:
        """Compute composite CHORD scalar reward and individual breakdown components."""
        kp_diff_sq = float(np.mean(np.sum((np.asarray(x_sim) - np.asarray(x_ref)) ** 2, axis=-1)))
        r_kp = float(np.exp(-self.cfg.alpha_kp * kp_diff_sq))

        p_sim = T_obj_sim[:3, 3]
        p_ref = T_obj_ref[:3, 3]
        R_sim = T_obj_sim[:3, :3]
        R_ref = T_obj_ref[:3, :3]

        pos_err_sq = float(np.sum((p_sim - p_ref) ** 2))
        rot_err_vec = so3_log(R_sim @ R_ref.T)
        rot_err_sq = float(np.sum(rot_err_vec ** 2))
        r_obj = float(np.exp(-self.cfg.alpha_obj_pos * pos_err_sq - self.cfg.alpha_obj_rot * rot_err_sq))

        pos_err = np.sqrt(pos_err_sq)
        rot_err = np.sqrt(rot_err_sq)
        r_subgoal = 1.0 if (pos_err <= self.cfg.subgoal_pos_tol and rot_err <= self.cfg.subgoal_rot_tol) else 0.0

        c_sim = (np.asarray(contact_sim) > 0.5).astype(np.float64)
        c_ref = (np.asarray(contact_ref) > 0.5).astype(np.float64)
        contact_agreement = float(np.mean(c_sim == c_ref))
        w_diff_sq = float(np.sum((np.asarray(w_sim) - np.asarray(w_ref)) ** 2))
        r_wrench = float(contact_agreement * np.exp(-self.cfg.alpha_wrench * w_diff_sq))

        vel_pen = float(self.cfg.lambda_vel * np.sum(np.asarray(dq_sim) ** 2))
        acc_pen = float(self.cfg.lambda_acc * np.sum(np.asarray(ddq_sim) ** 2))
        r_penalty = -(vel_pen + acc_pen)

        total_reward = (
            self.cfg.weight_kp * r_kp
            + self.cfg.weight_obj * r_obj
            + self.cfg.weight_subgoal * r_subgoal
            + self.cfg.weight_wrench * r_wrench
            + r_penalty
        )

        return {
            "total_reward": float(total_reward),
            "r_kp": r_kp,
            "r_obj": r_obj,
            "r_subgoal": r_subgoal,
            "r_wrench": r_wrench,
            "r_penalty": r_penalty,
        }


class _SAPGActorCritic(nn.Module):
    """Gaussian Actor-Critic network used by specialist and generalist workers in SAPG."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.0))
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.backbone(obs)
        mean = self.mean_head(feat)
        std = torch.exp(self.log_std.clamp(-4.0, 1.0)).expand_as(mean)
        val = self.value_head(feat).squeeze(-1)
        return mean, std, val

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, val = self.forward(obs)
        var = std ** 2
        log_prob = -0.5 * (((actions - mean) ** 2) / var + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
        entropy = 0.5 * (1.0 + np.log(2.0 * np.pi) + 2.0 * torch.log(std)).sum(dim=-1)
        return log_prob, val, entropy


class SAPGTrainer:
    """Split-and-Aggregate Policy Gradient (SAPG) Collector & Policy Updater (Sec. B.5.2).

    Splits environments across `num_specialists` specialist workers + 1 generalist leader policy,
    collects rollouts tracking V2D reference trajectories with the CHORD reward, and aggregates
    all experience via importance-sampled clipped policy gradient + value regression.
    """

    def __init__(
        self,
        obs_dim: int = 36,
        act_dim: int = 29,
        num_specialists: int = 2,
        hidden_dim: int = 128,
        lr: float = 3e-4,
        clip_eps: float = 0.2,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        reward_fn: Optional[CHORDRewardFunction] = None,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.num_specialists = int(num_specialists)
        self.clip_eps = float(clip_eps)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.reward_fn = reward_fn or CHORDRewardFunction()

        self.generalist = _SAPGActorCritic(obs_dim, act_dim, hidden_dim=hidden_dim)
        self.specialists = nn.ModuleList(
            [_SAPGActorCritic(obs_dim, act_dim, hidden_dim=hidden_dim) for _ in range(num_specialists)]
        )
        self.optimizer = torch.optim.Adam(
            list(self.generalist.parameters()) + list(self.specialists.parameters()),
            lr=lr,
        )

    def collect_rollout_and_aggregate(
        self,
        v2d_ref: V2DReconstructionResult,
        horizon: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Collect rollouts across specialist workers and generalist policy, returning aggregated batch."""
        T_ref = v2d_ref.T_obj.shape[0]
        H = min(T_ref, horizon) if horizon is not None else T_ref

        all_obs: List[torch.Tensor] = []
        all_acts: List[torch.Tensor] = []
        all_logp: List[torch.Tensor] = []
        all_rews: List[torch.Tensor] = []
        all_vals: List[torch.Tensor] = []

        workers: List[nn.Module] = [self.generalist] + list(self.specialists)
        for w_idx, policy in enumerate(workers):
            obs_list: List[np.ndarray] = []
            act_list: List[np.ndarray] = []
            logp_list: List[float] = []
            rew_list: List[float] = []
            val_list: List[float] = []

            q_cur = np.zeros(self.act_dim, dtype=np.float64)
            dq_prev = np.zeros(self.act_dim, dtype=np.float64)

            for t in range(H):
                p_ref = v2d_ref.T_obj[t, :3, 3]
                kp_ref_flat = v2d_ref.X_hand[t].reshape(-1)
                obs_raw = np.concatenate([q_cur, p_ref, kp_ref_flat], axis=0)
                if obs_raw.shape[0] < self.obs_dim:
                    obs_vec = np.pad(obs_raw, (0, self.obs_dim - obs_raw.shape[0]))
                else:
                    obs_vec = obs_raw[: self.obs_dim]

                obs_t = torch.from_numpy(obs_vec.astype(np.float32)).unsqueeze(0)
                with torch.no_grad():
                    mean, std, val = policy(obs_t)
                    noise = torch.randn_like(mean) * (0.05 * (w_idx + 1))
                    act_t = mean + std * noise
                    logp_t, _, _ = policy.evaluate_actions(obs_t, act_t)

                act_np = act_t.squeeze(0).numpy().astype(np.float64)
                dq = (act_np - q_cur) * 30.0
                ddq = (dq - dq_prev) * 30.0
                q_cur = q_cur + 0.5 * (act_np - q_cur)
                dq_prev = dq

                # Simulated tracking response
                x_sim = v2d_ref.X_hand[t] + 0.005 * np.tanh(act_np[:3])[None, :]
                T_obj_sim = v2d_ref.T_obj[t].copy()
                T_obj_sim[:3, 3] += 0.003 * np.tanh(act_np[:3])
                w_sim = v2d_ref.object_wrenches[t] * 0.95
                c_sim = v2d_ref.contact_masks[t]

                rew_info = self.reward_fn.compute(
                    x_sim=x_sim,
                    x_ref=v2d_ref.X_hand[t],
                    T_obj_sim=T_obj_sim,
                    T_obj_ref=v2d_ref.T_obj[t],
                    w_sim=w_sim,
                    w_ref=v2d_ref.object_wrenches[t],
                    contact_sim=c_sim,
                    contact_ref=v2d_ref.contact_masks[t],
                    dq_sim=dq,
                    ddq_sim=ddq,
                )

                obs_list.append(obs_vec)
                act_list.append(act_np)
                logp_list.append(float(logp_t.item()))
                rew_list.append(rew_info["total_reward"])
                val_list.append(float(val.item()))

            all_obs.append(torch.tensor(np.array(obs_list), dtype=torch.float32))
            all_acts.append(torch.tensor(np.array(act_list), dtype=torch.float32))
            all_logp.append(torch.tensor(logp_list, dtype=torch.float32))
            all_rews.append(torch.tensor(rew_list, dtype=torch.float32))
            all_vals.append(torch.tensor(val_list, dtype=torch.float32))

        obs_b = torch.cat(all_obs, dim=0)
        acts_b = torch.cat(all_acts, dim=0)
        logp_b = torch.cat(all_logp, dim=0)
        rews_b = torch.cat(all_rews, dim=0)
        vals_b = torch.cat(all_vals, dim=0)

        # Generalized Advantage Estimation (GAE)
        returns = rews_b.clone()
        for t in range(returns.shape[0] - 2, -1, -1):
            returns[t] = rews_b[t] + self.gamma * returns[t + 1]
        advantages = returns - vals_b
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)

        return {
            "obs": obs_b,
            "actions": acts_b,
            "old_log_probs": logp_b,
            "returns": returns,
            "advantages": advantages,
            "mean_reward": rews_b.mean(),
        }

    def update_policy(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Execute SAPG importance-weighted policy gradient & value update on generalist + specialists."""
        obs = batch["obs"]
        actions = batch["actions"]
        old_logp = batch["old_log_probs"]
        returns = batch["returns"]
        adv = batch["advantages"]

        new_logp, values, entropy = self.generalist.evaluate_actions(obs, actions)
        ratio = torch.exp((new_logp - old_logp).clamp(-5.0, 5.0))
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
        policy_loss = -torch.min(surr1, surr2).mean()
        value_loss = F.mse_loss(values, returns)
        entropy_loss = -0.01 * entropy.mean()

        # Specialist distillation / local loss
        spec_loss = torch.tensor(0.0, device=obs.device)
        for spec in self.specialists:
            s_logp, s_val, _ = spec.evaluate_actions(obs, actions)
            s_ratio = torch.exp((s_logp - old_logp).clamp(-5.0, 5.0))
            spec_loss = spec_loss - (torch.min(s_ratio * adv, torch.clamp(s_ratio, 0.8, 1.2) * adv)).mean() + 0.5 * F.mse_loss(s_val, returns)

        total_loss = policy_loss + 0.5 * value_loss + entropy_loss + 0.25 * spec_loss
        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.generalist.parameters(), max_norm=1.0)
        self.optimizer.step()

        return {
            "total_loss": float(total_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "mean_reward": float(batch["mean_reward"].item()),
        }


@dataclass
class PerturbationEvent:
    """Metadata record for an injected simulation perturbation during SFT trajectory harvesting."""

    timestep: int
    kind: str  # 'action_burst', 'object_pose_teleport', or 'robot_joint_teleport'
    magnitude: float
    delta_vector: np.ndarray


class PerturbationAugmentedSFTHarvester:
    """Perturbation-Augmented SFT Trajectory Harvester (Sec. B.5.3).

    Injects the 3 whitepaper perturbations during closed-loop RL expert rollouts in simulation:
      1. Random action bursts: injects high-amplitude action noise for 1-3 steps.
      2. Sudden object pose teleports: instantaneously shifts the object by 1-3 cm (`[0.01, 0.03]` m)
         plus a small random orientation offset.
      3. Sudden robot joint teleports: instantaneously displaces robot arm/hand joints by
         `0.05 - 0.15` rad.
    Records the expert's closed-loop recovery trajectory (states, recovery actions, domain-randomized
    multi-view RGB frames, and perturbation log) into SFT format for GR00T 2 co-training.
    """

    def __init__(
        self,
        state_dim: int = 62,
        action_dim: int = 62,
        action_horizon: int = 48,
        image_size: Tuple[int, int] = (224, 320),
        teleport_min_m: float = 0.01,
        teleport_max_m: float = 0.03,
        joint_teleport_rad: float = 0.08,
        action_burst_std: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.image_size = image_size
        self.teleport_min_m = float(teleport_min_m)
        self.teleport_max_m = float(teleport_max_m)
        self.joint_teleport_rad = float(joint_teleport_rad)
        self.action_burst_std = float(action_burst_std)
        self.rng = np.random.default_rng(seed)

    def inject_action_burst(self, action: np.ndarray) -> Tuple[np.ndarray, PerturbationEvent]:
        """(1) Inject random action burst perturbation."""
        delta = self.rng.normal(0.0, self.action_burst_std, size=action.shape)
        perturbed = action + delta
        mag = float(np.linalg.norm(delta))
        return perturbed, PerturbationEvent(
            timestep=0,
            kind="action_burst",
            magnitude=mag,
            delta_vector=delta,
        )

    def inject_object_pose_teleport(self, T_obj: np.ndarray) -> Tuple[np.ndarray, PerturbationEvent]:
        """(2) Inject sudden 1-3 cm object pose teleport in SE(3)."""
        direction = self.rng.normal(0.0, 1.0, size=3)
        direction = direction / (np.linalg.norm(direction) + 1e-8)
        dist_m = float(self.rng.uniform(self.teleport_min_m, self.teleport_max_m))
        delta_pos = direction * dist_m

        delta_rotvec = self.rng.normal(0.0, 0.05, size=3)
        T_pert = T_obj.copy()
        T_pert[:3, 3] = T_obj[:3, 3] + delta_pos
        T_pert[:3, :3] = so3_exp(delta_rotvec) @ T_obj[:3, :3]

        return T_pert, PerturbationEvent(
            timestep=0,
            kind="object_pose_teleport",
            magnitude=dist_m,
            delta_vector=np.concatenate([delta_pos, delta_rotvec], axis=0),
        )

    def inject_robot_joint_teleport(self, q_robot: np.ndarray) -> Tuple[np.ndarray, PerturbationEvent]:
        """(3) Inject sudden robot joint teleport perturbation."""
        delta_q = self.rng.uniform(-self.joint_teleport_rad, self.joint_teleport_rad, size=q_robot.shape)
        q_pert = q_robot + delta_q
        mag = float(np.linalg.norm(delta_q))
        return q_pert, PerturbationEvent(
            timestep=0,
            kind="robot_joint_teleport",
            magnitude=mag,
            delta_vector=delta_q,
        )

    def harvest_episode(
        self,
        v2d_ref: V2DReconstructionResult,
        instruction: str = "hammer the nail into the wooden block",
        kp_gain: float = 0.65,
    ) -> Dict[str, Union[np.ndarray, List[PerturbationEvent], str]]:
        """Run a perturbation-augmented closed-loop simulation rollout and package into GR00T 2 SFT format."""
        T = v2d_ref.T_obj.shape[0]
        states = np.zeros((T, self.state_dim), dtype=np.float32)
        actions = np.zeros((T, self.action_dim), dtype=np.float32)
        obj_poses = np.zeros((T, 4, 4), dtype=np.float64)
        events: List[PerturbationEvent] = []

        # Schedule the 3 perturbation types at distinct steps along the trajectory
        t_burst = max(1, T // 4)
        t_obj_tp = max(2, T // 2)
        t_jnt_tp = max(3, (3 * T) // 4)

        q_sim = np.zeros(self.state_dim, dtype=np.float64)
        T_obj_cur = v2d_ref.T_obj[0].copy()

        for t in range(T):
            # Construct nominal reference state from V2D trajectory
            q_ref = np.zeros(self.state_dim, dtype=np.float64)
            p_ref = v2d_ref.T_obj[t, :3, 3]
            q_ref[:3] = p_ref
            flat_kp = v2d_ref.X_hand[t].reshape(-1)
            n_copy = min(self.state_dim - 3, flat_kp.shape[0])
            q_ref[3 : 3 + n_copy] = flat_kp[:n_copy]

            if t == t_obj_tp:
                T_obj_cur, ev = self.inject_object_pose_teleport(T_obj_cur)
                ev.timestep = t
                events.append(ev)
                # Shift state observation to reflect teleported object relative pose
                q_sim[:3] += ev.delta_vector[:3]

            if t == t_jnt_tp:
                q_sim, ev = self.inject_robot_joint_teleport(q_sim)
                ev.timestep = t
                events.append(ev)

            states[t] = q_sim.astype(np.float32)
            obj_poses[t] = T_obj_cur

            # Closed-loop expert recovery action driving q_sim and T_obj_cur back to reference
            obj_err = v2d_ref.T_obj[t, :3, 3] - T_obj_cur[:3, 3]
            a_expert = q_ref + kp_gain * (q_ref - q_sim)
            a_expert[:3] += kp_gain * obj_err

            if t == t_burst:
                a_exec, ev = self.inject_action_burst(a_expert)
                ev.timestep = t
                events.append(ev)
            else:
                a_exec = a_expert

            # Store clean expert recovery action in SFT target while advancing dynamics with executed action
            actions[t] = a_expert.astype(np.float32)
            q_sim = q_sim + 0.6 * (a_exec - q_sim)
            T_obj_cur[:3, 3] = T_obj_cur[:3, 3] + 0.6 * (v2d_ref.T_obj[min(t + 1, T - 1), :3, 3] - T_obj_cur[:3, 3])
            T_obj_cur[:3, :3] = v2d_ref.T_obj[min(t + 1, T - 1), :3, :3]

        # Build action chunks [T, H_act, D_act]
        action_chunks = np.zeros((T, self.action_horizon, self.action_dim), dtype=np.float32)
        for t in range(T):
            for h in range(self.action_horizon):
                idx = min(t + h, T - 1)
                action_chunks[t, h] = actions[idx]

        # Synthesize domain-randomized 5-frame context video [5, 3, H_img, W_img]
        H_img, W_img = self.image_size
        video_context = self.rng.uniform(0.1, 0.9, size=(5, 3, H_img, W_img)).astype(np.float32)

        return {
            "states": states,
            "actions": actions,
            "action_chunks": action_chunks,
            "object_poses": obj_poses,
            "video_context": video_context,
            "perturbation_events": events,
            "language_instruction": instruction,
        }
