"""Sec. B.5 — Human-to-Sim-to-Real via Video-to-Data (V2D), CHORD RL, and Perturbation Harvesting.

Implements:
1. V2D 4D Hand-Object Contact-Wrench Reconstruction (Sec. B.5.1):
   - Reconstructs 6-DoF object trajectory T_obj(t), 3D human hand joints X_hand(t),
     strict distance-threshold binary contact masks c_i(t) in {0, 1}, optional OBB/sphere
     penetration surface projection (aligned with NVIDIA video_to_data/retarget/object_collision.py),
     and physically valid contact forces/wrenches via convex SLSQP optimization enforcing:
       * Unilateral normal contact force: f_{n,i} >= 0
       * Exact Coulomb friction cone:    ||f_{t,i}||_2 <= mu * f_{n,i}
       * Simultaneous 6D Newton-Euler force & torque balance:
           sum_i f_i = m (a_t - g),   sum_i (p_i - p_com) x f_i = I alpha_t + omega_t x (I omega_t)
     Accurately reports BOTH `force_residuals` and `torque_residuals` (and combined 6D `wrench_residuals`).
2. Real MuJoCo Articulated Hand-Object Physics Environment (`MuJoCoHumanToSimEnv`):
   - Real MuJoCo 3.7 rigid-body contact dynamics, gravity, friction cones, articulated palm +
     5 fingers with collision fingertips, and graspable rigid object.
   - Real physical perturbations (random action bursts, 1-3 cm SE(3) object pose teleports,
     robot joint teleports) + offscreen MuJoCo RGB rendering with visual domain randomization
     (lighting, object/hand/table materials, camera pose jitter) and projective fallback.
3. CHORD RL Imitation Reward & Split-and-Aggregate Policy Gradient (SAPG) Trainer (Sec. B.5.2):
   - Exact behavior distribution log-probs (zero sampling/evaluation mismatch).
   - Real per-worker Generalized Advantage Estimation (GAE with `self.gae_lambda`) strictly
     resetting at every worker/episode boundary (zero cross-worker leakage).
   - Per-specialist PPO importance ratios computed with each specialist's own `old_log_probs`,
     and off-policy IS aggregation for the generalist leader.
   - Gradient clipping across BOTH generalist and all specialist parameters.
4. Perturbation-Augmented SFT Trajectory Harvester (Sec. B.5.3):
   - Runs real MuJoCo closed-loop recovery rollouts under all 3 perturbations, outputting
     62-D Dexter states, recovery action chunks, and domain-randomized 5-frame RGB context videos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize

from groot2.x_adapt.retargeting import (
    make_se3,
    pack_dexter_62d_state,
    pose_to_9d_ortho,
    so3_exp,
    so3_log,
)

try:
    import mujoco  # type: ignore[import-untyped]

    _HAS_MUJOCO = True
except Exception:
    mujoco = None
    _HAS_MUJOCO = False


def _orthonormal_tangent_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Construct right-handed orthonormal tangent vectors (t1, t2) perpendicular to unit normal n."""
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    t1 = ref - float(np.dot(ref, n)) * n
    t1 = t1 / max(float(np.linalg.norm(t1)), 1e-12)
    t2 = np.cross(n, t1)
    t2 = t2 / max(float(np.linalg.norm(t2)), 1e-12)
    return t1, t2


def _project_onto_coulomb_cone(f_n: float, f_t: np.ndarray, mu: float) -> Tuple[float, np.ndarray]:
    """Exact Euclidean projection onto the 3D Second-Order Coulomb Friction Cone:
        K_mu = { (f_n, f_t) in R x R^2 : f_n >= 0, ||f_t||_2 <= mu * f_n }.
    """
    r = float(np.linalg.norm(f_t))
    if f_n >= 0.0 and r <= mu * f_n:
        return float(f_n), f_t.copy()
    if mu <= 1e-12:
        return max(0.0, float(f_n)), np.zeros(2, dtype=np.float64)
    if r <= -f_n / mu:
        return 0.0, np.zeros(2, dtype=np.float64)
    alpha = (f_n + mu * r) / (1.0 + mu * mu)
    if alpha <= 0.0 or r <= 1e-15:
        return max(0.0, float(alpha)), np.zeros(2, dtype=np.float64)
    return float(alpha), f_t * ((mu * alpha) / r)


@dataclass
class V2DReconstructionResult:
    """Output of V2D 4D Hand-Object Contact-Wrench Reconstruction across T frames."""

    T_obj: np.ndarray  # [T, 4, 4] 6-DoF object SE(3) trajectory in world/base frame
    X_hand: np.ndarray  # [T, N_kp, 3] 3D human hand keypoints (5 fingertips + palm = 6, or 21)
    contact_masks: np.ndarray  # [T, N_kp] strict distance-threshold binary contacts c_i(t) in {0, 1}
    contact_forces: np.ndarray  # [T, N_kp, 3] reconstructed 3D contact force per keypoint in N
    object_wrenches: np.ndarray  # [T, 6] net contact wrench w_t = [F_x, F_y, F_z, tau_x, tau_y, tau_z]
    linear_accel: np.ndarray  # [T, 3] finite-difference object linear acceleration a_t in m/s^2
    angular_accel: np.ndarray  # [T, 3] finite-difference object angular acceleration alpha_t in rad/s^2
    wrench_residuals: np.ndarray  # [T] combined 6D L2 wrench residual ||w_t - w_req||_2
    force_residuals: np.ndarray  # [T] linear force residual ||sum f_i - m(a - g)||_2 (N)
    torque_residuals: np.ndarray  # [T] angular torque residual ||sum r_i x f_i - tau_req||_2 (N*m)


class V2DContactWrenchReconstructor:
    """Video-to-Data (V2D) 4D Hand-Object Contact-Wrench Reconstruction (Sec. B.5.1).

    Reconstructs 6-DoF object kinematics, strict distance-threshold binary contact masks,
    and physically valid unilateral Coulomb-friction-cone contact forces via convex SLSQP
    optimization matching simultaneous 6D Newton-Euler force AND torque balance:
        min_{f_i in K_mu}  0.5 * || W (G f - w_req) ||_2^2 + 0.5 * reg * || f ||_2^2
        s.t.  f_{n,i} >= 0,  ||f_{t,i}||_2 <= mu * f_{n,i}  for all active contacts i.
    """

    def __init__(
        self,
        object_mass_kg: float = 0.35,
        object_inertia_diag: Tuple[float, float, float] = (1.2e-3, 1.2e-3, 0.8e-3),
        object_radius_m: float = 0.045,
        object_half_extents: Optional[Tuple[float, float, float]] = None,
        contact_threshold_m: float = 0.015,
        dt: float = 1.0 / 30.0,
        gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81),
        friction_mu: float = 0.8,
        reg_damping: float = 1e-9,
        correct_penetration: bool = False,
    ) -> None:
        self.mass = float(object_mass_kg)
        self.inertia_body = np.diag(np.asarray(object_inertia_diag, dtype=np.float64))
        self.object_radius_m = float(object_radius_m)
        self.object_half_extents = (
            None if object_half_extents is None else np.asarray(object_half_extents, dtype=np.float64).reshape(3)
        )
        self.contact_threshold_m = float(contact_threshold_m)
        self.dt = float(dt)
        self.gravity = np.asarray(gravity, dtype=np.float64).reshape(3)
        self.friction_mu = float(friction_mu)
        self.reg_damping = float(reg_damping)
        self.correct_penetration = bool(correct_penetration)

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

    def _surface_signed_distance_and_inward_normal(
        self,
        hand_kp: np.ndarray,
        p_obj: np.ndarray,
        R_obj: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute per-keypoint signed surface distance (m) and unit inward contact normal (toward object)."""
        rel_world = hand_kp - p_obj[None, :]
        if self.object_half_extents is not None:
            # OBB signed distance & nearest-face inward normal (aligned with video_to_data object_collision.py)
            he = self.object_half_extents
            local = rel_world @ R_obj  # world -> body local
            abs_l = np.abs(local)
            q = abs_l - he[None, :]
            outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
            inside = np.minimum(q.max(axis=1), 0.0)
            signed_dist = outside + inside

            normals_local = np.zeros_like(local)
            for i in range(local.shape[0]):
                if np.all(abs_l[i] < he):
                    axis = int(np.argmin(he - abs_l[i]))
                    sign = 1.0 if local[i, axis] >= 0.0 else -1.0
                    normals_local[i, axis] = -sign  # inward normal points toward interior
                else:
                    clamped = np.clip(local[i], -he, he)
                    diff = clamped - local[i]
                    nrm = float(np.linalg.norm(diff))
                    if nrm > 1e-12:
                        normals_local[i] = diff / nrm
                    else:
                        axis = int(np.argmin(np.abs(he - abs_l[i])))
                        normals_local[i, axis] = -1.0 if local[i, axis] >= 0.0 else 1.0
            normals_world = normals_local @ R_obj.T
            return signed_dist, normals_world

        # Spherical proxy
        dists = np.linalg.norm(rel_world, axis=-1)
        signed_dist = dists - self.object_radius_m
        normals = np.zeros_like(rel_world)
        for i in range(rel_world.shape[0]):
            if dists[i] > 1e-12:
                normals[i] = -rel_world[i] / dists[i]
            else:
                normals[i] = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        return signed_dist, normals

    def project_penetrating_keypoints(
        self,
        hand_kp: np.ndarray,
        p_obj: np.ndarray,
        R_obj: np.ndarray,
        margin_m: float = 0.001,
    ) -> np.ndarray:
        """Push penetrating keypoints out onto the object surface (mirroring video_to_data ObbSurfaceProjector)."""
        pts = np.asarray(hand_kp, dtype=np.float64).copy()
        signed_dist, inward_normals = self._surface_signed_distance_and_inward_normal(pts, p_obj, R_obj)
        penetrating = signed_dist < 0.0
        if np.any(penetrating):
            # Outward normal = -inward_normal; push out by |signed_dist| + margin
            push = (-signed_dist[penetrating] + margin_m)[:, None] * (-inward_normals[penetrating])
            pts[penetrating] += push
        return pts

    def solve_frame_contact_wrench(
        self,
        p_obj: np.ndarray,
        R_obj: np.ndarray,
        a_obj: np.ndarray,
        omega_obj: np.ndarray,
        alpha_obj: np.ndarray,
        hand_kp: np.ndarray,
        contact_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
        """Solve unilateral Coulomb-friction-cone constrained 6D Newton-Euler wrench balance for one frame.

        Returns:
            forces: (N_kp, 3) physically valid 3D contact forces satisfying f_n >= 0 and ||f_t||_2 <= mu * f_n.
            w_t: (6,) achieved net contact wrench [net_f, net_tau].
            combined_residual: float ||w_t - w_req||_2 (includes BOTH force and torque error!).
            force_residual: float ||net_f - f_desired||_2 (N).
            torque_residual: float ||net_tau - tau_desired||_2 (N*m).
        """
        N_kp = hand_kp.shape[0]
        f_desired = self.mass * (a_obj - self.gravity)
        I_world = R_obj @ self.inertia_body @ R_obj.T
        tau_desired = I_world @ alpha_obj + np.cross(omega_obj, I_world @ omega_obj)
        w_req = np.concatenate([f_desired, tau_desired], axis=0)

        active_indices = np.where(contact_mask > 0.5)[0]
        forces = np.zeros((N_kp, 3), dtype=np.float64)

        if len(active_indices) == 0:
            # No contacts in threshold -> zero contact forces, honest residuals
            w_zero = np.zeros(6, dtype=np.float64)
            f_res = float(np.linalg.norm(f_desired))
            t_res = float(np.linalg.norm(tau_desired))
            c_res = float(np.linalg.norm(w_req))
            return forces, w_zero, c_res, f_res, t_res

        _, all_normals = self._surface_signed_distance_and_inward_normal(hand_kp, p_obj, R_obj)
        K_act = len(active_indices)

        # Build local contact frames (n_i, t1_i, t2_i) and grasp matrix G_local in R^{6 x 3*K_act}
        bases: List[np.ndarray] = []  # each (3, 3) with columns [n_i, t1_i, t2_i]
        G_local = np.zeros((6, 3 * K_act), dtype=np.float64)
        for idx_k, kp_idx in enumerate(active_indices):
            r_i = hand_kp[kp_idx] - p_obj
            n_i = all_normals[kp_idx]
            t1_i, t2_i = _orthonormal_tangent_basis(n_i)
            B_i = np.column_stack([n_i, t1_i, t2_i])  # (3, 3)
            bases.append(B_i)

            G_local[:3, 3 * idx_k : 3 * idx_k + 3] = B_i
            for col in range(3):
                G_local[3:, 3 * idx_k + col] = np.cross(r_i, B_i[:, col])

        # Normalize torque rows by characteristic lever arm so force and torque are equally well-conditioned
        char_len = max(self.object_radius_m, 0.02)
        w_scale = np.array([1.0, 1.0, 1.0, 1.0 / char_len, 1.0 / char_len, 1.0 / char_len], dtype=np.float64)
        G_w = w_scale[:, None] * G_local
        w_req_w = w_scale * w_req
        reg = max(self.reg_damping, 1e-12)
        mu = max(self.friction_mu, 0.0)
        eps_cone_sq = 1e-20  # smooth, strictly conservative margin (1e-10 N) guaranteeing LICQ at f_t=0

        def obj_and_grad(x: np.ndarray) -> Tuple[float, np.ndarray]:
            diff = G_w @ x - w_req_w
            val = 0.5 * float(np.dot(diff, diff)) + 0.5 * reg * float(np.dot(x, x))
            grad = G_w.T @ diff + reg * x
            return val, grad

        # Unilateral normal bounds: f_{n,i} >= 0, tangential unconstrained (bounded by cone constraints)
        bounds = []
        for _ in range(K_act):
            bounds.extend([(0.0, None), (None, None), (None, None)])

        # Vectorized smooth convex Coulomb friction cone constraints:
        # c_k(x) = mu * f_{n,k} - sqrt(f_{t1,k}^2 + f_{t2,k}^2 + eps_cone_sq) >= 0
        def cone_fun(x: np.ndarray) -> np.ndarray:
            x3 = x.reshape(K_act, 3)
            fn = x3[:, 0]
            ft_norm = np.sqrt(x3[:, 1] ** 2 + x3[:, 2] ** 2 + eps_cone_sq)
            return mu * fn - ft_norm

        def cone_jac(x: np.ndarray) -> np.ndarray:
            x3 = x.reshape(K_act, 3)
            ft_norm = np.sqrt(x3[:, 1] ** 2 + x3[:, 2] ** 2 + eps_cone_sq)
            J = np.zeros((K_act, 3 * K_act), dtype=np.float64)
            for k in range(K_act):
                J[k, 3 * k + 0] = mu
                J[k, 3 * k + 1] = -x3[k, 1] / ft_norm[k]
                J[k, 3 * k + 2] = -x3[k, 2] / ft_norm[k]
            return J

        # Strictly interior initial guess (positive normal squeeze, zero tangent)
        f_mag_est = max(float(np.linalg.norm(f_desired)), 1.0)
        fn_init = max(1.0, f_mag_est / max(K_act * max(mu, 0.25), 0.25))
        x0 = np.zeros(3 * K_act, dtype=np.float64)
        x0[0::3] = fn_init

        res = minimize(
            obj_and_grad,
            x0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=[{"type": "ineq", "fun": cone_fun, "jac": cone_jac}],
            options={"ftol": 1e-13, "maxiter": 250, "disp": False},
        )
        x_sol = res.x if (res.x is not None and np.all(np.isfinite(res.x))) else x0

        # Exact Euclidean SOC projection guard guarantees f_n >= 0 and ||f_t||_2 <= mu * f_n to machine precision
        for idx_k, kp_idx in enumerate(active_indices):
            fn_k = float(x_sol[3 * idx_k + 0])
            ft_k = x_sol[3 * idx_k + 1 : 3 * idx_k + 3]
            fn_p, ft_p = _project_onto_coulomb_cone(fn_k, ft_k, mu)
            local_f = np.array([fn_p, ft_p[0], ft_p[1]], dtype=np.float64)
            forces[kp_idx] = bases[idx_k] @ local_f

        # Recompute actual achieved 6D net wrench & BOTH linear and angular residuals honestly
        net_f = forces.sum(axis=0)
        net_tau = np.sum(np.cross(hand_kp - p_obj[None, :], forces), axis=0)
        w_t = np.concatenate([net_f, net_tau], axis=0)

        force_residual = float(np.linalg.norm(net_f - f_desired))
        torque_residual = float(np.linalg.norm(net_tau - tau_desired))
        combined_residual = float(np.linalg.norm(w_t - w_req))
        return forces, w_t, combined_residual, force_residual, torque_residual

    def verify_friction_cone(
        self,
        forces: np.ndarray,
        hand_kp: np.ndarray,
        p_obj: np.ndarray,
        R_obj: np.ndarray,
        contact_mask: Optional[np.ndarray] = None,
        tol: float = 1e-7,
    ) -> Dict[str, float]:
        """Verify unilateral normal force (f_n >= -tol) and Coulomb friction cone (||f_t|| <= mu * f_n + tol)."""
        _, normals = self._surface_signed_distance_and_inward_normal(hand_kp, p_obj, R_obj)
        min_fn = 0.0
        max_cone_violation = 0.0
        max_mu_ratio = 0.0
        for i in range(forces.shape[0]):
            if contact_mask is not None and contact_mask[i] <= 0.5:
                continue
            f_i = forces[i]
            n_i = normals[i]
            fn = float(np.dot(f_i, n_i))
            ft = f_i - fn * n_i
            ft_norm = float(np.linalg.norm(ft))
            min_fn = min(min_fn, fn)
            max_cone_violation = max(max_cone_violation, ft_norm - self.friction_mu * max(fn, 0.0))
            if fn > 1e-9:
                max_mu_ratio = max(max_mu_ratio, ft_norm / fn)
        return {
            "min_normal_force_n": float(min_fn),
            "max_friction_cone_violation_n": float(max_cone_violation),
            "max_tangential_to_normal_ratio": float(max_mu_ratio),
            "feasible": float(min_fn >= -tol and max_cone_violation <= tol),
        }

    def reconstruct(
        self,
        T_obj_raw: np.ndarray,
        X_hand_raw: np.ndarray,
    ) -> V2DReconstructionResult:
        """Reconstruct 4D hand-object trajectory, strict distance-threshold contacts, and friction-cone wrenches."""
        T_obj = np.asarray(T_obj_raw, dtype=np.float64).reshape(-1, 4, 4)
        X_hand = np.asarray(X_hand_raw, dtype=np.float64).copy()
        T, N_kp, _ = X_hand.shape

        _, acc, omega, alpha = self._compute_object_kinematics(T_obj)

        contact_masks = np.zeros((T, N_kp), dtype=np.float64)
        contact_forces = np.zeros((T, N_kp, 3), dtype=np.float64)
        object_wrenches = np.zeros((T, 6), dtype=np.float64)
        wrench_residuals = np.zeros(T, dtype=np.float64)
        force_residuals = np.zeros(T, dtype=np.float64)
        torque_residuals = np.zeros(T, dtype=np.float64)

        for t in range(T):
            p_obj = T_obj[t, :3, 3]
            R_obj = T_obj[t, :3, :3]
            if self.correct_penetration:
                X_hand[t] = self.project_penetrating_keypoints(X_hand[t], p_obj, R_obj)

            signed_dist, _ = self._surface_signed_distance_and_inward_normal(X_hand[t], p_obj, R_obj)
            # Strict surface distance threshold — never fabricate contacts when hand is far from object!
            c_mask = (np.abs(signed_dist) <= self.contact_threshold_m).astype(np.float64)
            contact_masks[t] = c_mask

            f_t, w_t, c_res, f_res, t_res = self.solve_frame_contact_wrench(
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
            wrench_residuals[t] = c_res
            force_residuals[t] = f_res
            torque_residuals[t] = t_res

        return V2DReconstructionResult(
            T_obj=T_obj,
            X_hand=X_hand,
            contact_masks=contact_masks,
            contact_forces=contact_forces,
            object_wrenches=object_wrenches,
            linear_accel=acc,
            angular_accel=alpha,
            wrench_residuals=wrench_residuals,
            force_residuals=force_residuals,
            torque_residuals=torque_residuals,
        )


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 SO(3) rotation matrix to unit quaternion [w, x, y, z] (MuJoCo convention)."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 1e-12))
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + R[1, 1] - R[0, 0] - R[2, 2], 1e-12))
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(max(1.0 + R[2, 2] - R[0, 0] - R[1, 1], 1e-12))
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-12)


class MuJoCoHumanToSimEnv:
    """Real MuJoCo Articulated Hand-Object Physics Environment for CHORD/SAPG RL & SFT Harvesting.

    Simulates a 6-DoF position-actuated palm + 5 articulated collision fingertips (21 total
    actuated robot DoFs: 6 palm + 5x3 finger joints) interacting with a free-body graspable
    rigid object under real gravity, contact impulses, and Coulomb friction in MuJoCo.

    Also supports real offscreen RGB rendering with visual domain randomization (table/object/hand
    materials, lighting, camera pose jitter) and a deterministic projective RGB fallback if an
    OpenGL context is unavailable.
    """

    NUM_ROBOT_DOFS: int = 21  # 6 palm (x, y, z, rx, ry, rz) + 5 fingers x 3 DoFs (x_rel, y_rel, z_rel)
    FINGER_SITE_NAMES: Tuple[str, ...] = (
        "thumb_tip",
        "index_tip",
        "middle_tip",
        "ring_tip",
        "pinky_tip",
        "palm_site",
    )

    def __init__(
        self,
        object_mass_kg: float = 0.35,
        object_radius_m: float = 0.042,
        friction_mu: float = 0.9,
        control_dt: float = 1.0 / 30.0,
        sim_substeps: int = 6,
        render_size: Tuple[int, int] = (224, 320),
    ) -> None:
        self.object_mass_kg = float(object_mass_kg)
        self.object_radius_m = float(object_radius_m)
        self.friction_mu = float(friction_mu)
        self.control_dt = float(control_dt)
        self.sim_substeps = int(sim_substeps)
        self.render_size = render_size

        self._use_mujoco = _HAS_MUJOCO
        self._renderer = None
        self._renderer_failed = False

        # Default resting finger offsets relative to palm
        self._default_finger_offsets = np.array(
            [
                [0.045, 0.000, 0.000],   # thumb
                [-0.045, 0.000, 0.000],  # index
                [0.000, 0.045, 0.000],   # middle
                [0.015, 0.045, 0.005],   # ring
                [-0.015, 0.045, 0.005],  # pinky
            ],
            dtype=np.float64,
        )

        if self._use_mujoco:
            xml = self._build_mjcf_xml()
            self.model = mujoco.MjModel.from_xml_string(xml)
            self.data = mujoco.MjData(self.model)
            self._obj_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "object")
            self._obj_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom")
            self._table_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_geom")
            self._palm_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "palm_geom")
            self._obj_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")
            self._obj_qpos_adr = int(self.model.jnt_qposadr[self._obj_jnt_id])
            self._obj_qvel_adr = int(self.model.jnt_dofadr[self._obj_jnt_id])
            self._site_ids = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
                for name in self.FINGER_SITE_NAMES
            ]
            self._finger_geom_ids = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_geom")
                for name in ("thumb", "index", "middle", "ring", "pinky")
            ]
            self._cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "ego_cam")
            self._base_cam_pos = self.model.cam_pos[self._cam_id].copy()
        else:
            # Clean physical rigid-body fallback state if MuJoCo were absent
            self._fb_q = np.zeros(self.NUM_ROBOT_DOFS, dtype=np.float64)
            self._fb_dq = np.zeros(self.NUM_ROBOT_DOFS, dtype=np.float64)
            self._fb_obj_pos = np.array([0.4, 0.0, 0.2], dtype=np.float64)
            self._fb_obj_vel = np.zeros(3, dtype=np.float64)
            self._fb_obj_rot = np.eye(3, dtype=np.float64)
            self._fb_obj_omega = np.zeros(3, dtype=np.float64)

        self._prev_dq = np.zeros(self.NUM_ROBOT_DOFS, dtype=np.float64)

    def _build_mjcf_xml(self) -> str:
        dt = self.control_dt / float(self.sim_substeps)
        r_obj = self.object_radius_m
        m_obj = self.object_mass_kg
        mu = self.friction_mu
        finger_specs = [
            ("thumb", 0.045, 0.000, 0.000, "0.85 0.35 0.25 1"),
            ("index", -0.045, 0.000, 0.000, "0.25 0.75 0.35 1"),
            ("middle", 0.000, 0.045, 0.000, "0.25 0.55 0.85 1"),
            ("ring", 0.015, 0.045, 0.005, "0.75 0.65 0.25 1"),
            ("pinky", -0.015, 0.045, 0.005, "0.70 0.35 0.80 1"),
        ]
        finger_bodies = []
        finger_acts = []
        for fname, fx, fy, fz, rgba in finger_specs:
            finger_bodies.append(
                f"""
                <body name="{fname}_finger" pos="{fx:.4f} {fy:.4f} {fz:.4f}">
                    <joint name="{fname}_x" type="slide" axis="1 0 0" range="-0.15 0.15" damping="1.2"/>
                    <joint name="{fname}_y" type="slide" axis="0 1 0" range="-0.15 0.15" damping="1.2"/>
                    <joint name="{fname}_z" type="slide" axis="0 0 1" range="-0.15 0.15" damping="1.2"/>
                    <inertial pos="0 0 0" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>
                    <geom name="{fname}_geom" type="sphere" size="0.011" rgba="{rgba}"
                          friction="{mu:.2f} 0.005 0.0001" condim="4"/>
                    <site name="{fname}_tip" pos="0 0 0" size="0.005"/>
                </body>"""
            )
            for ax in ("x", "y", "z"):
                finger_acts.append(
                    f'<position name="act_{fname}_{ax}" joint="{fname}_{ax}" kp="120" kv="8" ctrlrange="-0.15 0.15"/>'
                )

        return f"""<mujoco model="groot2_human_to_sim">
            <option timestep="{dt:.6f}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
            <visual>
                <global offwidth="{self.render_size[1]}" offheight="{self.render_size[0]}"/>
            </visual>
            <worldbody>
                <light name="main_light" pos="0.4 -0.3 1.4" dir="0 0.2 -1" diffuse="0.85 0.85 0.85" specular="0.3 0.3 0.3"/>
                <camera name="ego_cam" pos="0.05 -0.30 0.48" xyaxes="0.6508 -0.7592 0.0000 0.3941 0.3378 0.8548" fovy="52"/>
                <geom name="table_geom" type="plane" size="2.0 2.0 0.05" pos="0 0 0"
                      rgba="0.32 0.34 0.38 1" friction="{mu:.2f} 0.005 0.0001"/>
                <body name="object" pos="0.40 0.00 0.20">
                    <freejoint name="obj_free"/>
                    <inertial pos="0 0 0" mass="{m_obj:.4f}" diaginertia="0.0012 0.0012 0.0008"/>
                    <geom name="obj_geom" type="box" size="{r_obj*0.85:.4f} {r_obj*0.85:.4f} {r_obj*0.85:.4f}"
                          rgba="0.82 0.26 0.18 1" friction="{mu:.2f} 0.005 0.0001" condim="4"/>
                </body>
                <body name="palm" pos="0.40 0.00 0.20">
                    <joint name="palm_x" type="slide" axis="1 0 0" range="-1.0 1.5" damping="4.0"/>
                    <joint name="palm_y" type="slide" axis="0 1 0" range="-1.0 1.0" damping="4.0"/>
                    <joint name="palm_z" type="slide" axis="0 0 1" range="-0.5 1.2" damping="4.0"/>
                    <joint name="palm_rx" type="hinge" axis="1 0 0" range="-3.14 3.14" damping="0.6"/>
                    <joint name="palm_ry" type="hinge" axis="0 1 0" range="-3.14 3.14" damping="0.6"/>
                    <joint name="palm_rz" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.6"/>
                    <inertial pos="0 0 0.05" mass="0.25" diaginertia="0.001 0.001 0.001"/>
                    <geom name="palm_geom" type="box" pos="0 0 0.065" size="0.042 0.032 0.012"
                          rgba="0.20 0.22 0.26 1" contype="0" conaffinity="0"/>
                    <site name="palm_site" pos="0 0 0.055" size="0.006"/>
                    {"".join(finger_bodies)}
                </body>
            </worldbody>
            <actuator>
                <position name="act_palm_x" joint="palm_x" kp="450" kv="30" ctrlrange="-1.0 1.5"/>
                <position name="act_palm_y" joint="palm_y" kp="450" kv="30" ctrlrange="-1.0 1.0"/>
                <position name="act_palm_z" joint="palm_z" kp="450" kv="30" ctrlrange="-0.5 1.2"/>
                <position name="act_palm_rx" joint="palm_rx" kp="60" kv="6" ctrlrange="-3.14 3.14"/>
                <position name="act_palm_ry" joint="palm_ry" kp="60" kv="6" ctrlrange="-3.14 3.14"/>
                <position name="act_palm_rz" joint="palm_rz" kp="60" kv="6" ctrlrange="-3.14 3.14"/>
                {"".join(finger_acts)}
            </actuator>
        </mujoco>"""

    def keypoints_to_robot_q(self, X_hand_frame: np.ndarray, T_obj_frame: np.ndarray) -> np.ndarray:
        """Convert V2D 6-keypoint hand frame & object pose into 21-DoF robot joint target q_des."""
        kp = np.asarray(X_hand_frame, dtype=np.float64)
        p_obj = T_obj_frame[:3, 3]
        palm_center = p_obj.copy()
        q = np.zeros(self.NUM_ROBOT_DOFS, dtype=np.float64)
        # Palm slide joints are relative to XML body pos [0.40, 0.00, 0.20]
        q[0:3] = palm_center - np.array([0.40, 0.00, 0.20], dtype=np.float64)
        q[3:6] = 0.0
        n_f = min(5, kp.shape[0])
        for i in range(n_f):
            rel = kp[i] - palm_center
            q[6 + 3 * i : 6 + 3 * i + 3] = np.clip(rel - self._default_finger_offsets[i], -0.14, 0.14)
        return q

    def reset(self, T_obj_init: np.ndarray, X_hand_init: np.ndarray) -> Dict[str, np.ndarray]:
        """Reset MuJoCo world to initial object pose and hand keypoints."""
        q_init = self.keypoints_to_robot_q(X_hand_init, T_obj_init)
        self._prev_dq = np.zeros(self.NUM_ROBOT_DOFS, dtype=np.float64)
        if self._use_mujoco:
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[self._obj_qpos_adr : self._obj_qpos_adr + 3] = T_obj_init[:3, 3]
            self.data.qpos[self._obj_qpos_adr + 3 : self._obj_qpos_adr + 7] = _rotmat_to_quat_wxyz(T_obj_init[:3, :3])
            self.data.qpos[7 : 7 + self.NUM_ROBOT_DOFS] = q_init
            self.data.qvel[:] = 0.0
            self.data.ctrl[: self.NUM_ROBOT_DOFS] = q_init
            mujoco.mj_forward(self.model, self.data)
        else:
            self._fb_q = q_init.copy()
            self._fb_dq = np.zeros_like(q_init)
            self._fb_obj_pos = T_obj_init[:3, 3].copy()
            self._fb_obj_rot = T_obj_init[:3, :3].copy()
            self._fb_obj_vel = np.zeros(3, dtype=np.float64)
            self._fb_obj_omega = np.zeros(3, dtype=np.float64)
        return self.get_state()

    def teleport_object(self, T_obj_new: np.ndarray) -> None:
        """Physically teleport object pose in MuJoCo state (for Perturbation #2)."""
        if self._use_mujoco:
            self.data.qpos[self._obj_qpos_adr : self._obj_qpos_adr + 3] = T_obj_new[:3, 3]
            self.data.qpos[self._obj_qpos_adr + 3 : self._obj_qpos_adr + 7] = _rotmat_to_quat_wxyz(T_obj_new[:3, :3])
            self.data.qvel[self._obj_qvel_adr : self._obj_qvel_adr + 6] = 0.0
            mujoco.mj_forward(self.model, self.data)
        else:
            self._fb_obj_pos = T_obj_new[:3, 3].copy()
            self._fb_obj_rot = T_obj_new[:3, :3].copy()
            self._fb_obj_vel[:] = 0.0

    def teleport_robot_joints(self, delta_q: np.ndarray) -> None:
        """Physically teleport robot joints in MuJoCo state (for Perturbation #3)."""
        dq = np.asarray(delta_q, dtype=np.float64).reshape(-1)
        n = min(self.NUM_ROBOT_DOFS, dq.shape[0])
        if self._use_mujoco:
            self.data.qpos[7 : 7 + n] += dq[:n]
            mujoco.mj_forward(self.model, self.data)
        else:
            self._fb_q[:n] += dq[:n]

    def randomize_visuals(self, rng: np.random.Generator) -> None:
        """Apply Isaac-Lab-style visual domain randomization (colors, lighting, camera pose jitter)."""
        if not self._use_mujoco:
            return
        self.model.geom_rgba[self._obj_geom_id, :3] = rng.uniform(0.15, 0.92, size=3)
        self.model.geom_rgba[self._table_geom_id, :3] = rng.uniform(0.18, 0.65, size=3)
        self.model.geom_rgba[self._palm_geom_id, :3] = rng.uniform(0.10, 0.45, size=3)
        self.model.light_pos[0] = np.array([0.4, -0.3, 1.4]) + rng.uniform(-0.35, 0.35, size=3)
        self.model.light_diffuse[0] = rng.uniform(0.55, 1.0, size=3)
        self.model.cam_pos[self._cam_id] = self._base_cam_pos + rng.uniform(-0.025, 0.025, size=3)

    def step(self, ctrl_target: np.ndarray) -> Dict[str, np.ndarray]:
        """Advance physics by one control step (control_dt) using real MuJoCo rigid-body & contact dynamics."""
        u = np.asarray(ctrl_target, dtype=np.float64).reshape(-1)
        cmd = np.zeros(self.NUM_ROBOT_DOFS, dtype=np.float64)
        n = min(self.NUM_ROBOT_DOFS, u.shape[0])
        cmd[:n] = u[:n]

        if self._use_mujoco:
            self.data.ctrl[: self.NUM_ROBOT_DOFS] = np.clip(cmd, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
            for _ in range(self.sim_substeps):
                mujoco.mj_step(self.model, self.data)
        else:
            # Explicit symplectic semi-implicit rigid-body physics fallback (gravity + spring-damper contact)
            dt_sub = self.control_dt / float(self.sim_substeps)
            for _ in range(self.sim_substeps):
                acc_q = 120.0 * (cmd - self._fb_q) - 18.0 * self._fb_dq
                self._fb_dq += acc_q * dt_sub
                self._fb_q += self._fb_dq * dt_sub
                # Gravity + table contact on object
                f_net = np.array([0.0, 0.0, -9.81 * self.object_mass_kg], dtype=np.float64)
                if self._fb_obj_pos[2] < self.object_radius_m:
                    pen = self.object_radius_m - self._fb_obj_pos[2]
                    f_net[2] += 800.0 * pen - 20.0 * self._fb_obj_vel[2]
                # Finger contact springs
                palm_pos = np.array([0.40, 0.00, 0.20]) + self._fb_q[0:3]
                for fi in range(5):
                    tip = palm_pos + self._default_finger_offsets[fi] + self._fb_q[6 + 3 * fi : 6 + 3 * fi + 3]
                    diff = self._fb_obj_pos - tip
                    dist = float(np.linalg.norm(diff))
                    if dist < self.object_radius_m + 0.011 and dist > 1e-8:
                        pen = (self.object_radius_m + 0.011) - dist
                        f_net += (350.0 * pen) * (diff / dist) - 4.0 * self._fb_obj_vel
                self._fb_obj_vel += (f_net / self.object_mass_kg) * dt_sub
                self._fb_obj_pos += self._fb_obj_vel * dt_sub

        return self.get_state()

    def get_state(self) -> Dict[str, np.ndarray]:
        """Extract exact physical state: 6 keypoints, object SE(3), contact mask, net wrench, q, dq, ddq."""
        if self._use_mujoco:
            q_robot = self.data.qpos[7 : 7 + self.NUM_ROBOT_DOFS].copy()
            dq_robot = self.data.qvel[6 : 6 + self.NUM_ROBOT_DOFS].copy()
            ddq_robot = (dq_robot - self._prev_dq) / self.control_dt
            self._prev_dq = dq_robot.copy()

            x_sim = np.stack([self.data.site_xpos[sid].copy() for sid in self._site_ids], axis=0)
            p_obj = self.data.xpos[self._obj_body_id].copy()
            R_obj = self.data.xmat[self._obj_body_id].reshape(3, 3).copy()
            T_obj_sim = make_se3(R_obj, p_obj)

            # Extract real MuJoCo contact forces & masks between fingers and object
            contact_sim = np.zeros(6, dtype=np.float64)
            net_f = np.zeros(3, dtype=np.float64)
            net_tau = np.zeros(3, dtype=np.float64)
            cf_local = np.zeros(6, dtype=np.float64)
            for c_idx in range(int(self.data.ncon)):
                con = self.data.contact[c_idx]
                g1, g2 = int(con.geom1), int(con.geom2)
                if g1 != self._obj_geom_id and g2 != self._obj_geom_id:
                    continue
                other = g2 if g1 == self._obj_geom_id else g1
                if other not in self._finger_geom_ids:
                    continue
                f_idx = self._finger_geom_ids.index(other)
                contact_sim[f_idx] = 1.0
                mujoco.mj_contactForce(self.model, self.data, c_idx, cf_local)
                # con.frame rows are contact-frame axes in world coordinates; force on geom2 is +frame.T @ cf[:3]
                frame = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
                f_world_on_g2 = frame.T @ cf_local[:3]
                f_on_obj = f_world_on_g2 if g2 == self._obj_geom_id else -f_world_on_g2
                r_c = np.asarray(con.pos, dtype=np.float64) - p_obj
                net_f += f_on_obj
                net_tau += np.cross(r_c, f_on_obj)
            w_sim = np.concatenate([net_f, net_tau], axis=0)
            return {
                "q_robot": q_robot,
                "dq_robot": dq_robot,
                "ddq_robot": ddq_robot,
                "x_sim": x_sim,
                "T_obj_sim": T_obj_sim,
                "contact_sim": contact_sim,
                "w_sim": w_sim,
            }

        # Fallback readout
        q_robot = self._fb_q.copy()
        dq_robot = self._fb_dq.copy()
        ddq_robot = (dq_robot - self._prev_dq) / self.control_dt
        self._prev_dq = dq_robot.copy()
        palm_pos = np.array([0.40, 0.00, 0.20]) + q_robot[0:3]
        tips = [palm_pos + self._default_finger_offsets[i] + q_robot[6 + 3 * i : 6 + 3 * i + 3] for i in range(5)]
        x_sim = np.stack(tips + [palm_pos + np.array([0.0, 0.0, 0.055])], axis=0)
        T_obj_sim = make_se3(self._fb_obj_rot, self._fb_obj_pos)
        dists = np.linalg.norm(x_sim - self._fb_obj_pos[None, :], axis=-1)
        contact_sim = (dists <= self.object_radius_m + 0.015).astype(np.float64)
        w_sim = np.zeros(6, dtype=np.float64)
        return {
            "q_robot": q_robot,
            "dq_robot": dq_robot,
            "ddq_robot": ddq_robot,
            "x_sim": x_sim,
            "T_obj_sim": T_obj_sim,
            "contact_sim": contact_sim,
            "w_sim": w_sim,
        }

    def render_rgb(self) -> np.ndarray:
        """Render an RGB image [3, H, W] float32 in [0, 1] from MuJoCo offscreen GL renderer
        (with projective 3D rendering fallback if OpenGL is unavailable)."""
        H, W = self.render_size
        if self._use_mujoco and not self._renderer_failed:
            try:
                if self._renderer is None:
                    self._renderer = mujoco.Renderer(self.model, height=H, width=W)
                self._renderer.update_scene(self.data, camera="ego_cam")
                img_hwc = self._renderer.render()  # uint8 [H, W, 3]
                return (img_hwc.astype(np.float32) / 255.0).transpose(2, 0, 1)
            except Exception:
                self._renderer_failed = True

        # Projective 3D shaded fallback reflecting actual object & finger coordinates
        st = self.get_state()
        img = np.full((H, W, 3), 0.28, dtype=np.float32)
        yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        img[:, :, 0] += 0.12 * yy
        img[:, :, 1] += 0.14 * yy
        img[:, :, 2] += 0.18 * yy
        pts = np.vstack([st["T_obj_sim"][:3, 3][None, :], st["x_sim"]])
        colors = [
            (0.85, 0.25, 0.20),
            (0.85, 0.35, 0.25),
            (0.25, 0.75, 0.35),
            (0.25, 0.55, 0.85),
            (0.75, 0.65, 0.25),
            (0.70, 0.35, 0.80),
            (0.20, 0.22, 0.26),
        ]
        radii = [16, 6, 6, 6, 6, 6, 10]
        yy_grid, xx_grid = np.mgrid[0:H, 0:W]
        for pt, col, rad in zip(pts, colors, radii):
            u = int(np.clip(W * 0.5 + (pt[0] - 0.40) * 320.0 + pt[1] * 180.0, 0, W - 1))
            v = int(np.clip(H * 0.65 - (pt[2] - 0.15) * 320.0, 0, H - 1))
            mask = (xx_grid - u) ** 2 + (yy_grid - v) ** 2 <= rad * rad
            img[mask] = col
        return img.transpose(2, 0, 1)

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None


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

        pos_err = float(np.sqrt(pos_err_sq))
        rot_err = float(np.sqrt(rot_err_sq))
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

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128, init_log_std: float = -1.2) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.backbone(obs)
        mean = self.mean_head(feat)
        std = torch.exp(self.log_std.clamp(-4.0, 1.0)).expand_as(mean)
        val = self.value_head(feat).squeeze(-1)
        return mean, std, val

    def sample_actions(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample actions directly from Normal(mean, std) and return exact (action, log_prob, value)."""
        mean, std, val = self.forward(obs)
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, val

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate exact log_prob, value, and entropy under the exact Normal(mean, std) policy."""
        mean, std, val = self.forward(obs)
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, val, entropy


class SAPGTrainer:
    """Split-and-Aggregate Policy Gradient (SAPG) Collector & Policy Updater (Sec. B.5.2).

    Runs real MuJoCo physics rollouts across `num_specialists` specialist workers + 1 generalist
    leader policy tracking V2D references under the CHORD reward, computing:
      - Exact behavior-distribution `old_log_probs` matching the sampling Normal(mean, std)
      - Exact per-worker Generalized Advantage Estimation (GAE with `self.gae_lambda`), strictly
        resetting at every worker/episode boundary (zero cross-worker leakage)
      - Generalist off-policy importance-weighted clipped PPO over all aggregated workers
      - Per-specialist PPO using EACH specialist's own `old_log_probs` on its own rollouts
      - Gradient norm clipping across BOTH generalist and all specialist parameters.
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
        max_grad_norm: float = 1.0,
        residual_action_scale: float = 0.08,
        reward_fn: Optional[CHORDRewardFunction] = None,
        sim_env: Optional[MuJoCoHumanToSimEnv] = None,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.num_specialists = int(num_specialists)
        self.clip_eps = float(clip_eps)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.max_grad_norm = float(max_grad_norm)
        self.residual_action_scale = float(residual_action_scale)
        self.reward_fn = reward_fn or CHORDRewardFunction()
        self.sim_env = sim_env or MuJoCoHumanToSimEnv()

        self.generalist = _SAPGActorCritic(obs_dim, act_dim, hidden_dim=hidden_dim, init_log_std=-1.2)
        self.specialists = nn.ModuleList(
            [
                _SAPGActorCritic(obs_dim, act_dim, hidden_dim=hidden_dim, init_log_std=-1.1 - 0.15 * i)
                for i in range(num_specialists)
            ]
        )
        self.optimizer = torch.optim.Adam(
            list(self.generalist.parameters()) + list(self.specialists.parameters()),
            lr=lr,
        )

    @staticmethod
    def compute_gae_per_episode(
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        gamma: float,
        gae_lambda: float,
        last_value: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact Schulman (2016) GAE advantages & TD(lambda) returns for ONE episode/worker."""
        T = int(rewards.shape[0])
        advantages = torch.zeros(T, dtype=rewards.dtype, device=rewards.device)
        gae = 0.0
        for t in range(T - 1, -1, -1):
            not_done = 1.0 - float(dones[t].item())
            next_val = float(values[t + 1].item()) if t + 1 < T else float(last_value)
            delta = float(rewards[t].item()) + gamma * not_done * next_val - float(values[t].item())
            gae = delta + gamma * gae_lambda * not_done * gae
            advantages[t] = gae
        returns = advantages + values
        return advantages, returns

    def _build_obs(
        self,
        q_sim: np.ndarray,
        T_obj_sim: np.ndarray,
        T_obj_ref: np.ndarray,
        X_hand_ref: np.ndarray,
    ) -> np.ndarray:
        """Assemble policy observation vector from live MuJoCo proprioception + reference target."""
        obj_err = T_obj_ref[:3, 3] - T_obj_sim[:3, 3]
        raw = np.concatenate(
            [
                q_sim,
                T_obj_sim[:3, 3],
                obj_err,
                X_hand_ref.reshape(-1),
            ],
            axis=0,
        )
        if raw.shape[0] < self.obs_dim:
            return np.pad(raw, (0, self.obs_dim - raw.shape[0]))
        return raw[: self.obs_dim]

    def collect_rollout_and_aggregate(
        self,
        v2d_ref: V2DReconstructionResult,
        horizon: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Collect real MuJoCo rollouts across generalist + specialist workers with exact per-worker GAE."""
        T_ref = int(v2d_ref.T_obj.shape[0])
        H = min(T_ref, horizon) if horizon is not None else T_ref

        all_obs: List[torch.Tensor] = []
        all_acts: List[torch.Tensor] = []
        all_logp: List[torch.Tensor] = []
        all_rews: List[torch.Tensor] = []
        all_vals: List[torch.Tensor] = []
        all_dones: List[torch.Tensor] = []
        all_advs: List[torch.Tensor] = []
        all_rets: List[torch.Tensor] = []
        all_worker_ids: List[torch.Tensor] = []

        workers: List[_SAPGActorCritic] = [self.generalist] + list(self.specialists)
        for w_idx, policy in enumerate(workers):
            obs_list: List[np.ndarray] = []
            act_list: List[np.ndarray] = []
            logp_list: List[float] = []
            rew_list: List[float] = []
            val_list: List[float] = []
            done_list: List[float] = []

            sim_state = self.sim_env.reset(v2d_ref.T_obj[0], v2d_ref.X_hand[0])

            for t in range(H):
                obs_vec = self._build_obs(
                    q_sim=sim_state["q_robot"],
                    T_obj_sim=sim_state["T_obj_sim"],
                    T_obj_ref=v2d_ref.T_obj[t],
                    X_hand_ref=v2d_ref.X_hand[t],
                )
                obs_t = torch.from_numpy(obs_vec.astype(np.float32)).unsqueeze(0)
                with torch.no_grad():
                    # Sample & score from the EXACT same Normal(mean, std) policy distribution
                    act_t, logp_t, val_t = policy.sample_actions(obs_t)

                act_np = act_t.squeeze(0).numpy().astype(np.float64)
                # Map policy residual action onto MuJoCo reference-tracking joint target
                q_ref_t = self.sim_env.keypoints_to_robot_q(v2d_ref.X_hand[t], v2d_ref.T_obj[t])
                n_act_apply = min(self.sim_env.NUM_ROBOT_DOFS, act_np.shape[0])
                ctrl_target = q_ref_t.copy()
                ctrl_target[:n_act_apply] += self.residual_action_scale * np.tanh(act_np[:n_act_apply])

                sim_state = self.sim_env.step(ctrl_target)

                rew_info = self.reward_fn.compute(
                    x_sim=sim_state["x_sim"],
                    x_ref=v2d_ref.X_hand[t],
                    T_obj_sim=sim_state["T_obj_sim"],
                    T_obj_ref=v2d_ref.T_obj[t],
                    w_sim=sim_state["w_sim"],
                    w_ref=v2d_ref.object_wrenches[t],
                    contact_sim=sim_state["contact_sim"],
                    contact_ref=v2d_ref.contact_masks[t],
                    dq_sim=sim_state["dq_robot"],
                    ddq_sim=sim_state["ddq_robot"],
                )

                is_done = 1.0 if (t == H - 1) else 0.0
                obs_list.append(obs_vec)
                act_list.append(act_np)
                logp_list.append(float(logp_t.item()))
                rew_list.append(rew_info["total_reward"])
                val_list.append(float(val_t.item()))
                done_list.append(is_done)

            obs_w = torch.tensor(np.array(obs_list), dtype=torch.float32)
            acts_w = torch.tensor(np.array(act_list), dtype=torch.float32)
            logp_w = torch.tensor(logp_list, dtype=torch.float32)
            rews_w = torch.tensor(rew_list, dtype=torch.float32)
            vals_w = torch.tensor(val_list, dtype=torch.float32)
            dones_w = torch.tensor(done_list, dtype=torch.float32)

            # Exact per-worker GAE (resets cleanly at each worker boundary — zero cross-worker leakage!)
            adv_w, ret_w = self.compute_gae_per_episode(
                rewards=rews_w,
                values=vals_w,
                dones=dones_w,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                last_value=0.0,
            )

            all_obs.append(obs_w)
            all_acts.append(acts_w)
            all_logp.append(logp_w)
            all_rews.append(rews_w)
            all_vals.append(vals_w)
            all_dones.append(dones_w)
            all_advs.append(adv_w)
            all_rets.append(ret_w)
            all_worker_ids.append(torch.full((H,), w_idx, dtype=torch.long))

        obs_b = torch.cat(all_obs, dim=0)
        acts_b = torch.cat(all_acts, dim=0)
        logp_b = torch.cat(all_logp, dim=0)
        rews_b = torch.cat(all_rews, dim=0)
        vals_b = torch.cat(all_vals, dim=0)
        dones_b = torch.cat(all_dones, dim=0)
        advs_raw = torch.cat(all_advs, dim=0)
        returns_b = torch.cat(all_rets, dim=0)
        worker_ids_b = torch.cat(all_worker_ids, dim=0)

        advs_norm = (advs_raw - advs_raw.mean()) / (advs_raw.std(unbiased=False) + 1e-6)

        return {
            "obs": obs_b,
            "actions": acts_b,
            "old_log_probs": logp_b,
            "rewards": rews_b,
            "values": vals_b,
            "dones": dones_b,
            "returns": returns_b,
            "advantages_raw": advs_raw,
            "advantages": advs_norm,
            "worker_ids": worker_ids_b,
            "mean_reward": rews_b.mean(),
        }

    def update_policy(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Execute SAPG importance-weighted policy gradient & value update on generalist + specialists.

        - Generalist updates over the full aggregated pool using exact behavior `old_log_probs`.
        - Each specialist k updates on its OWN worker slice (`worker_ids == k + 1`) using its OWN
          exact `old_log_probs[mask_k]`, avoiding mismatched behavior denominators.
        - Clips gradients across BOTH generalist and all specialist parameters.
        """
        obs = batch["obs"]
        actions = batch["actions"]
        old_logp = batch["old_log_probs"]
        returns = batch["returns"]
        adv = batch["advantages"]
        worker_ids = batch.get("worker_ids")

        # 1. Generalist aggregated off-policy clipped PPO update
        new_logp, values, entropy = self.generalist.evaluate_actions(obs, actions)
        ratio = torch.exp((new_logp - old_logp).clamp(-5.0, 5.0))
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
        policy_loss = -torch.min(surr1, surr2).mean()
        value_loss = F.mse_loss(values, returns)
        entropy_loss = -0.01 * entropy.mean()

        # 2. Per-specialist PPO update using each specialist's own exact behavior old_logp
        spec_loss = torch.tensor(0.0, device=obs.device)
        for s_idx, spec in enumerate(self.specialists):
            if worker_ids is not None:
                mask = worker_ids == (s_idx + 1)
                if not bool(mask.any().item()):
                    continue
                s_obs = obs[mask]
                s_act = actions[mask]
                s_old_logp = old_logp[mask]
                s_adv = adv[mask]
                s_ret = returns[mask]
            else:
                s_obs, s_act, s_old_logp, s_adv, s_ret = obs, actions, old_logp, adv, returns

            s_logp, s_val, s_ent = spec.evaluate_actions(s_obs, s_act)
            s_ratio = torch.exp((s_logp - s_old_logp).clamp(-5.0, 5.0))
            s_surr1 = s_ratio * s_adv
            s_surr2 = torch.clamp(s_ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * s_adv
            spec_loss = (
                spec_loss
                - torch.min(s_surr1, s_surr2).mean()
                + 0.5 * F.mse_loss(s_val, s_ret)
                - 0.01 * s_ent.mean()
            )

        total_loss = policy_loss + 0.5 * value_loss + entropy_loss + 0.25 * spec_loss
        self.optimizer.zero_grad()
        total_loss.backward()
        # Clip gradients of BOTH generalist and ALL specialists
        all_params = list(self.generalist.parameters()) + list(self.specialists.parameters())
        grad_norm = float(nn.utils.clip_grad_norm_(all_params, max_norm=self.max_grad_norm).item())
        self.optimizer.step()

        return {
            "total_loss": float(total_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "specialist_loss": float(spec_loss.item()),
            "grad_norm": grad_norm,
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

    Runs real MuJoCo physics rollouts injecting all 3 whitepaper perturbations:
      1. Random action bursts: injects high-amplitude control noise into MuJoCo actuators.
      2. Sudden object pose teleports: instantaneously shifts the MuJoCo object freejoint by 1-3 cm
         plus a small random SO(3) orientation offset.
      3. Sudden robot joint teleports: instantaneously displaces MuJoCo robot joints by
         `±joint_teleport_rad`.
    Applies visual domain randomization and renders genuine 5-frame RGB context videos from
    the MuJoCo scene while recording closed-loop recovery states and action chunks for GR00T 2 SFT.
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
        sim_env: Optional[MuJoCoHumanToSimEnv] = None,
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
        self.sim_env = sim_env or MuJoCoHumanToSimEnv(render_size=image_size)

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
        direction = direction / max(float(np.linalg.norm(direction)), 1e-8)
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

    def _pack_state_vector(self, sim_state: Dict[str, np.ndarray], dim: int) -> np.ndarray:
        """Pack MuJoCo robot wrist/hand state into canonical Dexter 62-D (or arbitrary dim) vector."""
        q_rob = sim_state["q_robot"]
        palm_pos = np.array([0.40, 0.00, 0.20], dtype=np.float64) + q_rob[0:3]
        palm_rot = so3_exp(q_rob[3:6])
        T_left = make_se3(palm_rot, palm_pos)
        T_right = make_se3(np.eye(3, dtype=np.float64), np.array([0.40, -0.25, 0.20], dtype=np.float64))
        q_lh = np.zeros(22, dtype=np.float64)
        q_lh[: min(15, q_rob.shape[0] - 6)] = q_rob[6 : 6 + min(15, q_rob.shape[0] - 6)]
        q_rh = np.zeros(22, dtype=np.float64)
        dexter_62 = pack_dexter_62d_state(T_left, T_right, q_lh, q_rh)
        if dim == 62:
            return dexter_62
        if dim < 62:
            return dexter_62[:dim]
        return np.pad(dexter_62, (0, dim - 62))

    def _pack_action_vector(self, ctrl_target: np.ndarray, dim: int) -> np.ndarray:
        """Pack closed-loop expert recovery target into Dexter 62-D (or arbitrary dim) vector."""
        palm_pos = np.array([0.40, 0.00, 0.20], dtype=np.float64) + ctrl_target[0:3]
        palm_rot = so3_exp(ctrl_target[3:6])
        T_left = make_se3(palm_rot, palm_pos)
        T_right = make_se3(np.eye(3, dtype=np.float64), np.array([0.40, -0.25, 0.20], dtype=np.float64))
        q_lh = np.zeros(22, dtype=np.float64)
        q_lh[: min(15, ctrl_target.shape[0] - 6)] = ctrl_target[6 : 6 + min(15, ctrl_target.shape[0] - 6)]
        q_rh = np.zeros(22, dtype=np.float64)
        dexter_62 = pack_dexter_62d_state(T_left, T_right, q_lh, q_rh)
        if dim == 62:
            return dexter_62
        if dim < 62:
            return dexter_62[:dim]
        return np.pad(dexter_62, (0, dim - 62))

    def harvest_episode(
        self,
        v2d_ref: V2DReconstructionResult,
        instruction: str = "hammer the nail into the wooden block",
        kp_gain: float = 0.65,
    ) -> Dict[str, Union[np.ndarray, List[PerturbationEvent], str]]:
        """Run a real MuJoCo perturbation-augmented closed-loop rollout with domain-randomized RGB rendering."""
        T = int(v2d_ref.T_obj.shape[0])
        states = np.zeros((T, self.state_dim), dtype=np.float32)
        actions = np.zeros((T, self.action_dim), dtype=np.float32)
        obj_poses = np.zeros((T, 4, 4), dtype=np.float64)
        events: List[PerturbationEvent] = []

        # Visual domain randomization per episode (materials, lighting, camera pose)
        self.sim_env.randomize_visuals(self.rng)
        sim_state = self.sim_env.reset(v2d_ref.T_obj[0], v2d_ref.X_hand[0])

        t_burst = max(1, T // 4)
        t_obj_tp = max(2, T // 2)
        t_jnt_tp = max(3, (3 * T) // 4)

        # Render 5 evenly spaced context RGB frames from the live MuJoCo physics rollout
        render_steps = set(np.linspace(0, max(T - 1, 0), 5, dtype=int).tolist())
        rendered_frames: List[np.ndarray] = []

        for t in range(T):
            # (2) Sudden 1-3 cm object pose teleport directly in MuJoCo state
            if t == t_obj_tp:
                T_obj_pert, ev = self.inject_object_pose_teleport(sim_state["T_obj_sim"])
                ev.timestep = t
                events.append(ev)
                self.sim_env.teleport_object(T_obj_pert)
                sim_state = self.sim_env.get_state()

            # (3) Sudden robot joint teleport directly in MuJoCo state
            if t == t_jnt_tp:
                _, ev = self.inject_robot_joint_teleport(sim_state["q_robot"])
                ev.timestep = t
                events.append(ev)
                self.sim_env.teleport_robot_joints(ev.delta_vector)
                sim_state = self.sim_env.get_state()

            states[t] = self._pack_state_vector(sim_state, self.state_dim).astype(np.float32)
            obj_poses[t] = sim_state["T_obj_sim"]

            if t in render_steps:
                rendered_frames.append(self.sim_env.render_rgb())

            # Closed-loop recovery controller driving robot joints & object back toward V2D reference
            q_ref_t = self.sim_env.keypoints_to_robot_q(v2d_ref.X_hand[t], v2d_ref.T_obj[t])
            obj_pos_err = v2d_ref.T_obj[t, :3, 3] - sim_state["T_obj_sim"][:3, 3]
            q_err = q_ref_t - sim_state["q_robot"]
            ctrl_expert = q_ref_t + kp_gain * q_err
            ctrl_expert[:3] += 0.5 * kp_gain * obj_pos_err

            # (1) Random action burst perturbation injected into executed actuator command
            if t == t_burst:
                ctrl_exec, ev = self.inject_action_burst(ctrl_expert)
                ev.timestep = t
                events.append(ev)
            else:
                ctrl_exec = ctrl_expert

            # Record clean expert recovery target for SFT while stepping real physics with executed action
            actions[t] = self._pack_action_vector(ctrl_expert, self.action_dim).astype(np.float32)
            sim_state = self.sim_env.step(ctrl_exec)

        # Ensure exactly 5 context RGB frames [5, 3, H_img, W_img]
        while len(rendered_frames) < 5:
            rendered_frames.append(self.sim_env.render_rgb())
        video_context = np.stack(rendered_frames[:5], axis=0).astype(np.float32)

        action_chunks = np.zeros((T, self.action_horizon, self.action_dim), dtype=np.float32)
        for t in range(T):
            for h in range(self.action_horizon):
                idx = min(t + h, T - 1)
                action_chunks[t, h] = actions[idx]

        return {
            "states": states,
            "actions": actions,
            "action_chunks": action_chunks,
            "object_poses": obj_poses,
            "video_context": video_context,
            "perturbation_events": events,
            "language_instruction": instruction,
        }
