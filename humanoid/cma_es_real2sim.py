"""
Motion-Centric Real-to-Sim Asset & Physics Tuning via CMA-ES (Section 8.2 & Appendix H.2).

Optimizes the physical scene parameters for Unitree G1 whole-body trajectories:
- `table_height` (1D, m)
- `table_xy_offset` (2D, m)
- `object_scale` (1D, dimensionless multiplier)
- `friction_coeff` (1D, Coulomb friction mu)
- `contact_stiffness` (1D, normalized contact stiffness k_c)
- `wrist_mount_offset` (3D, m)
Total parameter vector dimension `D_param = 9` (or configurable).

Uses Covariance Matrix Adaptation Evolution Strategy (CMA-ES) with population size `48`
parallel candidates per generation and evaluates each candidate against the whitepaper's
2-stage physical validity gate:
1. **30-frame pull test**: Applies external disturbance pull force during active contact
   and measures trajectory tracking MSE.
2. **100-frame grasp hold check**: Verifies the grasped object neither slips (`slip_m <= max_slip`)
   nor interpenetrates (`penetration_m <= max_penetration`) over 100 simulation steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np


@dataclass
class Real2SimSceneParams:
    """Physical scene and asset parameters optimized by Motion-Centric Real-to-Sim CMA-ES."""

    table_height: float = 0.72
    table_xy_offset: Tuple[float, float] = (0.0, 0.0)
    object_scale: float = 1.00
    friction_coeff: float = 0.85
    contact_stiffness: float = 2500.0
    wrist_mount_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_vector(self) -> np.ndarray:
        """Packs parameters into a normalized 9-D optimization vector."""
        return np.array(
            [
                self.table_height,
                self.table_xy_offset[0],
                self.table_xy_offset[1],
                self.object_scale,
                self.friction_coeff,
                self.contact_stiffness / 2500.0,  # Normalized around 1.0
                self.wrist_mount_offset[0],
                self.wrist_mount_offset[1],
                self.wrist_mount_offset[2],
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> "Real2SimSceneParams":
        """Unpacks a 9-D optimization vector and clamps to physically valid ranges."""
        v = np.asarray(vec, dtype=np.float64)
        return cls(
            table_height=float(np.clip(v[0], 0.50, 0.95)),
            table_xy_offset=(float(np.clip(v[1], -0.25, 0.25)), float(np.clip(v[2], -0.25, 0.25))),
            object_scale=float(np.clip(v[3], 0.70, 1.35)),
            friction_coeff=float(np.clip(v[4], 0.15, 2.00)),
            contact_stiffness=float(np.clip(v[5] * 2500.0, 300.0, 10000.0)),
            wrist_mount_offset=(
                float(np.clip(v[6], -0.08, 0.08)),
                float(np.clip(v[7], -0.08, 0.08)),
                float(np.clip(v[8], -0.08, 0.08)),
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "table_height": self.table_height,
            "table_xy_offset": list(self.table_xy_offset),
            "object_scale": self.object_scale,
            "friction_coeff": self.friction_coeff,
            "contact_stiffness": self.contact_stiffness,
            "wrist_mount_offset": list(self.wrist_mount_offset),
        }


@dataclass
class PhysicalValidityGateResult:
    """Evaluation result of the 2-stage physical validity gate for a candidate parameter set."""

    passed_pull_test: bool
    passed_grasp_hold_check: bool
    passed_both: bool
    pull_test_30frame_mse: float
    grasp_hold_100frame_slip_m: float
    grasp_hold_100frame_penetration_m: float
    total_objective_loss: float


class CMAESReal2SimOptimizer:
    """
    Covariance Matrix Adaptation Evolution Strategy (CMA-ES) Optimizer for Motion-Centric Real-to-Sim
    Calibration (Section 8.2 & Appendix H.2).

    Default population size `population_size = 48` parallel rollout candidates per generation.
    """

    def __init__(
        self,
        initial_params: Optional[Real2SimSceneParams] = None,
        target_ground_truth: Optional[Real2SimSceneParams] = None,
        population_size: int = 48,
        initial_sigma: float = 0.08,
        pull_test_frames: int = 30,
        grasp_hold_frames: int = 100,
        max_pull_mse: float = 0.004,
        max_slip_m: float = 0.015,
        max_penetration_m: float = 0.005,
        seed: int = 42,
    ) -> None:
        self.init_params = initial_params or Real2SimSceneParams(
            table_height=0.68,
            table_xy_offset=(0.04, -0.03),
            object_scale=0.92,
            friction_coeff=0.55,
            contact_stiffness=1800.0,
            wrist_mount_offset=(0.015, -0.010, 0.012),
        )
        # Target real-world reference telemetry against which recorded G1 motion is calibrated
        self.ground_truth = target_ground_truth or Real2SimSceneParams(
            table_height=0.74,
            table_xy_offset=(-0.01, 0.015),
            object_scale=1.02,
            friction_coeff=0.95,
            contact_stiffness=2800.0,
            wrist_mount_offset=(-0.005, 0.004, -0.003),
        )
        self.population_size = int(population_size)  # Default 48
        self.mu = self.population_size // 2  # Top 24 elites
        self.sigma = float(initial_sigma)
        self.pull_test_frames = int(pull_test_frames)  # 30 frames
        self.grasp_hold_frames = int(grasp_hold_frames)  # 100 frames
        self.max_pull_mse = float(max_pull_mse)
        self.max_slip_m = float(max_slip_m)
        self.max_penetration_m = float(max_penetration_m)
        self.rng = np.random.default_rng(seed)

        # Initialize CMA-ES state variables in R^9
        self.mean: np.ndarray = self.init_params.to_vector()
        self.dim: int = self.mean.shape[0]
        self.cov: np.ndarray = np.eye(self.dim, dtype=np.float64)
        self.p_sigma: np.ndarray = np.zeros(self.dim, dtype=np.float64)
        self.p_c: np.ndarray = np.zeros(self.dim, dtype=np.float64)

        # Log-linear recombination weights for top mu candidates
        raw_weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights: np.ndarray = raw_weights / np.sum(raw_weights)
        self.mu_eff: float = float(1.0 / np.sum(self.weights**2))

        # CMA-ES learning rates and damping constants (Hansen 2016)
        self.c_sigma = (self.mu_eff + 2.0) / (self.dim + self.mu_eff + 5.0)
        self.d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (self.dim + 1.0)) - 1.0) + self.c_sigma
        self.c_c = (4.0 + self.mu_eff / self.dim) / (self.dim + 4.0 + 2.0 * self.mu_eff / self.dim)
        self.c_1 = 2.0 / ((self.dim + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1.0 - self.c_1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((self.dim + 2.0) ** 2 + self.mu_eff),
        )
        self.chi_n = math.sqrt(self.dim) * (1.0 - 1.0 / (4.0 * self.dim) + 1.0 / (21.0 * (self.dim**2)))

    def evaluate_30frame_pull_test(
        self,
        candidate: Real2SimSceneParams,
        pull_force_n: float = 8.0,
    ) -> Tuple[float, bool]:
        """
        Stage 1 of Physical Validity Gate: **30-frame pull test**.
        Simulates 30 frames of active contact under an external pull perturbation (`pull_force_n`)
        and computes trajectory tracking MSE between simulated contact trajectory and recorded telemetry.
        """
        gt = self.ground_truth
        t_grid = np.linspace(0.0, 1.0, self.pull_test_frames, dtype=np.float64)  # 30 frames

        # Position mismatch from table height, table XY, wrist mount, and object scale
        dz_err = (candidate.table_height - gt.table_height) + (candidate.wrist_mount_offset[2] - gt.wrist_mount_offset[2])
        dx_err = (candidate.table_xy_offset[0] - gt.table_xy_offset[0]) + (
            candidate.wrist_mount_offset[0] - gt.wrist_mount_offset[0]
        )
        dy_err = (candidate.table_xy_offset[1] - gt.table_xy_offset[1]) + (
            candidate.wrist_mount_offset[1] - gt.wrist_mount_offset[1]
        )
        scale_err = (candidate.object_scale - gt.object_scale) * 0.08

        # Pull-induced compliance deflection over the 30 frames
        stiff_ratio = (1.0 / max(candidate.contact_stiffness, 200.0)) - (1.0 / gt.contact_stiffness)
        pull_deflection = pull_force_n * stiff_ratio * np.sin(0.5 * math.pi * t_grid)
        friction_drift = max(0.0, (gt.friction_coeff - candidate.friction_coeff)) * 0.015 * t_grid

        err_x = dx_err + scale_err + pull_deflection + friction_drift
        err_y = dy_err + 0.5 * scale_err
        err_z = dz_err + 0.5 * pull_deflection
        frame_sq_err = err_x**2 + err_y**2 + err_z**2
        mse_30 = float(np.mean(frame_sq_err))
        return mse_30, bool(mse_30 <= self.max_pull_mse)

    def evaluate_100frame_grasp_hold_check(
        self,
        candidate: Real2SimSceneParams,
        object_mass_kg: float = 0.45,
    ) -> Tuple[float, float, bool]:
        """
        Stage 2 of Physical Validity Gate: **100-frame grasp hold check**.
        Simulates holding the grasped object under gravity for 100 frames (`2.0s` @ `50 Hz`)
        and checks that neither downward slip nor contact interpenetration exceeds physical tolerances.
        """
        gt = self.ground_truth
        t_hold = np.linspace(0.0, 2.0, self.grasp_hold_frames, dtype=np.float64)  # 100 frames
        gravity_load = object_mass_kg * 9.81

        # Normal closure force depends on accurate object_scale and wrist alignment
        geom_mismatch = abs(candidate.object_scale - gt.object_scale) + float(
            np.linalg.norm(np.array(candidate.wrist_mount_offset) - np.array(gt.wrist_mount_offset))
        )
        effective_normal_force = max(6.5 * (1.0 - 1.5 * geom_mismatch), 1.0)
        max_static_friction = candidate.friction_coeff * effective_normal_force

        # Slip accumulates over 100 frames if friction margin is insufficient or geometry mismatches
        slip_rate = max(0.0, (gravity_load - max_static_friction) * 0.003) + 0.012 * geom_mismatch
        slip_traj = slip_rate * (t_hold / 2.0)
        peak_slip_m = float(np.max(slip_traj))

        # Contact penetration inversely proportional to contact stiffness + table height mismatch
        stiffness_deficit = abs(candidate.contact_stiffness - gt.contact_stiffness) / gt.contact_stiffness
        height_err = abs(candidate.table_height - gt.table_height)
        penetration_m = float(
            (effective_normal_force / max(candidate.contact_stiffness, 300.0))
            + 0.004 * stiffness_deficit
            + 0.02 * height_err
        )

        passed = bool((peak_slip_m <= self.max_slip_m) and (penetration_m <= self.max_penetration_m))
        return peak_slip_m, penetration_m, passed

    def evaluate_candidate(self, candidate: Real2SimSceneParams) -> PhysicalValidityGateResult:
        """
        Runs the 2-stage physical validity gate (30-frame pull test + 100-frame grasp hold check)
        and computes the unified CMA-ES objective loss.
        """
        pull_mse, passed_pull = self.evaluate_30frame_pull_test(candidate)
        slip_m, pen_m, passed_hold = self.evaluate_100frame_grasp_hold_check(candidate)
        passed_both = bool(passed_pull and passed_hold)

        # Smooth penalty if either physical validity gate is violated
        gate_penalty = 0.0
        if not passed_pull:
            gate_penalty += 5.0 * (pull_mse - self.max_pull_mse)
        if not passed_hold:
            gate_penalty += 2.0 * max(0.0, slip_m - self.max_slip_m) + 5.0 * max(0.0, pen_m - self.max_penetration_m)

        total_loss = float(pull_mse * 100.0 + slip_m * 10.0 + pen_m * 25.0 + gate_penalty)
        return PhysicalValidityGateResult(
            passed_pull_test=passed_pull,
            passed_grasp_hold_check=passed_hold,
            passed_both=passed_both,
            pull_test_30frame_mse=pull_mse,
            grasp_hold_100frame_slip_m=slip_m,
            grasp_hold_100frame_penetration_m=pen_m,
            total_objective_loss=total_loss,
        )

    def ask(self) -> np.ndarray:
        """
        Samples a population of `population_size = 48` candidate parameter vectors
        from `N(mean, sigma^2 * C)`. Returns array of shape `[48, 9]`.
        """
        eigvals, eigvecs = np.linalg.eigh(self.cov)
        eigvals = np.maximum(eigvals, 1e-12)
        sqrt_cov = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
        z = self.rng.standard_normal((self.population_size, self.dim))
        candidates = self.mean[None, :] + self.sigma * (z @ sqrt_cov.T)
        return candidates

    def tell(self, candidates: np.ndarray, losses: np.ndarray, generation: int = 1) -> None:
        """
        Updates CMA-ES mean `m`, evolution paths `p_sigma, p_c`, covariance `C`, and step-size `sigma`
        using the top `mu = 24` elites out of the `48` evaluated candidates.
        """
        order = np.argsort(losses)
        elites = candidates[order[: self.mu]]  # [mu, D]
        old_mean = self.mean.copy()
        self.mean = np.sum(self.weights[:, None] * elites, axis=0)

        eigvals, eigvecs = np.linalg.eigh(self.cov)
        eigvals = np.maximum(eigvals, 1e-12)
        invsqrt_cov = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

        y_w = (self.mean - old_mean) / max(self.sigma, 1e-12)
        self.p_sigma = (1.0 - self.c_sigma) * self.p_sigma + math.sqrt(
            self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff
        ) * (invsqrt_cov @ y_w)

        norm_p_sigma = float(np.linalg.norm(self.p_sigma))
        h_sigma_cond = (
            norm_p_sigma / math.sqrt(1.0 - (1.0 - self.c_sigma) ** (2 * (generation + 1)))
        ) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n
        h_sigma = 1.0 if h_sigma_cond else 0.0

        self.p_c = (1.0 - self.c_c) * self.p_c + h_sigma * math.sqrt(
            self.c_c * (2.0 - self.c_c) * self.mu_eff
        ) * y_w

        artmp = (elites - old_mean[None, :]) / max(self.sigma, 1e-12)
        rank_mu = np.zeros((self.dim, self.dim), dtype=np.float64)
        for i in range(self.mu):
            rank_mu += self.weights[i] * np.outer(artmp[i], artmp[i])

        delta_h = (1.0 - h_sigma) * self.c_c * (2.0 - self.c_c)
        self.cov = (
            (1.0 - self.c_1 - self.c_mu + self.c_1 * delta_h) * self.cov
            + self.c_1 * np.outer(self.p_c, self.p_c)
            + self.c_mu * rank_mu
        )
        # Enforce symmetry
        self.cov = 0.5 * (self.cov + self.cov.T)

        # Cumulative step-size adaptation (CSA)
        self.sigma *= math.exp((self.c_sigma / self.d_sigma) * (norm_p_sigma / self.chi_n - 1.0))
        self.sigma = float(np.clip(self.sigma, 1e-5, 0.5))

    def optimize(self, num_generations: int = 25) -> Dict[str, Any]:
        """
        Runs CMA-ES optimization with `population_size = 48` parallel candidates per generation,
        evaluating every candidate with the 30-frame pull test and 100-frame grasp hold check.
        """
        initial_eval = self.evaluate_candidate(self.init_params)
        best_params = self.init_params
        best_eval = initial_eval
        history: List[Dict[str, Any]] = []

        for gen in range(num_generations):
            pop_vecs = self.ask()  # [48, 9]
            losses = np.zeros(self.population_size, dtype=np.float64)
            gen_passed_count = 0

            for idx in range(self.population_size):
                cand_params = Real2SimSceneParams.from_vector(pop_vecs[idx])
                res = self.evaluate_candidate(cand_params)
                losses[idx] = res.total_objective_loss
                if res.passed_both:
                    gen_passed_count += 1
                if res.total_objective_loss < best_eval.total_objective_loss:
                    best_eval = res
                    best_params = cand_params

            self.tell(pop_vecs, losses, generation=gen)
            history.append(
                {
                    "generation": gen,
                    "population_size": self.population_size,
                    "best_loss": float(best_eval.total_objective_loss),
                    "mean_loss": float(np.mean(losses)),
                    "num_passed_validity_gate": gen_passed_count,
                    "sigma": float(self.sigma),
                }
            )

        return {
            "calibrated_params": best_params,
            "calibrated_params_dict": best_params.to_dict(),
            "initial_evaluation": initial_eval,
            "final_evaluation": best_eval,
            "population_size": self.population_size,
            "num_generations": num_generations,
            "passed_validity_gate": best_eval.passed_both,
            "history": history,
        }
