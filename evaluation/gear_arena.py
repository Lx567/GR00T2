"""
GearArena Blind A/B Leaderboard & Sim-vs-Real Statistical Evaluation (Section 10, Appendices D.4 & F.5.3).

Implements all mathematical equations from the GR00T 2 whitepaper:
- **Pairwise Match Expansion & Eq. (7) Task-Normalized Match Weights**:
  Expands multi-policy shared `(task, scene_init)` trials into pairwise matches, dropping `0-0`
  double-failure ties while keeping `1-1` ties (`s_m = 0.5`) and `1-0`/`0-1` wins (`s_m in {1, 0}`),
  and computes task-normalized match weights:
      `w_m = 1 / (N_{p,q,t} * T_{p,q})`
- **Eqs. (4)–(5) — Bradley-Terry Model with Virtual Tie Anchor (`theta_0 = 1`) via Minorization-Maximization (MM)**:
  Iterates exact MM update until `||theta^{(r+1)} - theta^{(r)}||_inf < 1e-9`.
- **Eq. (6) — Centered Elo Rating Scale**:
      `Elo_i = 1500 + (400 / ln 10) * (ln theta_i - (1/P) * sum_{k=1}^P ln theta_k)`
- **Eq. (8) — Pairwise Expected Win Probability**:
      `P(A > B) = 1 / (1 + 10^{(Elo_B - Elo_A) / 400})`
- **500-Resample Scene/Task-Clustered Bootstrap Confidence Intervals**:
  Resamples `(task, scene_init)` trial clusters with replacement `B = 500` times and computes
  `95%` (`[2.5%, 97.5%]`) percentile confidence intervals.
- **Eq. (21) — Sim-vs-Real Pearson Correlation & Finite-Sample Binomial Noise Ceiling (Sec. F.5.3)**.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np


@dataclass
class SharedSceneTrial:
    """
    A single blind A/B/n evaluation cluster on a shared `(task_id, scene_id)` initial condition.
    `outcomes` maps `policy_name -> binary_outcome (0 or 1)` (or continuous score in `[0, 1]`).
    """

    task_id: str
    scene_id: str
    outcomes: Dict[str, float]


@dataclass
class PairwiseMatch:
    """Expanded pairwise comparison `(policy_i, policy_j)` with Eq. (7) task-normalized weight `w_m`."""

    task_id: str
    scene_id: str
    policy_i: str
    policy_j: str
    score_i: float  # s_m in {1.0, 0.5, 0.0}
    weight: float = 1.0  # w_m = 1 / (N_{p,q,t} * T_{p,q})


@dataclass
class GearArenaLeaderboardEntry:
    """Single policy row in the converged GearArena Elo leaderboard."""

    rank: int
    policy_name: str
    elo: float
    theta: float
    ci_lower_95: float
    ci_upper_95: float
    raw_win_rate: float
    num_matches: int


class GearArenaEvaluator:
    """
    GearArena Statistical Evaluation Engine implementing Eqs. (4)–(8) and Eq. (21).
    """

    def __init__(
        self,
        anchor_weight: float = 1.0,
        convergence_tol: float = 1e-9,
        max_mm_iterations: int = 10000,
        num_bootstrap_resamples: int = 500,
        seed: int = 42,
    ) -> None:
        self.anchor_weight = float(anchor_weight)
        self.convergence_tol = float(convergence_tol)
        self.max_mm_iterations = int(max_mm_iterations)
        self.num_bootstrap_resamples = int(num_bootstrap_resamples)
        self.seed = int(seed)

    @staticmethod
    def expand_trials_to_matches(
        trials: Sequence[Union[SharedSceneTrial, Dict[str, Any]]],
    ) -> Tuple[List[PairwiseMatch], List[str]]:
        """
        Expands shared `(task, scene_init)` trials into pairwise matches `(i, j)` and computes
        Eq. (7) task-normalized match weights:
            `w_m = 1 / (N_{p,q,t} * T_{p,q})`
        Rules (Sec. D.4):
        - Drops `0-0` double-failure ties (`outcome_i == 0 and outcome_j == 0`).
        - Keeps `1-1` double-success ties (`s_m = 0.5`).
        - Keeps `1-0` (`s_m = 1.0`) and `0-1` (`s_m = 0.0`) decisive outcomes.
        """
        parsed_trials: List[SharedSceneTrial] = []
        policy_set = set()

        for tr in trials:
            if isinstance(tr, SharedSceneTrial):
                parsed_trials.append(tr)
                policy_set.update(tr.outcomes.keys())
            else:
                t_id = str(tr.get("task_id", tr.get("task", "task_0")))
                s_id = str(tr.get("scene_id", tr.get("scene", "scene_0")))
                outcomes = dict(tr["outcomes"])
                parsed_trials.append(SharedSceneTrial(task_id=t_id, scene_id=s_id, outcomes=outcomes))
                policy_set.update(outcomes.keys())

        policies = sorted(policy_set)
        raw_matches: List[PairwiseMatch] = []

        # Count valid matches N_{p,q,t} for each unordered pair {p, q} and task t
        pair_task_counts: Dict[Tuple[str, str, str], int] = {}

        for tr in parsed_trials:
            present = sorted(tr.outcomes.keys())
            n_pres = len(present)
            for a_idx in range(n_pres):
                for b_idx in range(a_idx + 1, n_pres):
                    p = present[a_idx]
                    q = present[b_idx]
                    out_p = float(tr.outcomes[p])
                    out_q = float(tr.outcomes[q])

                    # Drop 0-0 double-failure ties
                    if out_p <= 0.0 and out_q <= 0.0:
                        continue

                    if abs(out_p - out_q) < 1e-6:
                        # 1-1 tie
                        s_m = 0.5
                    elif out_p > out_q:
                        s_m = 1.0
                    else:
                        s_m = 0.0

                    raw_matches.append(
                        PairwiseMatch(
                            task_id=tr.task_id,
                            scene_id=tr.scene_id,
                            policy_i=p,
                            policy_j=q,
                            score_i=s_m,
                            weight=1.0,
                        )
                    )
                    key = (p, q, tr.task_id)
                    pair_task_counts[key] = pair_task_counts.get(key, 0) + 1

        # Count T_{p,q}: number of distinct tasks where unordered pair {p, q} has N_{p,q,t} > 0
        pair_num_tasks: Dict[Tuple[str, str], int] = {}
        for (p, q, _t_id), count in pair_task_counts.items():
            if count > 0:
                pair_num_tasks[(p, q)] = pair_num_tasks.get((p, q), 0) + 1

        # Assign Eq. (7) task-normalized weight w_m = 1 / (N_{p,q,t} * T_{p,q})
        for m in raw_matches:
            n_pqt = pair_task_counts[(m.policy_i, m.policy_j, m.task_id)]
            t_pq = pair_num_tasks[(m.policy_i, m.policy_j)]
            m.weight = 1.0 / float(n_pqt * t_pq)

        return raw_matches, policies

    @staticmethod
    def compute_bradley_terry_log_likelihood(
        theta: np.ndarray,
        win_matrix: np.ndarray,
        total_weight_matrix: np.ndarray,
        anchor_weight: float = 1e-2,
    ) -> float:
        """
        Evaluates Eq. (4): Regularized Weighted Bradley-Terry Log-Likelihood with virtual anchor `theta_0 = 1`.
        """
        P = len(theta)
        ll = 0.0
        for i in range(P):
            for j in range(i + 1, P):
                n_ij = total_weight_matrix[i, j]
                if n_ij > 0.0:
                    w_ij = win_matrix[i, j]
                    w_ji = win_matrix[j, i]
                    denom = theta[i] + theta[j]
                    ll += w_ij * math.log(max(theta[i] / denom, 1e-30))
                    ll += w_ji * math.log(max(theta[j] / denom, 1e-30))
            if anchor_weight > 0.0:
                # Virtual 0.5-0.5 tie against anchor theta_0 = 1.0
                denom_0 = theta[i] + 1.0
                ll += 0.5 * anchor_weight * math.log(max(theta[i] / denom_0, 1e-30))
                ll += 0.5 * anchor_weight * math.log(max(1.0 / denom_0, 1e-30))
        return float(ll)

    def fit_bradley_terry_mm(
        self,
        win_matrix: np.ndarray,
        total_weight_matrix: np.ndarray,
    ) -> Tuple[np.ndarray, int, float]:
        """
        Solves Eqs. (4)–(5): Minorization-Maximization (MM) update with virtual tie anchor `theta_0 = 1.0`:
            `theta_i^{(r+1)} = (W_i + 0.5 * w_0) / (sum_{j != i} N_{i,j} / (theta_i^{(r)} + theta_j^{(r)}) + w_0 / (theta_i^{(r)} + 1))`
        until `||theta^{(r+1)} - theta^{(r)}||_inf < 1e-9`.

        Returns `(theta, num_iters, max_diff)`.
        """
        P = win_matrix.shape[0]
        theta = np.ones(P, dtype=np.float64)
        w0 = self.anchor_weight

        # Numerator for each policy i: total weighted wins + 0.5 * w0
        numerator = np.sum(win_matrix, axis=1) + 0.5 * w0

        max_diff = 0.0
        num_iters = 0
        for it in range(1, self.max_mm_iterations + 1):
            # Pairwise sum matrix: theta_i + theta_j
            pairwise_sum = theta[:, None] + theta[None, :]
            np.fill_diagonal(pairwise_sum, 1.0)  # diagonal of total_weight_matrix is 0

            denom = np.sum(total_weight_matrix / pairwise_sum, axis=1) + (w0 / (theta + 1.0))
            theta_next = numerator / np.maximum(denom, 1e-30)

            max_diff = float(np.max(np.abs(theta_next - theta)))
            theta = theta_next
            num_iters = it
            if max_diff < self.convergence_tol:
                break

        return theta, num_iters, max_diff

    @staticmethod
    def theta_to_elo(theta: np.ndarray, center: float = 1500.0) -> np.ndarray:
        """
        Eq. (6) — Centered Elo Rating Scale:
            `Elo_i = 1500 + (400 / ln 10) * (ln theta_i - (1/P) sum_{k=1}^P ln theta_k)`
        """
        th = np.maximum(np.asarray(theta, dtype=np.float64), 1e-30)
        log_th = np.log(th)
        mean_log_th = np.mean(log_th)
        scale = 400.0 / math.log(10.0)
        return center + scale * (log_th - mean_log_th)

    @staticmethod
    def expected_win_probability(
        elo_a: Union[float, np.ndarray],
        elo_b: Union[float, np.ndarray],
    ) -> Union[float, np.ndarray]:
        """
        Eq. (8) — Pairwise Expected Win Probability:
            `P(A > B) = 1 / (1 + 10^{(Elo_B - Elo_A) / 400})`
        """
        exponent = (np.asarray(elo_b, dtype=np.float64) - np.asarray(elo_a, dtype=np.float64)) / 400.0
        prob = 1.0 / (1.0 + np.power(10.0, exponent))
        if np.ndim(elo_a) == 0 and np.ndim(elo_b) == 0:
            return float(prob)
        return prob

    @staticmethod
    def _build_matrices_from_matches(
        matches: Sequence[PairwiseMatch],
        policy_to_idx: Dict[str, int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Constructs `win_matrix` `[P, P]`, `total_weight_matrix` `[P, P]`, and `match_counts` `[P]`."""
        P = len(policy_to_idx)
        win_mat = np.zeros((P, P), dtype=np.float64)
        tot_mat = np.zeros((P, P), dtype=np.float64)
        counts = np.zeros(P, dtype=np.int64)

        for m in matches:
            i = policy_to_idx[m.policy_i]
            j = policy_to_idx[m.policy_j]
            w = m.weight
            s_i = m.score_i
            win_mat[i, j] += w * s_i
            win_mat[j, i] += w * (1.0 - s_i)
            tot_mat[i, j] += w
            tot_mat[j, i] += w
            counts[i] += 1
            counts[j] += 1

        return win_mat, tot_mat, counts

    def evaluate_leaderboard(
        self,
        trials: Sequence[Union[SharedSceneTrial, Dict[str, Any]]],
        num_bootstrap: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Runs the full GearArena evaluation pipeline:
        1. Expands `(task, scene_init)` trials into pairwise matches (`0-0` dropped) with Eq. (7) weights.
        2. Fits Bradley-Terry strengths `theta` via MM update Eq. (5) to `< 1e-9` tolerance.
        3. Computes centered Elo ratings via Eq. (6) and pairwise win probability matrix via Eq. (8).
        4. Runs `B = 500` scene/task-clustered bootstrap resamples for `95%` confidence intervals.
        """
        parsed_trials: List[SharedSceneTrial] = [
            tr
            if isinstance(tr, SharedSceneTrial)
            else SharedSceneTrial(
                task_id=str(tr.get("task_id", tr.get("task", "task_0"))),
                scene_id=str(tr.get("scene_id", tr.get("scene", "scene_0"))),
                outcomes=dict(tr["outcomes"]),
            )
            for tr in trials
        ]

        matches, policies = self.expand_trials_to_matches(parsed_trials)
        P = len(policies)
        policy_to_idx = {p: idx for idx, p in enumerate(policies)}

        win_mat, tot_mat, counts = self._build_matrices_from_matches(matches, policy_to_idx)
        theta, mm_iters, mm_residual = self.fit_bradley_terry_mm(win_mat, tot_mat)
        elos = self.theta_to_elo(theta)
        log_likelihood = self.compute_bradley_terry_log_likelihood(
            theta, win_mat, tot_mat, anchor_weight=self.anchor_weight
        )

        # Pairwise expected win probability matrix P(i > j) via Eq. (8)
        win_prob_matrix = self.expected_win_probability(elos[:, None], elos[None, :])

        # Group trials by (task_id, scene_id) cluster for scene-clustered bootstrap
        cluster_map: Dict[Tuple[str, str], List[SharedSceneTrial]] = {}
        for tr in parsed_trials:
            key = (tr.task_id, tr.scene_id)
            cluster_map.setdefault(key, []).append(tr)
        cluster_keys = list(cluster_map.keys())
        num_clusters = len(cluster_keys)

        # Precompute per-cluster unnormalized pairwise match statistics for fast 500-resample bootstrap
        # For each cluster c: list of (i, j, task_idx, s_i)
        task_names = sorted({tr.task_id for tr in parsed_trials})
        task_to_idx = {t: idx for idx, t in enumerate(task_names)}
        T_total = len(task_names)

        cluster_matches: List[List[Tuple[int, int, int, float]]] = []
        for key in cluster_keys:
            c_list: List[Tuple[int, int, int, float]] = []
            for tr in cluster_map[key]:
                t_idx = task_to_idx[tr.task_id]
                present = sorted(tr.outcomes.keys())
                for a_i in range(len(present)):
                    for b_i in range(a_i + 1, len(present)):
                        p, q = present[a_i], present[b_i]
                        op, oq = float(tr.outcomes[p]), float(tr.outcomes[q])
                        if op <= 0.0 and oq <= 0.0:
                            continue
                        s_m = 0.5 if abs(op - oq) < 1e-6 else (1.0 if op > oq else 0.0)
                        c_list.append((policy_to_idx[p], policy_to_idx[q], t_idx, s_m))
            cluster_matches.append(c_list)

        B = self.num_bootstrap_resamples if num_bootstrap is None else int(num_bootstrap)
        rng = np.random.default_rng(self.seed)
        bootstrap_elos = np.zeros((B, P), dtype=np.float64)

        for b in range(B):
            sampled_indices = rng.integers(0, num_clusters, size=num_clusters)
            # Accumulate counts N_{p,q,t} and raw win sums W_{p,q,t}
            n_pqt = np.zeros((P, P, T_total), dtype=np.float64)
            w_pqt = np.zeros((P, P, T_total), dtype=np.float64)
            for c_idx in sampled_indices:
                for i, j, t_idx, s_m in cluster_matches[c_idx]:
                    n_pqt[i, j, t_idx] += 1.0
                    w_pqt[i, j, t_idx] += s_m

            b_win_mat = np.zeros((P, P), dtype=np.float64)
            b_tot_mat = np.zeros((P, P), dtype=np.float64)
            for i in range(P):
                for j in range(i + 1, P):
                    active_mask = n_pqt[i, j, :] > 0.0
                    t_pq = int(np.sum(active_mask))
                    if t_pq > 0:
                        # Under Eq. (7), each active task contributes weight 1 / T_{p,q}
                        # and i's weighted score on task t is (w_pqt[i,j,t] / n_pqt[i,j,t]) / T_{p,q}
                        task_win_frac = np.sum(w_pqt[i, j, active_mask] / n_pqt[i, j, active_mask]) / float(t_pq)
                        b_win_mat[i, j] = task_win_frac
                        b_win_mat[j, i] = 1.0 - task_win_frac
                        b_tot_mat[i, j] = 1.0
                        b_tot_mat[j, i] = 1.0

            b_theta, _, _ = self.fit_bradley_terry_mm(b_win_mat, b_tot_mat)
            bootstrap_elos[b] = self.theta_to_elo(b_theta)

        ci_lower = np.percentile(bootstrap_elos, 2.5, axis=0)
        ci_upper = np.percentile(bootstrap_elos, 97.5, axis=0)

        raw_win_rates = np.sum(win_mat, axis=1) / np.maximum(np.sum(tot_mat, axis=1), 1e-12)
        order = np.argsort(-elos)

        entries: List[GearArenaLeaderboardEntry] = []
        for rank_idx, p_idx in enumerate(order, start=1):
            entries.append(
                GearArenaLeaderboardEntry(
                    rank=rank_idx,
                    policy_name=policies[p_idx],
                    elo=float(elos[p_idx]),
                    theta=float(theta[p_idx]),
                    ci_lower_95=float(ci_lower[p_idx]),
                    ci_upper_95=float(ci_upper[p_idx]),
                    raw_win_rate=float(raw_win_rates[p_idx]),
                    num_matches=int(counts[p_idx]),
                )
            )

        return {
            "policies": policies,
            "theta": {policies[i]: float(theta[i]) for i in range(P)},
            "elo": {policies[i]: float(elos[i]) for i in range(P)},
            "ci_95": {policies[i]: (float(ci_lower[i]), float(ci_upper[i])) for i in range(P)},
            "leaderboard": entries,
            "matches": matches,
            "win_matrix": win_mat,
            "total_weight_matrix": tot_mat,
            "expected_win_prob_matrix": win_prob_matrix,
            "mm_iterations": mm_iters,
            "mm_max_diff": mm_residual,
            "log_likelihood": log_likelihood,
            "bootstrap_samples": bootstrap_elos,
            "num_bootstrap_resamples": B,
        }

    @staticmethod
    def compute_sim_real_correlation_and_noise_ceiling(
        p_sim: Sequence[float],
        p_real: Sequence[float],
        n_sim: Union[int, Sequence[int]] = 50,
        n_real: Union[int, Sequence[int]] = 20,
        num_mc_samples: int = 2000,
        seed: int = 42,
    ) -> Dict[str, float]:
        """
        Eq. (21) — Sim-vs-Real Pearson Correlation & Finite-Sample Binomial Noise Ceiling (Sec. F.5.3).

        Computes:
        1. Empirical Pearson correlation `r(p_sim, p_real)`:
               `r = cov(p_sim, p_real) / (std(p_sim) * std(p_real))`
        2. Finite-sample binomial noise ceiling `R_noise_ceiling` (Eq. 21) quantifying the maximum
           expected Pearson correlation achievable by a perfect simulator (`p_sim == p_real`) given
           finite evaluation trial counts `(N_sim, N_real)` due to binomial sampling variance
           `p_k (1 - p_k) / N`:
           - Analytical attenuation estimate:
                 `R_analytic = sqrt( (Var_true_sim / Var_obs_sim) * (Var_true_real / Var_obs_real) )`
           - Monte Carlo binomial resampling estimate over `num_mc_samples` draws:
                 `p_sim^(b) ~ Binomial(N_sim, p_hat) / N_sim`, `p_real^(b) ~ Binomial(N_real, p_hat) / N_real`
        3. Normalized correlation ratio `r / R_noise_ceiling`.
        """
        sim_arr = np.asarray(p_sim, dtype=np.float64)
        real_arr = np.asarray(p_real, dtype=np.float64)
        if sim_arr.shape != real_arr.shape or sim_arr.size < 2:
            raise ValueError("p_sim and p_real must have identical shape with at least 2 points")

        K = sim_arr.size
        n_sim_arr = np.full(K, float(n_sim), dtype=np.float64) if np.ndim(n_sim) == 0 else np.asarray(n_sim, dtype=np.float64)
        n_real_arr = np.full(K, float(n_real), dtype=np.float64) if np.ndim(n_real) == 0 else np.asarray(n_real, dtype=np.float64)

        # 1. Empirical Pearson correlation r(p_sim, p_real)
        sim_centered = sim_arr - np.mean(sim_arr)
        real_centered = real_arr - np.mean(real_arr)
        denom = float(np.linalg.norm(sim_centered) * np.linalg.norm(real_centered))
        pearson_r = float(np.sum(sim_centered * real_centered) / max(denom, 1e-12))

        # 2. Analytical variance attenuation noise ceiling (Eq. 21)
        var_obs_sim = float(np.var(sim_arr, ddof=1))
        var_obs_real = float(np.var(real_arr, ddof=1))

        # Binomial sampling error variance E[p_k (1 - p_k) / N_k]
        p_clipped_sim = np.clip(sim_arr, 0.01, 0.99)
        p_clipped_real = np.clip(real_arr, 0.01, 0.99)
        binom_noise_var_sim = float(np.mean(p_clipped_sim * (1.0 - p_clipped_sim) / np.maximum(n_sim_arr, 1.0)))
        binom_noise_var_real = float(np.mean(p_clipped_real * (1.0 - p_clipped_real) / np.maximum(n_real_arr, 1.0)))

        var_true_sim = max(var_obs_sim - binom_noise_var_sim, 0.15 * var_obs_sim)
        var_true_real = max(var_obs_real - binom_noise_var_real, 0.15 * var_obs_real)

        rel_sim = min(var_true_sim / max(var_obs_sim, 1e-12), 1.0)
        rel_real = min(var_true_real / max(var_obs_real, 1e-12), 1.0)
        r_ceiling_analytic = float(math.sqrt(rel_sim * rel_real))

        # 3. Monte Carlo binomial resampling noise ceiling under oracle agreement p_true = 0.5*(p_sim + p_real)
        p_consensus = np.clip(0.5 * (sim_arr + real_arr), 0.01, 0.99)
        rng = np.random.default_rng(seed)
        n_sim_int = np.maximum(np.round(n_sim_arr).astype(np.int64), 1)
        n_real_int = np.maximum(np.round(n_real_arr).astype(np.int64), 1)

        sim_draws = rng.binomial(n_sim_int[None, :], p_consensus[None, :], size=(num_mc_samples, K)) / n_sim_int[None, :]
        real_draws = rng.binomial(n_real_int[None, :], p_consensus[None, :], size=(num_mc_samples, K)) / n_real_int[None, :]

        sim_c = sim_draws - np.mean(sim_draws, axis=1, keepdims=True)
        real_c = real_draws - np.mean(real_draws, axis=1, keepdims=True)
        num_vec = np.sum(sim_c * real_c, axis=1)
        den_vec = np.linalg.norm(sim_c, axis=1) * np.linalg.norm(real_c, axis=1)
        valid = den_vec > 1e-12
        r_ceiling_mc = float(np.mean(num_vec[valid] / den_vec[valid])) if np.any(valid) else r_ceiling_analytic

        noise_ceiling = 0.5 * (r_ceiling_analytic + r_ceiling_mc)
        fraction_of_ceiling = float(pearson_r / max(noise_ceiling, 1e-12))

        return {
            "pearson_r": pearson_r,
            "noise_ceiling": float(noise_ceiling),
            "noise_ceiling_analytic": r_ceiling_analytic,
            "noise_ceiling_mc": r_ceiling_mc,
            "fraction_of_noise_ceiling": fraction_of_ceiling,
        }
