"""
GearArena Blind A/B Leaderboard & Sim-vs-Real Statistical Evaluation
(Sections 4.3, 4.5.2 & Appendices D.4, J.2.1).

Implements all mathematical equations from the GR00T 2 whitepaper:
- **Pairwise Match Expansion & Eq. (7) Per-Pair Task-Normalized Match Weights (App. D.4 p. 68)**:
  Expands multi-policy shared `(task, scene_init)` trials into pairwise matches, dropping `0-0`
  double-failure ties while keeping equal-grade ties (`s_m = 0.5`) and decisive wins (`1.0`/`0.0`),
  with exact per-pair per-task normalization:
      `w_m = 1 / |{m' : pair(m') = pair(m), task(m') = task(m)}|`
  so all matches of pair `(i, j)` on task `t` sum to total weight `1.0`.
- **Eqs. (4)–(5) — Bradley-Terry Model with Virtual Tie Anchor (`theta_0 = 1`, `anchor_weight = 1.0`)
  via Hunter (2004) Minorization-Maximization (MM)** converged to `||theta^{(r+1)} - theta^{(r)}||_inf < 1e-9`.
- **Eq. (6) — Centered Elo Rating Scale**:
      `Elo_i = 1500 + 400 * log10(p_i / p_bar)` where `p_bar` is the geometric mean strength.
- **Task-Clustered Bootstrap CIs (`B = 500`) with App. D.4 `< 3` Tasks Withholding Rule**:
  Re-derives Eq. (7) weights inside every bootstrap resample, produces both `95%` (`[2.5%, 97.5%]`)
  and `90%` (`[5%, 95%]`) percentile CIs, and withholds CIs (`ci_withheld=True`,
  `ci_low=ci_high=None`) whenever a checkpoint spans fewer than `3` tasks.
- **Eq. (8) — Paired Checkpoint Comparison & Expected Win Probability**:
      `P_boot(A > B) = (1 / B) * sum_{b=1}^B I[Elo_A^{(b)} > Elo_B^{(b)}]`
      `P_elo(A > B)  = 1 / (1 + 10^{(Elo_B - Elo_A) / 400})`
- **Eq. (21) — Exact Binomial Noise Ceiling (App. J.2.1 p. 121)**:
  Draws two independent binomial replicates `x_tilde_c`, `y_tilde_c` per checkpoint `c` and task `t`
  over `1,000` repetitions and returns the **exact median** of `corr(x_tilde, y_tilde)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass
class SharedSceneTrial:
    """
    A single blind A/B/n evaluation cluster on a shared `(task_id, scene_id)` initial condition.
    `outcomes` maps `policy_name -> binary_outcome (0 or 1)` (or continuous rubric score in `[0, 1]`).
    """

    task_id: str
    scene_id: str
    outcomes: Dict[str, float]


@dataclass
class PairwiseMatch:
    """Expanded pairwise comparison `(policy_i, policy_j)` with Eq. (7) per-pair per-task weight `w_m`."""

    task_id: str
    scene_id: str
    policy_i: str
    policy_j: str
    score_i: float  # s_m in {1.0, 0.5, 0.0}
    weight: float = 1.0  # Eq. (7): w_m = 1 / N_{p,q,t}


@dataclass
class GearArenaLeaderboardEntry:
    """Single policy row in the converged GearArena Elo leaderboard (App. D.4)."""

    rank: int
    policy_name: str
    elo: float
    theta: float
    ci_lower_95: Optional[float]
    ci_upper_95: Optional[float]
    raw_win_rate: float
    num_matches: int
    num_tasks: int = 0
    ci_withheld: bool = False
    ci_lower_90: Optional[float] = None
    ci_upper_90: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None


class GearArenaEvaluator:
    """
    GearArena Statistical Evaluation Engine implementing whitepaper Eqs. (4)–(8) & Eq. (21).
    """

    DEFAULT_ANCHOR_WEIGHT: float = 1.0  # 1 virtual tie against fixed anchor (App. D.4 p. 67)

    def __init__(
        self,
        anchor_weight: float = 1.0,
        convergence_tol: float = 1e-9,
        max_mm_iterations: int = 10000,
        num_bootstrap_resamples: int = 500,
        min_tasks_for_ci: int = 3,
        bootstrap_unit: str = "task",
        seed: int = 42,
    ) -> None:
        self.anchor_weight = float(anchor_weight)
        self.convergence_tol = float(convergence_tol)
        self.max_mm_iterations = int(max_mm_iterations)
        self.num_bootstrap_resamples = int(num_bootstrap_resamples)
        self.min_tasks_for_ci = int(min_tasks_for_ci)
        self.bootstrap_unit = str(bootstrap_unit).strip().lower()
        if self.bootstrap_unit not in ("task", "scene"):
            raise ValueError(f"bootstrap_unit must be 'task' or 'scene', got {bootstrap_unit!r}")
        self.seed = int(seed)

    @staticmethod
    def expand_trials_to_matches(
        trials: Sequence[Union[SharedSceneTrial, Dict[str, Any]]],
    ) -> Tuple[List[PairwiseMatch], List[str]]:
        """
        Expands shared `(task, scene_init)` trials into pairwise matches `(i, j)` and assigns
        exact Eq. (7) per-pair per-task normalized weights:
            `w_m = 1 / |{m' : pair(m') = pair(m), task(m') = task(m)}|`
        Rules (App. D.4 p. 67):
        - Drops `0-0` double-failure matches (`outcome_i <= 0 and outcome_j <= 0`).
        - Equal non-zero rubric grades count as ties (`s_m = 0.5`).
        - Decisive comparisons assign `s_m = 1.0` (`i > j`) or `0.0` (`i < j`).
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
                parsed_trials.append(
                    SharedSceneTrial(task_id=t_id, scene_id=s_id, outcomes=outcomes)
                )
                policy_set.update(outcomes.keys())

        policies = sorted(policy_set)
        raw_matches: List[PairwiseMatch] = []

        # Count valid matches N_{p,q,t} for each unordered pair {p, q} on task t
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

                    # Drop 0-0 double-failure matches (App. D.4 p. 67)
                    if out_p <= 0.0 and out_q <= 0.0:
                        continue

                    if abs(out_p - out_q) < 1e-6:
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

        # Exact Eq. (7): rescale all matches of pair (p, q) on task t to total weight 1.0
        for m in raw_matches:
            n_pqt = pair_task_counts[(m.policy_i, m.policy_j, m.task_id)]
            m.weight = 1.0 / float(n_pqt)

        return raw_matches, policies

    @staticmethod
    def compute_bradley_terry_log_likelihood(
        theta: np.ndarray,
        win_matrix: np.ndarray,
        total_weight_matrix: np.ndarray,
        anchor_weight: float = 1.0,
    ) -> float:
        """
        Evaluates Eq. (4): Regularized Weighted Bradley-Terry Log-Likelihood with virtual anchor
        `theta_0 = 1.0` and consistent default `anchor_weight = 1.0` (App. D.4 p. 67).
        """
        P = len(theta)
        ll = 0.0
        w0 = float(anchor_weight)
        for i in range(P):
            for j in range(i + 1, P):
                n_ij = total_weight_matrix[i, j]
                if n_ij > 0.0:
                    w_ij = win_matrix[i, j]
                    w_ji = win_matrix[j, i]
                    denom = theta[i] + theta[j]
                    ll += w_ij * math.log(max(theta[i] / denom, 1e-30))
                    ll += w_ji * math.log(max(theta[j] / denom, 1e-30))
            if w0 > 0.0:
                # 1 virtual tie (0.5 win each) against fixed anchor theta_0 = 1.0
                denom_0 = theta[i] + 1.0
                ll += 0.5 * w0 * math.log(max(theta[i] / denom_0, 1e-30))
                ll += 0.5 * w0 * math.log(max(1.0 / denom_0, 1e-30))
        return float(ll)

    def fit_bradley_terry_mm(
        self,
        win_matrix: np.ndarray,
        total_weight_matrix: np.ndarray,
        anchor_weight: Optional[float] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """
        Solves Eqs. (4)–(5): Hunter (2004) Minorization-Maximization (MM) update with virtual tie
        anchor `theta_0 = 1.0`:
            `p_i <- (W_i + 0.5 * w_0) / (sum_{j != i} n_{ij} / (p_i + p_j) + w_0 / (p_i + 1))`
        until `||p^{(r+1)} - p^{(r)}||_inf < convergence_tol` (`1e-9`).

        Returns `(theta, num_iters, max_diff)`.
        """
        P = win_matrix.shape[0]
        if P == 0:
            return np.zeros((0,), dtype=np.float64), 0, 0.0
        theta = np.ones(P, dtype=np.float64)
        w0 = self.anchor_weight if anchor_weight is None else float(anchor_weight)

        numerator = np.sum(win_matrix, axis=1) + 0.5 * w0

        max_diff = 0.0
        num_iters = 0
        for it in range(1, self.max_mm_iterations + 1):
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
        Eq. (6) — Centered Elo Rating Scale (App. D.4 p. 68):
            `Elo_i = 1500 + 400 * log10(p_i / p_bar)` where `p_bar = (prod_k p_k)^{1/P}`.
        """
        if len(theta) == 0:
            return np.zeros((0,), dtype=np.float64)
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
        Bradley-Terry / Elo expected pairwise win probability:
            `P(A > B) = 1 / (1 + 10^{(Elo_B - Elo_A) / 400})`
        """
        exponent = (
            np.asarray(elo_b, dtype=np.float64) - np.asarray(elo_a, dtype=np.float64)
        ) / 400.0
        prob = 1.0 / (1.0 + np.power(10.0, exponent))
        if np.ndim(elo_a) == 0 and np.ndim(elo_b) == 0:
            return float(prob)
        return prob

    @staticmethod
    def paired_bootstrap_comparison(
        bootstrap_samples: np.ndarray,
        policies: Sequence[str],
        policy_a: str,
        policy_b: str,
    ) -> Dict[str, Any]:
        """
        App. D.4 Eq. (8) — Paired Checkpoint Comparison Statistic:
            `P(A > B) = (1 / B) * sum_{b=1}^B I[Elo_A^{(b)} > Elo_B^{(b)}]`
        plus 95% and 90% percentile intervals on the paired gap `Elo_A^{(b)} - Elo_B^{(b)}`.
        """
        idx_map = {p: idx for idx, p in enumerate(policies)}
        ia, ib = idx_map[policy_a], idx_map[policy_b]
        diff = bootstrap_samples[:, ia] - bootstrap_samples[:, ib]
        return {
            "policy_a": policy_a,
            "policy_b": policy_b,
            "prob_a_beats_b": float(np.mean(diff > 0.0)),
            "elo_diff_mean": float(np.mean(diff)),
            "elo_diff_median": float(np.median(diff)),
            "elo_diff_ci_95": (
                float(np.percentile(diff, 2.5)),
                float(np.percentile(diff, 97.5)),
            ),
            "elo_diff_ci_90": (
                float(np.percentile(diff, 5.0)),
                float(np.percentile(diff, 95.0)),
            ),
        }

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
        min_tasks_for_ci: Optional[int] = None,
        bootstrap_unit: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Runs the full GearArena statistical leaderboard pipeline (App. D.4 Eqs. 4–8):
        1. Expands `(task, scene_init)` trials into pairwise matches (`0-0` dropped) with exact
           Eq. (7) per-pair task normalization (`w_m = 1 / N_{p,q,t}`).
        2. Fits Bradley-Terry strengths `theta` via MM update Eq. (5) to `< 1e-9` tolerance with
           virtual tie anchor `anchor_weight` (default `1.0`).
        3. Computes centered Elo ratings via Eq. (6) and pairwise expected win probabilities.
        4. Runs `B = 500` bootstrap resamples (resampling tasks with replacement by default,
           re-deriving Eq. (7) inside every resample!), computes `95%` and `90%` percentile CIs,
           Eq. (8) paired win probabilities `P(A > B)`, and **withholds CIs (`ci_withheld=True`,
           `ci_low=ci_high=None`) for any checkpoint spanning `< 3` tasks**.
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

        # Track distinct tasks spanned by each checkpoint in valid (non-dropped) matches
        policy_tasks: Dict[str, set] = {p: set() for p in policies}
        for m in matches:
            policy_tasks[m.policy_i].add(m.task_id)
            policy_tasks[m.policy_j].add(m.task_id)
        num_tasks_per_policy = {p: len(policy_tasks[p]) for p in policies}

        win_mat, tot_mat, counts = self._build_matrices_from_matches(matches, policy_to_idx)
        theta, mm_iters, mm_residual = self.fit_bradley_terry_mm(win_mat, tot_mat)
        elos = self.theta_to_elo(theta)
        log_likelihood = self.compute_bradley_terry_log_likelihood(
            theta, win_mat, tot_mat, anchor_weight=self.anchor_weight
        )

        # Pairwise expected win probability matrix P(i > j) from Elo ratings
        win_prob_matrix = self.expected_win_probability(elos[:, None], elos[None, :])

        # Build per-task and per-(task, scene) statistics for bootstrap resampling
        task_names = sorted({tr.task_id for tr in parsed_trials})
        task_to_idx = {t: idx for idx, t in enumerate(task_names)}
        T_total = len(task_names)

        # Precompute per-task Eq. (7)-normalized pair matrices for exact task-level bootstrap
        task_win_mats = np.zeros((T_total, P, P), dtype=np.float64)
        task_tot_mats = np.zeros((T_total, P, P), dtype=np.float64)

        cluster_map: Dict[Tuple[str, str], List[SharedSceneTrial]] = {}
        for tr in parsed_trials:
            cluster_map.setdefault((tr.task_id, tr.scene_id), []).append(tr)
        cluster_keys = list(cluster_map.keys())
        num_clusters = len(cluster_keys)

        raw_n_pqt = np.zeros((T_total, P, P), dtype=np.float64)
        raw_w_pqt = np.zeros((T_total, P, P), dtype=np.float64)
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
                        pi, pj = policy_to_idx[p], policy_to_idx[q]
                        c_list.append((pi, pj, t_idx, s_m))
                        raw_n_pqt[t_idx, pi, pj] += 1.0
                        raw_w_pqt[t_idx, pi, pj] += s_m
            cluster_matches.append(c_list)

        for t_idx in range(T_total):
            for i in range(P):
                for j in range(i + 1, P):
                    n_cnt = raw_n_pqt[t_idx, i, j]
                    if n_cnt > 0.0:
                        win_frac = raw_w_pqt[t_idx, i, j] / n_cnt
                        task_win_mats[t_idx, i, j] = win_frac
                        task_win_mats[t_idx, j, i] = 1.0 - win_frac
                        task_tot_mats[t_idx, i, j] = 1.0
                        task_tot_mats[t_idx, j, i] = 1.0

        B = self.num_bootstrap_resamples if num_bootstrap is None else int(num_bootstrap)
        unit = (self.bootstrap_unit if bootstrap_unit is None else str(bootstrap_unit).strip().lower())
        rng = np.random.default_rng(self.seed)
        bootstrap_elos = np.zeros((B, P), dtype=np.float64)

        for b in range(B):
            if unit == "task" and T_total >= 1:
                # App. D.4 p. 68: Resample tasks with replacement; re-derive Eq. (7) weights
                # inside each resample (each drawn task replicate contributes weight 1.0 per pair).
                sampled_tasks = rng.integers(0, T_total, size=T_total)
                b_win_mat = np.sum(task_win_mats[sampled_tasks], axis=0)
                b_tot_mat = np.sum(task_tot_mats[sampled_tasks], axis=0)
            else:
                # Scene-cluster bootstrap re-deriving Eq. (7) w_m = 1 / N^(b)_{p,q,t} per resample
                sampled_indices = rng.integers(0, max(num_clusters, 1), size=num_clusters)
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
                        active = n_pqt[i, j, :] > 0.0
                        t_pq = int(np.sum(active))
                        if t_pq > 0:
                            # Exact Eq. (7): each active task contributes weight 1.0
                            win_sum = float(np.sum(w_pqt[i, j, active] / n_pqt[i, j, active]))
                            b_win_mat[i, j] = win_sum
                            b_win_mat[j, i] = float(t_pq) - win_sum
                            b_tot_mat[i, j] = float(t_pq)
                            b_tot_mat[j, i] = float(t_pq)

            b_theta, _, _ = self.fit_bradley_terry_mm(b_win_mat, b_tot_mat)
            bootstrap_elos[b] = self.theta_to_elo(b_theta)

        # Eq. (8) paired bootstrap probability matrix P_boot(i > j)
        paired_boot_win_prob = np.zeros((P, P), dtype=np.float64)
        for i in range(P):
            for j in range(P):
                if i == j:
                    paired_boot_win_prob[i, j] = 0.5
                else:
                    paired_boot_win_prob[i, j] = float(
                        np.mean(bootstrap_elos[:, i] > bootstrap_elos[:, j])
                    )

        # Compute 95% and 90% CIs & enforce App. D.4 `< 3` tasks CI withholding rule
        min_t_ci = self.min_tasks_for_ci if min_tasks_for_ci is None else int(min_tasks_for_ci)
        raw_ci95_lo = np.percentile(bootstrap_elos, 2.5, axis=0) if B > 0 and P > 0 else np.zeros(P)
        raw_ci95_hi = np.percentile(bootstrap_elos, 97.5, axis=0) if B > 0 and P > 0 else np.zeros(P)
        raw_ci90_lo = np.percentile(bootstrap_elos, 5.0, axis=0) if B > 0 and P > 0 else np.zeros(P)
        raw_ci90_hi = np.percentile(bootstrap_elos, 95.0, axis=0) if B > 0 and P > 0 else np.zeros(P)

        ci_95: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        ci_90: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        ci_withheld: Dict[str, bool] = {}

        for idx, p_name in enumerate(policies):
            withheld = num_tasks_per_policy[p_name] < min_t_ci
            ci_withheld[p_name] = withheld
            if withheld:
                ci_95[p_name] = (None, None)
                ci_90[p_name] = (None, None)
            else:
                ci_95[p_name] = (float(raw_ci95_lo[idx]), float(raw_ci95_hi[idx]))
                ci_90[p_name] = (float(raw_ci90_lo[idx]), float(raw_ci90_hi[idx]))

        raw_win_rates = np.sum(win_mat, axis=1) / np.maximum(np.sum(tot_mat, axis=1), 1e-12)
        order = np.argsort(-elos)

        entries: List[GearArenaLeaderboardEntry] = []
        for rank_idx, p_idx in enumerate(order, start=1):
            p_name = policies[p_idx]
            lo95, hi95 = ci_95[p_name]
            lo90, hi90 = ci_90[p_name]
            entries.append(
                GearArenaLeaderboardEntry(
                    rank=rank_idx,
                    policy_name=p_name,
                    elo=float(elos[p_idx]),
                    theta=float(theta[p_idx]),
                    ci_lower_95=lo95,
                    ci_upper_95=hi95,
                    raw_win_rate=float(raw_win_rates[p_idx]),
                    num_matches=int(counts[p_idx]),
                    num_tasks=int(num_tasks_per_policy[p_name]),
                    ci_withheld=bool(ci_withheld[p_name]),
                    ci_lower_90=lo90,
                    ci_upper_90=hi90,
                    ci_low=lo95,
                    ci_high=hi95,
                )
            )

        return {
            "policies": policies,
            "theta": {policies[i]: float(theta[i]) for i in range(P)},
            "elo": {policies[i]: float(elos[i]) for i in range(P)},
            "ci_95": ci_95,
            "ci_90": ci_90,
            "ci_withheld": ci_withheld,
            "num_tasks_per_policy": num_tasks_per_policy,
            "min_tasks_for_ci": min_t_ci,
            "leaderboard": entries,
            "matches": matches,
            "win_matrix": win_mat,
            "total_weight_matrix": tot_mat,
            "expected_win_prob_matrix": win_prob_matrix,
            "paired_bootstrap_win_prob_matrix": paired_boot_win_prob,
            "mm_iterations": mm_iters,
            "mm_max_diff": mm_residual,
            "log_likelihood": log_likelihood,
            "anchor_weight": self.anchor_weight,
            "bootstrap_samples": bootstrap_elos,
            "num_bootstrap_resamples": B,
            "bootstrap_unit": unit,
        }

    @staticmethod
    def compute_binomial_noise_ceiling_eq21(
        p_hat_ct: Union[Sequence[float], np.ndarray],
        n_ct: Union[int, Sequence[int], np.ndarray],
        n_sim_ct: Optional[Union[int, Sequence[int], np.ndarray]] = None,
        task_mask: Optional[np.ndarray] = None,
        num_repetitions: int = 1000,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Exact GR00T 2 Whitepaper Eq. (21) Binomial Noise Ceiling (App. J.2.1 p. 121):

        For each checkpoint `c` and task `t` with empirical success rate `p_hat_{ct} = s_{ct} / n_{ct}`,
        draw two independent binomial replicates over `num_repetitions` (default `1,000`) repetitions:
            `x_tilde_c = (1 / T_c) * sum_t Bin(n_{ct}, p_hat_{ct}) / n_{ct}`
            `y_tilde_c = (1 / T_c) * sum_t Bin(n'_{ct}, p_hat_{ct}) / n'_{ct}`
        Compute `r_tilde = corr(x_tilde, y_tilde)` across all checkpoints `c = 1..C` in each
        repetition, and return the **exact median** of `r_tilde` across the `1,000` repetitions.

        Accepts either 2D `[C, T]` per-(checkpoint, task) arrays or 1D `[C]` checkpoint arrays.
        """
        p_arr = np.asarray(p_hat_ct, dtype=np.float64)
        if p_arr.ndim == 1:
            p_2d = p_arr[:, None]
        elif p_arr.ndim == 2:
            p_2d = p_arr
        else:
            raise ValueError(f"p_hat_ct must be 1D [C] or 2D [C, T], got shape {p_arr.shape}")

        C, T = p_2d.shape
        if C < 2:
            raise ValueError(f"Need at least 2 checkpoints to compute correlation ceiling, got {C}")

        p_valid = np.clip(p_2d, 0.0, 1.0)
        n_x = np.broadcast_to(np.asarray(n_ct, dtype=np.float64), (C, T))
        n_x_int = np.maximum(np.round(n_x).astype(np.int64), 1)
        if n_sim_ct is None:
            n_y_int = n_x_int
        else:
            n_y = np.broadcast_to(np.asarray(n_sim_ct, dtype=np.float64), (C, T))
            n_y_int = np.maximum(np.round(n_y).astype(np.int64), 1)

        if task_mask is not None:
            mask = np.broadcast_to(np.asarray(task_mask, dtype=np.float64) > 0.0, (C, T)).astype(
                np.float64
            )
        else:
            mask = np.ones((C, T), dtype=np.float64)
        t_counts = np.maximum(np.sum(mask, axis=1), 1.0)  # [C]

        R = max(int(num_repetitions), 1)
        rng = np.random.default_rng(int(seed))

        # Vectorized draw of [R, C, T] independent binomial replicates
        x_raw = rng.binomial(n_x_int[None, :, :], p_valid[None, :, :], size=(R, C, T)) / n_x_int[
            None, :, :
        ].astype(np.float64)
        y_raw = rng.binomial(n_y_int[None, :, :], p_valid[None, :, :], size=(R, C, T)) / n_y_int[
            None, :, :
        ].astype(np.float64)

        x_tilde = np.sum(x_raw * mask[None, :, :], axis=2) / t_counts[None, :]  # [R, C]
        y_tilde = np.sum(y_raw * mask[None, :, :], axis=2) / t_counts[None, :]  # [R, C]

        xc = x_tilde - np.mean(x_tilde, axis=1, keepdims=True)
        yc = y_tilde - np.mean(y_tilde, axis=1, keepdims=True)
        num = np.sum(xc * yc, axis=1)
        den = np.linalg.norm(xc, axis=1) * np.linalg.norm(yc, axis=1)
        valid = den > 1e-12
        r_samples = num[valid] / den[valid] if np.any(valid) else np.zeros((1,), dtype=np.float64)

        median_ceiling = float(np.median(r_samples))
        return {
            "noise_ceiling": median_ceiling,
            "noise_ceiling_median": median_ceiling,
            "noise_ceiling_mean": float(np.mean(r_samples)),
            "noise_ceiling_iqr": (
                float(np.percentile(r_samples, 25)),
                float(np.percentile(r_samples, 75)),
            ),
            "num_repetitions": R,
            "num_valid_repetitions": int(np.sum(valid)),
        }

    @staticmethod
    def compute_sim_real_correlation_and_noise_ceiling(
        p_sim: Union[Sequence[float], np.ndarray],
        p_real: Union[Sequence[float], np.ndarray],
        n_sim: Optional[Union[int, Sequence[int], np.ndarray]] = None,
        n_real: Union[int, Sequence[int], np.ndarray] = 20,
        task_mask: Optional[np.ndarray] = None,
        num_mc_samples: int = 1000,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Exact GR00T 2 Eq. (21) Sim-vs-Real Pearson Correlation & Binomial Noise Ceiling (App. J.2.1).

        Supports BOTH:
          - 2D `[C, T]` per-(checkpoint, task) matrices (`p_real`, `p_sim`, `n_real`, optional `n_sim`),
          - 1D `[C]` checkpoint-level success rate arrays.

        Removes all arbitrary variance floors and analytic/MC blend heuristics: `noise_ceiling`
        is strictly the **exact median** of `corr(x_tilde, y_tilde)` over `num_mc_samples`
        (default `1,000`) independent Eq. (21) binomial replicate draws!
        """
        sim_arr = np.asarray(p_sim, dtype=np.float64)
        real_arr = np.asarray(p_real, dtype=np.float64)

        if real_arr.ndim == 2:
            C, T = real_arr.shape
            if task_mask is not None:
                m_f = (np.asarray(task_mask) > 0.0).astype(np.float64)
            else:
                m_f = np.ones((C, T), dtype=np.float64)
            t_c = np.maximum(np.sum(m_f, axis=1), 1.0)
            real_ckpt = np.sum(real_arr * m_f, axis=1) / t_c
            if sim_arr.ndim == 2:
                if sim_arr.shape != real_arr.shape:
                    raise ValueError(
                        f"2D p_sim shape {sim_arr.shape} must match 2D p_real shape {real_arr.shape}"
                    )
                sim_ckpt = np.sum(sim_arr * m_f, axis=1) / t_c
            elif sim_arr.ndim == 1 and sim_arr.shape[0] == C:
                sim_ckpt = sim_arr
            else:
                raise ValueError(f"Incompatible p_sim shape {sim_arr.shape} for p_real {real_arr.shape}")
        elif real_arr.ndim == 1:
            if sim_arr.shape != real_arr.shape or real_arr.size < 2:
                raise ValueError(
                    "p_sim and p_real must have identical shape with at least 2 checkpoints"
                )
            sim_ckpt = sim_arr
            real_ckpt = real_arr
        else:
            raise ValueError(f"p_real must be 1D or 2D, got shape {real_arr.shape}")

        # 1. Empirical Pearson correlation r(p_sim, p_real) across checkpoints
        sim_c = sim_ckpt - np.mean(sim_ckpt)
        real_c = real_ckpt - np.mean(real_ckpt)
        denom = float(np.linalg.norm(sim_c) * np.linalg.norm(real_c))
        pearson_r = float(np.sum(sim_c * real_c) / max(denom, 1e-12))

        # 2. Exact Eq. (21) median binomial noise ceiling over `num_mc_samples` (default 1,000) reps
        ceil_res = GearArenaEvaluator.compute_binomial_noise_ceiling_eq21(
            p_hat_ct=real_arr,
            n_ct=n_real,
            n_sim_ct=n_sim,
            task_mask=task_mask,
            num_repetitions=num_mc_samples,
            seed=seed,
        )
        noise_ceiling = float(ceil_res["noise_ceiling"])
        fraction_of_ceiling = float(pearson_r / max(noise_ceiling, 1e-12))

        return {
            "pearson_r": pearson_r,
            "noise_ceiling": noise_ceiling,
            "noise_ceiling_median": noise_ceiling,
            "noise_ceiling_mean": float(ceil_res["noise_ceiling_mean"]),
            "noise_ceiling_iqr": ceil_res["noise_ceiling_iqr"],
            "num_repetitions": int(ceil_res["num_repetitions"]),
            "fraction_of_noise_ceiling": fraction_of_ceiling,
        }
