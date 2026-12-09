"""
Noisy-Prefix Real-Time Chunking (RTC) Controller & App. I.2 Cross-Handoff Jerk Evaluation
(Sections 4.6.2 & Appendix I.2, Table 28).

Implements:
1. **True Neural WAM Noisy-Prefix RTC**:
   - Models asynchronous inference latency `d` (`d=4` / `160 ms` or `d=8` / `320 ms` at `25 Hz`)
     via an action queue (no wall-clock sleeps, per App. I.2).
   - Passes the clean committed queued prefix `a_{t:t+d}` directly into a `GR00T2WorldActionModel`
     (or `AcceleratorEngine` / custom policy callable accepting `committed_action_prefix`) during
     asynchronous replanning, vs. naive async (`committed_action_prefix=None`) on matched seeds.
2. **Explicit Optional C2 Quintic Hermite Boundary Post-Filter**:
   - Exact 5th-degree Quintic Hermite polynomial matching position, velocity, AND acceleration
     (`C^2` continuity) at both endpoints of the splice window.
   - Explicitly opt-in (`apply_c2_postfilter`), NEVER misrepresented as neural RTC conditioning.
3. **Exact Appendix I.2 Cross-Handoff Jerk Metric**:
   - Third finite differences `||a_{t+3} - 3 a_{t+2} + 3 a_{t+1} - a_t||_2 / dt^3` excluding
     gripper dimensions (canonical YAM `(9, 19)`) and startup frames, evaluated strictly across
     the **three 4-sample stencils** (`t in {b-3, b-2, b-1}`) crossing each old-to-new chunk
     handoff `b`, aggregating **episode-weighted `p95`** and **global `peak`** jerk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch


# Canonical YAM 32-D gripper indices matching `configs/model_config.py`
YAM_GRIPPER_INDICES: Tuple[int, ...] = (9, 19)


class JerkProfileArray(np.ndarray):
    """
    NumPy ndarray of third finite-difference jerk magnitudes
    `||a_{t+3} - 3 a_{t+2} + 3 a_{t+1} - a_t||_2 / dt^3`
    supporting both standard NumPy array ops and attribute/dict summary access
    (`peak_jerk`, `p95_jerk`, `mean_jerk`, `values`).
    """

    def __new__(cls, input_array: np.ndarray) -> "JerkProfileArray":
        obj = np.asarray(input_array, dtype=np.float64).view(cls)
        return obj

    @property
    def peak_jerk(self) -> float:
        return float(np.max(self)) if self.size > 0 else 0.0

    @property
    def p95_jerk(self) -> float:
        return float(np.percentile(self, 95)) if self.size > 0 else 0.0

    @property
    def mean_jerk(self) -> float:
        return float(np.mean(self)) if self.size > 0 else 0.0

    @property
    def values(self) -> np.ndarray:
        return np.asarray(self, dtype=np.float64)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            if key in ("peak_jerk", "max_jerk", "peak"):
                return self.peak_jerk
            if key in ("p95_jerk", "p95"):
                return self.p95_jerk
            if key in ("mean_jerk", "mean"):
                return self.mean_jerk
            if key in ("values", "jerk_profile", "jerk"):
                return np.asarray(self, dtype=np.float64)
            raise KeyError(f"Unknown JerkProfileArray key: {key!r}")
        return super().__getitem__(key)


def _select_active_action_dims(
    traj_np: np.ndarray,
    exclude_indices: Optional[Sequence[int]] = None,
) -> np.ndarray:
    if not exclude_indices:
        return traj_np
    dim = traj_np.shape[-1]
    excl = {int(i) for i in exclude_indices if 0 <= int(i) < dim}
    if not excl or len(excl) >= dim:
        return traj_np
    keep = [i for i in range(dim) if i not in excl]
    return traj_np[..., keep]


def compute_third_difference_jerk(
    trajectory: Union[np.ndarray, torch.Tensor],
    dt: float = 0.04,
    exclude_indices: Optional[Sequence[int]] = None,
) -> JerkProfileArray:
    """
    Computes third finite-difference smoothness metric (App. I.2):
        `j_t = ||a_{t+3} - 3 a_{t+2} + 3 a_{t+1} - a_t||_2 / dt^3`

    Args:
        trajectory: Executed action trajectory of shape `[T, D]` or `[B, T, D]`.
        dt: Control timestep in seconds (default `0.04s` for `25 Hz`).
        exclude_indices: Optional coordinate indices to exclude (e.g., YAM grippers `(9, 19)`).

    Returns:
        `JerkProfileArray` of shape `[T - 3]` or `[B, T - 3]`.
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")

    if isinstance(trajectory, torch.Tensor):
        traj_np = trajectory.detach().cpu().numpy().astype(np.float64)
    else:
        traj_np = np.asarray(trajectory, dtype=np.float64)

    if traj_np.shape[-2] < 4:
        raise ValueError(
            f"Trajectory length T must be >= 4 to compute third difference, got shape {traj_np.shape}"
        )

    active = _select_active_action_dims(traj_np, exclude_indices=exclude_indices)
    diff3 = (
        active[..., 3:, :]
        - 3.0 * active[..., 2:-1, :]
        + 3.0 * active[..., 1:-2, :]
        - active[..., :-3, :]
    ) / (float(dt) ** 3)

    jerk_mag = np.linalg.norm(diff3, axis=-1)
    return JerkProfileArray(jerk_mag)


def compute_cross_handoff_jerk(
    trajectory: Union[np.ndarray, torch.Tensor],
    handoff_indices: Sequence[int],
    dt: float = 0.04,
    exclude_indices: Optional[Sequence[int]] = None,
    startup_skip_steps: int = 0,
) -> Dict[str, Any]:
    """
    Exact GR00T 2 App. I.2 cross-handoff jerk evaluation.

    For each old-to-new chunk handoff boundary `b` (where `a_{b-1}` is the final command of the
    old chunk and `a_b` is the first command of the new chunk), evaluates third finite differences
    strictly across all **three 4-sample stencils** crossing `b`:
      - Stencil 0: `[b-3, b-2, b-1, b]` (`t = b - 3`)
      - Stencil 1: `[b-2, b-1, b, b+1]` (`t = b - 2`)
      - Stencil 2: `[b-1, b, b+1, b+2]` (`t = b - 1`)

    Excludes gripper indices (`exclude_indices`) and startup stencils starting before
    `startup_skip_steps`.
    """
    full_jerk = compute_third_difference_jerk(
        trajectory, dt=dt, exclude_indices=exclude_indices
    )
    if full_jerk.ndim != 1:
        raise ValueError(
            f"compute_cross_handoff_jerk expects a 2D [T, D] trajectory, got jerk shape {full_jerk.shape}"
        )
    max_t = full_jerk.shape[0] - 1  # largest valid start index t = T - 4
    min_t = max(int(startup_skip_steps), 0)

    stencil_starts: List[int] = []
    seen: set = set()
    per_handoff: List[Dict[str, Any]] = []

    for b_raw in handoff_indices:
        b = int(b_raw)
        valid_ts = [t for t in (b - 3, b - 2, b - 1) if min_t <= t <= max_t]
        vals = [float(full_jerk[t]) for t in valid_ts]
        per_handoff.append(
            {
                "handoff_index": b,
                "stencil_starts": valid_ts,
                "stencil_jerks": vals,
            }
        )
        for t in valid_ts:
            if t not in seen:
                seen.add(t)
                stencil_starts.append(t)

    stencil_starts.sort()
    if stencil_starts:
        crossing_values = JerkProfileArray(np.asarray(full_jerk[stencil_starts], dtype=np.float64))
    else:
        crossing_values = JerkProfileArray(np.zeros((0,), dtype=np.float64))

    return {
        "jerk_profile": crossing_values,
        "stencil_starts": stencil_starts,
        "per_handoff": per_handoff,
        "num_handoffs": len(handoff_indices),
        "num_stencils": int(crossing_values.size),
        "peak_jerk": crossing_values.peak_jerk,
        "p95_jerk": crossing_values.p95_jerk,
        "mean_jerk": crossing_values.mean_jerk,
    }


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Exact weighted quantile for episode-weighted App. I.2 `p95` aggregation."""
    if values.size == 0:
        return 0.0
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cum_w = np.cumsum(w_sorted)
    total_w = float(cum_w[-1])
    if total_w <= 0.0:
        return float(np.percentile(values, q * 100.0))
    cdf = cum_w / total_w
    return float(np.interp(q, cdf, v_sorted))


def evaluate_episodes_handoff_jerk(
    episodes: Sequence[Union[Tuple[Union[np.ndarray, torch.Tensor], Sequence[int]], Dict[str, Any]]],
    dt: float = 0.04,
    exclude_indices: Optional[Sequence[int]] = None,
    startup_skip_steps: int = 0,
) -> Dict[str, Any]:
    """
    Aggregates App. I.2 cross-handoff jerk across multiple episodes:
      - `episode_weighted_p95_jerk`: 95th percentile where every episode contributes equal weight
        (each crossing stencil in episode `e` receives weight `1 / (E * M_e)`).
      - `global_peak_jerk`: global maximum absolute jerk across all episodes' crossing stencils.
    """
    all_vals: List[np.ndarray] = []
    all_weights: List[np.ndarray] = []
    per_ep_p95: List[float] = []
    per_ep_peak: List[float] = []

    for ep in episodes:
        if isinstance(ep, dict):
            traj = ep["trajectory"]
            handoffs = ep["handoff_indices"]
        else:
            traj, handoffs = ep
        res = compute_cross_handoff_jerk(
            traj,
            handoff_indices=handoffs,
            dt=dt,
            exclude_indices=exclude_indices,
            startup_skip_steps=startup_skip_steps,
        )
        vals = res["jerk_profile"].values
        if vals.size > 0:
            all_vals.append(vals)
            all_weights.append(np.full(vals.shape, 1.0 / float(vals.size), dtype=np.float64))
            per_ep_p95.append(res["p95_jerk"])
            per_ep_peak.append(res["peak_jerk"])

    if not all_vals:
        return {
            "num_episodes": len(episodes),
            "total_stencils": 0,
            "episode_weighted_p95_jerk": 0.0,
            "mean_episode_p95_jerk": 0.0,
            "global_peak_jerk": 0.0,
            "per_episode_p95": [],
            "per_episode_peak": [],
        }

    flat_vals = np.concatenate(all_vals, axis=0)
    flat_weights = np.concatenate(all_weights, axis=0)
    flat_weights /= float(len(all_vals))

    return {
        "num_episodes": len(episodes),
        "total_stencils": int(flat_vals.size),
        "episode_weighted_p95_jerk": _weighted_quantile(flat_vals, flat_weights, 0.95),
        "mean_episode_p95_jerk": float(np.mean(per_ep_p95)),
        "global_peak_jerk": float(np.max(flat_vals)),
        "per_episode_p95": per_ep_p95,
        "per_episode_peak": per_ep_peak,
    }


# ---------------------------------------------------------------------------
# True C2 Quintic Hermite Boundary Refinement (Explicit Optional Post-Filter)
# ---------------------------------------------------------------------------


def c2_quintic_hermite_splice(
    committed_prefix: np.ndarray,
    new_chunk: np.ndarray,
    crossfade_steps: int = 6,
    dt: float = 0.04,
) -> np.ndarray:
    """
    True `C^2`-continuous Quintic Hermite spline boundary refinement across `[d : d + K]`.

    Matches position `p`, velocity `v`, AND acceleration `a` at BOTH endpoints:
      - Left anchor `t_0 = (d - 1) * dt`: `(p_0, v_0, a_0)` from exact 2nd-order backward
        differences of `committed_prefix`.
      - Right anchor `t_1 = (d + K) * dt`: `(p_1, v_1, a_1)` from exact 2nd-order forward
        (or central) differences of `new_chunk`.

    Evaluates the unique 5th-degree Hermite polynomial `p(u)` (`u in [0, 1]`) satisfying
    `p(0)=p_0, p'(0)=v_0, p''(0)=a_0, p(1)=p_1, p'(1)=v_1, p''(1)=a_1`.
    """
    pref = np.asarray(committed_prefix, dtype=np.float64)
    nxt = np.asarray(new_chunk, dtype=np.float64)
    d = pref.shape[0]
    H = nxt.shape[0]

    spliced = nxt.copy()
    spliced[:d] = pref

    rem = H - d
    if rem <= 1 or d < 1 or crossfade_steps <= 0:
        return spliced

    # Ensure right anchor index `m = d + K` lies strictly inside `nxt` (`m <= H - 1`)
    K = min(int(crossfade_steps), rem - 1)
    if K <= 0:
        return spliced

    # Left boundary (at index d - 1): exact position, velocity, acceleration
    p0 = pref[-1]
    if d >= 3:
        v0 = (3.0 * pref[-1] - 4.0 * pref[-2] + pref[-3]) / (2.0 * dt)
        a0 = (pref[-1] - 2.0 * pref[-2] + pref[-3]) / (dt * dt)
    elif d == 2:
        v0 = (pref[-1] - pref[-2]) / dt
        a0 = np.zeros_like(p0)
    else:
        v0 = np.zeros_like(p0)
        a0 = np.zeros_like(p0)

    # Right boundary (at index m = d + K): exact position, velocity, acceleration
    m = d + K
    p1 = nxt[m]
    if m + 2 < H:
        v1 = (-3.0 * nxt[m] + 4.0 * nxt[m + 1] - nxt[m + 2]) / (2.0 * dt)
        a1 = (nxt[m] - 2.0 * nxt[m + 1] + nxt[m + 2]) / (dt * dt)
    elif m + 1 < H and m - 1 >= 0:
        v1 = (nxt[m + 1] - nxt[m - 1]) / (2.0 * dt)
        a1 = (nxt[m + 1] - 2.0 * nxt[m] + nxt[m - 1]) / (dt * dt)
    elif m + 1 < H:
        v1 = (nxt[m + 1] - nxt[m]) / dt
        a1 = np.zeros_like(p1)
    else:
        v1 = (nxt[m] - nxt[m - 1]) / dt
        a1 = np.zeros_like(p1)

    L = float(K + 1) * dt
    u = np.arange(1, K + 1, dtype=np.float64) / float(K + 1)  # shape [K]
    u2 = u * u
    u3 = u2 * u
    u4 = u3 * u
    u5 = u4 * u

    # Exact C2 Quintic Hermite basis functions
    h00 = (1.0 - 10.0 * u3 + 15.0 * u4 - 6.0 * u5)[:, None]
    h10 = (u - 6.0 * u3 + 8.0 * u4 - 3.0 * u5)[:, None]
    h20 = (0.5 * (u2 - 3.0 * u3 + 3.0 * u4 - u5))[:, None]
    h01 = (10.0 * u3 - 15.0 * u4 + 6.0 * u5)[:, None]
    h11 = (-4.0 * u3 + 7.0 * u4 - 3.0 * u5)[:, None]
    h21 = (0.5 * (u3 - 2.0 * u4 + u5))[:, None]

    spliced[d : d + K] = (
        h00 * p0[None, :]
        + h10 * (L * v0)[None, :]
        + h20 * ((L * L) * a0)[None, :]
        + h01 * p1[None, :]
        + h11 * (L * v1)[None, :]
        + h21 * ((L * L) * a1)[None, :]
    )
    return spliced


# ---------------------------------------------------------------------------
# Neural Policy Invocation Adapter
# ---------------------------------------------------------------------------


def _call_policy_for_chunk(
    policy: Any,
    observation: Dict[str, Any],
    committed_action_prefix: Optional[np.ndarray],
    embodiment_tag: str = "yam",
    solver_schedule: str = "2v4a",
    initial_video_noise: Optional[torch.Tensor] = None,
    initial_action_noise: Optional[torch.Tensor] = None,
) -> np.ndarray:
    """Invoke a `GR00T2WorldActionModel`, `AcceleratorEngine`, or custom policy callable."""
    prefix_arg: Any = committed_action_prefix
    if hasattr(policy, "predict_action_chunk"):
        out = policy.predict_action_chunk(
            history_video=observation["history_video"],
            state=observation["state"],
            instructions=observation.get("instruction", "perform manipulation task"),
            embodiment_tag=observation.get("embodiment", embodiment_tag),
            solver_schedule=observation.get("solver_schedule", solver_schedule),
            committed_action_prefix=prefix_arg,
            initial_video_noise=initial_video_noise,
            initial_action_noise=initial_action_noise,
        )
    elif hasattr(policy, "sample_actions_and_video"):
        device = next(policy.parameters()).device
        vid_t = torch.as_tensor(observation["history_video"], dtype=torch.float32, device=device)
        st_t = torch.as_tensor(observation["state"], dtype=torch.float32, device=device)
        if st_t.dim() == 1:
            st_t = st_t.unsqueeze(0)
        pref_t: Optional[torch.Tensor] = None
        if committed_action_prefix is not None:
            pref_t = torch.as_tensor(committed_action_prefix, dtype=torch.float32, device=device)
            if pref_t.dim() == 2:
                pref_t = pref_t.unsqueeze(0)
        with torch.no_grad():
            out = policy.sample_actions_and_video(
                history_video=vid_t,
                state=st_t,
                instructions=observation.get("instruction", "perform manipulation task"),
                embodiment_tag=observation.get("embodiment", embodiment_tag),
                solver_schedule=observation.get("solver_schedule", solver_schedule),
                committed_action_prefix=pref_t,
                decode_video=False,
                initial_video_noise=initial_video_noise.to(device)
                if initial_video_noise is not None
                else None,
                initial_action_noise=initial_action_noise.to(device)
                if initial_action_noise is not None
                else None,
            )
    elif hasattr(policy, "infer"):
        out = policy.infer(
            history_video=observation["history_video"],
            state=observation["state"],
            instructions=observation.get("instruction", "perform manipulation task"),
            embodiment_tag=observation.get("embodiment", embodiment_tag),
            solver_schedule=observation.get("solver_schedule", solver_schedule),
            committed_action_prefix=prefix_arg,
            decode_video=False,
        )
    elif callable(policy):
        out = policy(observation, committed_action_prefix=prefix_arg)
    else:
        raise TypeError(f"Unsupported policy type for RTC controller: {type(policy).__name__}")

    actions = out["actions"] if isinstance(out, dict) else out
    arr = (
        actions.detach().cpu().numpy()
        if isinstance(actions, torch.Tensor)
        else np.asarray(actions, dtype=np.float64)
    )
    if arr.ndim == 3:
        arr = arr[0]
    return arr.astype(np.float64)


# ---------------------------------------------------------------------------
# Noisy-Prefix Real-Time Chunking (RTC) Controller
# ---------------------------------------------------------------------------


class NoisyPrefixRTCController:
    """
    Noisy-Prefix Real-Time Chunking (RTC) Controller (Section 4.6.2 & Appendix I.2).

    Manages asynchronous policy inference latency `d` (`d=4` steps / `160 ms` or `d=8` steps /
    `320 ms` at `25 Hz`):
    - **Neural WAM Conditioning**: Extracts the clean `d`-step committed queued prefix `a_{t:t+d}`
      and passes it directly into `GR00T2WorldActionModel` (`committed_action_prefix=prefix`),
      keeping training-time noise (`sigma = 0.1`) strictly separated from clean deployment prefixes.
    - **Optional C2 Post-Filter**: Explicit `apply_c2_postfilter` flag for `C^2` quintic Hermite
      boundary refinement (never silently conflated with neural RTC conditioning).
    - **Exact App. I.2 Cross-Handoff Jerk**: Tracks every old-to-new chunk handoff index `b` and
      evaluates the three 4-sample crossing stencils (`t in {b-3, b-2, b-1}`), excluding grippers.
    """

    def __init__(
        self,
        control_hz: float = 25.0,
        delay_steps: int = 4,  # d=4 (160ms @ 25Hz) or d=8 (320ms @ 25Hz)
        chunk_horizon: int = 48,
        execute_steps: int = 24,
        noise_sigma: float = 0.1,
        crossfade_steps: int = 6,
        model: Optional[Any] = None,
        embodiment_tag: str = "yam",
        solver_schedule: str = "2v4a",
        gripper_indices: Optional[Sequence[int]] = None,
    ) -> None:
        if delay_steps < 1:
            raise ValueError(f"delay_steps must be positive (typically 4 or 8), got {delay_steps}")
        self.control_hz = float(control_hz)
        self.dt = 1.0 / self.control_hz
        self.delay_steps = int(delay_steps)
        self.chunk_horizon = int(chunk_horizon)
        self.execute_steps = int(execute_steps)
        self.noise_sigma = float(noise_sigma)
        self.crossfade_steps = int(crossfade_steps)
        self.model = model
        self.embodiment_tag = str(embodiment_tag)
        self.solver_schedule = str(solver_schedule)
        self.gripper_indices: Optional[Tuple[int, ...]] = (
            tuple(int(i) for i in gripper_indices) if gripper_indices is not None else None
        )

        self._active_chunk: Optional[np.ndarray] = None
        self._cursor: int = 0
        self._executed_history: List[np.ndarray] = []
        self._handoff_indices: List[int] = []
        self._total_executed_steps: int = 0

    @property
    def delay_ms(self) -> float:
        """Inference latency `d * dt` in milliseconds (`160.0 ms` for `d=4`, `320.0 ms` for `d=8` at `25 Hz`)."""
        return self.delay_steps * self.dt * 1000.0

    @property
    def handoff_indices(self) -> List[int]:
        """Step indices `b` where execution transitioned from an old chunk (`b-1`) to a new chunk (`b`)."""
        return list(self._handoff_indices)

    def reset(self) -> None:
        """Clears the active chunk buffer, handoff markers, and execution history."""
        self._active_chunk = None
        self._cursor = 0
        self._executed_history.clear()
        self._handoff_indices.clear()
        self._total_executed_steps = 0

    def extract_committed_prefix(
        self,
        current_chunk: Optional[Union[np.ndarray, torch.Tensor]] = None,
        start_step: Optional[int] = None,
        training: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        Extracts the `d`-step committed action prefix `a_{t:t+d}` that will execute while the
        server computes the next chunk. Injects Gaussian noise `N(0, sigma^2 I)` (`sigma=0.1`)
        ONLY when `training=True`; deployment passes clean `a_{t:t+d}`.
        """
        chunk_src = (
            self._active_chunk
            if current_chunk is None
            else (
                current_chunk.detach().cpu().numpy()
                if isinstance(current_chunk, torch.Tensor)
                else np.asarray(current_chunk, dtype=np.float64)
            )
        )
        if chunk_src is None:
            raise ValueError("No active chunk available to extract committed prefix")

        idx = self._cursor if start_step is None else int(start_step)
        d = self.delay_steps
        prefix = chunk_src[idx : idx + d].copy()
        if prefix.shape[0] < d:
            pad = np.repeat(prefix[-1:, :], d - prefix.shape[0], axis=0)
            prefix = np.concatenate([prefix, pad], axis=0)

        if training and self.noise_sigma > 0.0:
            gen = rng or np.random.default_rng()
            prefix = prefix + self.noise_sigma * gen.standard_normal(prefix.shape)

        return prefix

    def splice_new_chunk(
        self,
        committed_prefix: Union[np.ndarray, torch.Tensor],
        new_chunk: Union[np.ndarray, torch.Tensor],
        apply_c2_postfilter: bool = True,
    ) -> np.ndarray:
        """
        Commits `committed_prefix` (`a_{t:t+d}`) into executed history, records the exact handoff
        index `b = total_executed_steps`, and loads `new_chunk` starting at step `d`.

        When `apply_c2_postfilter=True`, applies true `C^2` quintic Hermite boundary refinement
        across `[d : d + K]`. When `apply_c2_postfilter=False`, preserves the raw neural WAM
        output starting at `d` directly without post-hoc smoothing.
        """
        pref = (
            committed_prefix.detach().cpu().numpy()
            if isinstance(committed_prefix, torch.Tensor)
            else np.asarray(committed_prefix, dtype=np.float64)
        ).copy()
        nxt = (
            new_chunk.detach().cpu().numpy()
            if isinstance(new_chunk, torch.Tensor)
            else np.asarray(new_chunk, dtype=np.float64)
        ).copy()

        d = pref.shape[0]
        if apply_c2_postfilter:
            spliced = c2_quintic_hermite_splice(
                committed_prefix=pref,
                new_chunk=nxt,
                crossfade_steps=self.crossfade_steps,
                dt=self.dt,
            )
        else:
            spliced = nxt.copy()
            spliced[:d] = pref

        self._executed_history.append(pref.copy())
        self._total_executed_steps += d
        # Exact old-to-new chunk handoff occurs between index `b-1` (end of prefix) and `b` (`spliced[d]`)
        self._handoff_indices.append(self._total_executed_steps)

        self._active_chunk = spliced
        self._cursor = d
        return spliced

    def step_execution_window(self, num_post_prefix_steps: Optional[int] = None) -> np.ndarray:
        """
        Executes post-prefix commands `a_{t+d : t+execute_steps}` until the next replan trigger.
        """
        if self._active_chunk is None:
            raise ValueError("No active chunk loaded in NoisyPrefixRTCController")
        n_steps = (
            self.execute_steps - self.delay_steps
            if num_post_prefix_steps is None
            else int(num_post_prefix_steps)
        )
        n_steps = max(n_steps, 1)
        segment = self._active_chunk[self._cursor : self._cursor + n_steps].copy()
        self._cursor += segment.shape[0]
        self._executed_history.append(segment)
        self._total_executed_steps += segment.shape[0]
        return segment

    def get_executed_trajectory(self) -> np.ndarray:
        """Returns the full concatenated trajectory `[T_total, D]` executed across all chunks."""
        if not self._executed_history:
            return np.zeros((0, 1), dtype=np.float64)
        return np.concatenate(self._executed_history, axis=0)

    def predict_next_chunk(
        self,
        observation: Dict[str, Any],
        policy: Optional[Any] = None,
        use_rtc_prefix: bool = True,
        apply_c2_postfilter: bool = False,
        initial_video_noise: Optional[torch.Tensor] = None,
        initial_action_noise: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Run real neural policy inference with clean committed RTC prefix conditioning."""
        active_policy = policy if policy is not None else self.model
        if active_policy is None:
            raise ValueError("Provide `policy` or initialize controller with `model=...`")

        prefix: Optional[np.ndarray] = None
        if use_rtc_prefix and self._active_chunk is not None:
            prefix = self.extract_committed_prefix(training=False)

        raw_chunk = _call_policy_for_chunk(
            policy=active_policy,
            observation=observation,
            committed_action_prefix=prefix,
            embodiment_tag=self.embodiment_tag,
            solver_schedule=self.solver_schedule,
            initial_video_noise=initial_video_noise,
            initial_action_noise=initial_action_noise,
        )

        if prefix is not None:
            spliced = self.splice_new_chunk(
                committed_prefix=prefix,
                new_chunk=raw_chunk,
                apply_c2_postfilter=apply_c2_postfilter,
            )
        else:
            self._active_chunk = raw_chunk.copy()
            self._cursor = 0
            spliced = raw_chunk.copy()

        return {
            "raw_chunk": raw_chunk,
            "active_chunk": spliced,
            "committed_prefix": prefix,
            "used_neural_rtc": prefix is not None,
            "applied_c2_postfilter": bool(apply_c2_postfilter and prefix is not None),
        }

    def run_neural_rtc_rollout(
        self,
        observations: Sequence[Dict[str, Any]],
        policy: Optional[Any] = None,
        use_rtc_prefix: bool = True,
        apply_c2_postfilter: bool = False,
        replan_interval: Optional[int] = None,
        seed: int = 42,
        exclude_indices: Optional[Sequence[int]] = None,
        startup_skip_steps: int = 0,
    ) -> Dict[str, Any]:
        """
        Simulates a full multi-chunk asynchronous rollout with a live neural WAM / policy.

        Models fixed inference delay `d` (`delay_steps`) via an action queue (no wall-clock
        sleeps, per App. I.2) and replans every `replan_interval` steps (default `execute_steps`,
        or `8` commands at `25 Hz` per App. I.2).
        """
        active_policy = policy if policy is not None else self.model
        if active_policy is None:
            raise ValueError("Provide `policy` or initialize controller with `model=...`")
        if len(observations) < 2:
            raise ValueError("Need at least 2 observation steps for a multi-chunk RTC rollout")

        stride = int(replan_interval) if replan_interval is not None else max(self.execute_steps, self.delay_steps)
        d = self.delay_steps
        if stride < d:
            raise ValueError(f"replan_interval ({stride}) must be >= delay_steps ({d})")

        # Prepare deterministic per-step initial noise if running a GR00T2WorldActionModel
        is_wam = hasattr(active_policy, "sample_actions_and_video") and hasattr(active_policy, "config")
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        per_step_v_noise: List[Optional[torch.Tensor]] = []
        per_step_a_noise: List[Optional[torch.Tensor]] = []

        if is_wam:
            cfg = active_policy.config
            spec = active_policy.router.get_spec(self.embodiment_tag)
            first_vid = torch.as_tensor(observations[0]["history_video"])
            n_cam = int(first_vid.shape[1]) if first_vid.dim() == 6 else 1
            for _ in observations:
                per_step_v_noise.append(
                    torch.randn(
                        (1, n_cam, 1, cfg.vae_latent_channels, cfg.latent_height, cfg.latent_width),
                        generator=gen,
                        dtype=torch.float32,
                    )
                )
                per_step_a_noise.append(
                    torch.randn(
                        (1, spec.action_horizon, spec.action_dim),
                        generator=gen,
                        dtype=torch.float32,
                    )
                )
        else:
            per_step_v_noise = [None] * len(observations)
            per_step_a_noise = [None] * len(observations)

        self.reset()
        # Step 0: initial chunk (no prior committed prefix exists yet)
        first_chunk = _call_policy_for_chunk(
            policy=active_policy,
            observation=observations[0],
            committed_action_prefix=None,
            embodiment_tag=self.embodiment_tag,
            solver_schedule=self.solver_schedule,
            initial_video_noise=per_step_v_noise[0],
            initial_action_noise=per_step_a_noise[0],
        )
        self._active_chunk = first_chunk.copy()
        self._cursor = 0
        # Execute initial commands before the first async replan finishes at `stride`
        init_pre_delay = max(stride - d, 0)
        if init_pre_delay > 0:
            seg0 = self._active_chunk[:init_pre_delay].copy()
            self._executed_history.append(seg0)
            self._total_executed_steps += seg0.shape[0]
            self._cursor = seg0.shape[0]

        prefixes_passed: List[Optional[np.ndarray]] = [None]
        raw_chunks: List[np.ndarray] = [first_chunk]

        for step_idx in range(1, len(observations)):
            queued_prefix = self.extract_committed_prefix(training=False)
            cond_prefix = queued_prefix if use_rtc_prefix else None
            prefixes_passed.append(cond_prefix.copy() if cond_prefix is not None else None)

            nxt_chunk = _call_policy_for_chunk(
                policy=active_policy,
                observation=observations[step_idx],
                committed_action_prefix=cond_prefix,
                embodiment_tag=self.embodiment_tag,
                solver_schedule=self.solver_schedule,
                initial_video_noise=per_step_v_noise[step_idx],
                initial_action_noise=per_step_a_noise[step_idx],
            )
            raw_chunks.append(nxt_chunk)

            # Robot executes `queued_prefix` during the d-step latency, then switches to `nxt_chunk[d:]`
            self.splice_new_chunk(
                committed_prefix=queued_prefix,
                new_chunk=nxt_chunk,
                apply_c2_postfilter=bool(apply_c2_postfilter and use_rtc_prefix),
            )
            post_steps = max(stride - d, 1)
            self.step_execution_window(num_post_prefix_steps=post_steps)

        traj = self.get_executed_trajectory()
        excl = exclude_indices if exclude_indices is not None else self.gripper_indices
        full_jerk = compute_third_difference_jerk(traj, dt=self.dt, exclude_indices=excl)
        handoff_res = compute_cross_handoff_jerk(
            traj,
            handoff_indices=self._handoff_indices,
            dt=self.dt,
            exclude_indices=excl,
            startup_skip_steps=startup_skip_steps,
        )

        return {
            "trajectory": traj,
            "raw_chunks": raw_chunks,
            "committed_prefixes": prefixes_passed,
            "handoff_indices": list(self._handoff_indices),
            "full_jerk": full_jerk,
            "handoff_jerk": handoff_res,
            "used_neural_wam_conditioning": bool(use_rtc_prefix),
            "applied_c2_postfilter": bool(apply_c2_postfilter and use_rtc_prefix),
        }

    def compare_rtc_vs_naive(
        self,
        raw_policy_chunks: Optional[List[Union[np.ndarray, torch.Tensor]]] = None,
        *,
        model: Optional[Any] = None,
        observations: Optional[Sequence[Dict[str, Any]]] = None,
        apply_c2_postfilter: Optional[bool] = None,
        replan_interval: Optional[int] = None,
        seed: int = 42,
        exclude_indices: Optional[Sequence[int]] = None,
        startup_skip_steps: int = 0,
    ) -> Dict[str, Any]:
        """
        Compares asynchronous execution under delay `d` (`160 ms` or `320 ms` at `25 Hz`):

        1. **Neural WAM Mode** (when `model` or `self.model` AND `observations` are provided):
           Runs **TRUE Noisy-Prefix RTC** by passing clean committed prefix `a_{t:t+d}` into
           `model.sample_actions_and_video(..., committed_action_prefix=prefix)` vs. **Naive Async**
           (`committed_action_prefix=None`) on matched observations & identical initial noise.
           By default `apply_c2_postfilter=False` so pure neural RTC is measured honestly without
           post-hoc spline smoothing!
        2. **Offline Precomputed-Chunk Mode** (when `raw_policy_chunks` is supplied without a
           live model): explicitly reports `used_neural_wam_conditioning=False` and evaluates
           explicit `C^2` quintic Hermite boundary post-filtering vs. abrupt chunk switching.
        """
        active_policy = model if model is not None else self.model
        excl = exclude_indices if exclude_indices is not None else self.gripper_indices

        # --- Path 1: Genuine Neural WAM Noisy-Prefix RTC vs. Naive Async ---
        if active_policy is not None and observations is not None:
            use_postfilter = False if apply_c2_postfilter is None else bool(apply_c2_postfilter)

            naive_run = self.run_neural_rtc_rollout(
                observations=observations,
                policy=active_policy,
                use_rtc_prefix=False,
                apply_c2_postfilter=False,
                replan_interval=replan_interval,
                seed=seed,
                exclude_indices=excl,
                startup_skip_steps=startup_skip_steps,
            )
            rtc_run = self.run_neural_rtc_rollout(
                observations=observations,
                policy=active_policy,
                use_rtc_prefix=True,
                apply_c2_postfilter=use_postfilter,
                replan_interval=replan_interval,
                seed=seed,
                exclude_indices=excl,
                startup_skip_steps=startup_skip_steps,
            )

            naive_jerk = naive_run["full_jerk"]
            rtc_jerk = rtc_run["full_jerk"]
            naive_ho = naive_run["handoff_jerk"]
            rtc_ho = rtc_run["handoff_jerk"]

            peak_red = (
                100.0
                * (naive_jerk.peak_jerk - rtc_jerk.peak_jerk)
                / max(naive_jerk.peak_jerk, 1e-12)
            )
            p95_red = (
                100.0
                * (naive_jerk.p95_jerk - rtc_jerk.p95_jerk)
                / max(naive_jerk.p95_jerk, 1e-12)
            )
            ho_peak_red = (
                100.0
                * (naive_ho["peak_jerk"] - rtc_ho["peak_jerk"])
                / max(naive_ho["peak_jerk"], 1e-12)
            )
            ho_p95_red = (
                100.0
                * (naive_ho["p95_jerk"] - rtc_ho["p95_jerk"])
                / max(naive_ho["p95_jerk"], 1e-12)
            )

            return {
                "evaluation_mode": (
                    "neural_rtc_with_c2_postfilter" if use_postfilter else "pure_neural_rtc"
                ),
                "used_neural_wam_conditioning": True,
                "applied_c2_postfilter": use_postfilter,
                "delay_steps": self.delay_steps,
                "delay_ms": self.delay_ms,
                "naive_trajectory": naive_run["trajectory"],
                "rtc_trajectory": rtc_run["trajectory"],
                "naive_handoff_indices": naive_run["handoff_indices"],
                "rtc_handoff_indices": rtc_run["handoff_indices"],
                "naive_jerk": naive_jerk,
                "rtc_jerk": rtc_jerk,
                "naive_peak_jerk": naive_jerk.peak_jerk,
                "rtc_peak_jerk": rtc_jerk.peak_jerk,
                "naive_p95_jerk": naive_jerk.p95_jerk,
                "rtc_p95_jerk": rtc_jerk.p95_jerk,
                "peak_jerk_reduction_pct": float(peak_red),
                "p95_jerk_reduction_pct": float(p95_red),
                "naive_handoff_jerk": naive_ho,
                "rtc_handoff_jerk": rtc_ho,
                "naive_handoff_peak_jerk": naive_ho["peak_jerk"],
                "rtc_handoff_peak_jerk": rtc_ho["peak_jerk"],
                "naive_handoff_p95_jerk": naive_ho["p95_jerk"],
                "rtc_handoff_p95_jerk": rtc_ho["p95_jerk"],
                "handoff_peak_jerk_reduction_pct": float(ho_peak_red),
                "handoff_p95_jerk_reduction_pct": float(ho_p95_red),
                "rtc_committed_prefixes": rtc_run["committed_prefixes"],
                "rtc_raw_chunks": rtc_run["raw_chunks"],
                "naive_raw_chunks": naive_run["raw_chunks"],
            }

        # --- Path 2: Offline Precomputed Chunks (Explicit C2 Post-Filter Comparison) ---
        if raw_policy_chunks is None or len(raw_policy_chunks) < 2:
            raise ValueError(
                "Provide either `(model, observations)` for neural RTC evaluation or at least 2 `raw_policy_chunks`."
            )

        chunks = [
            c.detach().cpu().numpy().astype(np.float64)
            if isinstance(c, torch.Tensor)
            else np.asarray(c, dtype=np.float64)
            for c in raw_policy_chunks
        ]
        use_postfilter = True if apply_c2_postfilter is None else bool(apply_c2_postfilter)

        # 1. Naive abrupt chunk switching
        naive_segments = [c[: self.execute_steps] for c in chunks]
        naive_handoffs = [self.execute_steps * i for i in range(1, len(chunks))]
        naive_traj = np.concatenate(naive_segments, axis=0)
        naive_jerk = compute_third_difference_jerk(naive_traj, dt=self.dt, exclude_indices=excl)
        naive_ho = compute_cross_handoff_jerk(
            naive_traj,
            handoff_indices=naive_handoffs,
            dt=self.dt,
            exclude_indices=excl,
            startup_skip_steps=startup_skip_steps,
        )

        # 2. Explicit C2 quintic Hermite boundary post-filter on offline chunks
        self.reset()
        self._active_chunk = chunks[0].copy()
        self._cursor = 0
        init_steps = max(self.execute_steps - self.delay_steps, 1)
        seg0 = self._active_chunk[:init_steps].copy()
        self._executed_history.append(seg0)
        self._total_executed_steps += seg0.shape[0]
        self._cursor = init_steps

        for next_chunk in chunks[1:]:
            prefix = self.extract_committed_prefix(training=False)
            self.splice_new_chunk(prefix, next_chunk, apply_c2_postfilter=use_postfilter)
            self.step_execution_window()

        rtc_traj = self.get_executed_trajectory()
        rtc_jerk = compute_third_difference_jerk(rtc_traj, dt=self.dt, exclude_indices=excl)
        rtc_ho = compute_cross_handoff_jerk(
            rtc_traj,
            handoff_indices=self._handoff_indices,
            dt=self.dt,
            exclude_indices=excl,
            startup_skip_steps=startup_skip_steps,
        )

        peak_reduction_pct = (
            100.0 * (naive_jerk.peak_jerk - rtc_jerk.peak_jerk) / max(naive_jerk.peak_jerk, 1e-12)
        )
        p95_reduction_pct = (
            100.0 * (naive_jerk.p95_jerk - rtc_jerk.p95_jerk) / max(naive_jerk.p95_jerk, 1e-12)
        )
        ho_peak_red = (
            100.0
            * (naive_ho["peak_jerk"] - rtc_ho["peak_jerk"])
            / max(naive_ho["peak_jerk"], 1e-12)
        )
        ho_p95_red = (
            100.0
            * (naive_ho["p95_jerk"] - rtc_ho["p95_jerk"])
            / max(naive_ho["p95_jerk"], 1e-12)
        )

        return {
            "evaluation_mode": "offline_c2_postfilter_only",
            "used_neural_wam_conditioning": False,
            "applied_c2_postfilter": use_postfilter,
            "delay_steps": self.delay_steps,
            "delay_ms": self.delay_ms,
            "naive_trajectory": naive_traj,
            "rtc_trajectory": rtc_traj,
            "naive_handoff_indices": naive_handoffs,
            "rtc_handoff_indices": list(self._handoff_indices),
            "naive_jerk": naive_jerk,
            "rtc_jerk": rtc_jerk,
            "naive_peak_jerk": naive_jerk.peak_jerk,
            "rtc_peak_jerk": rtc_jerk.peak_jerk,
            "naive_p95_jerk": naive_jerk.p95_jerk,
            "rtc_p95_jerk": rtc_jerk.p95_jerk,
            "peak_jerk_reduction_pct": float(peak_reduction_pct),
            "p95_jerk_reduction_pct": float(p95_reduction_pct),
            "naive_handoff_jerk": naive_ho,
            "rtc_handoff_jerk": rtc_ho,
            "naive_handoff_peak_jerk": naive_ho["peak_jerk"],
            "rtc_handoff_peak_jerk": rtc_ho["peak_jerk"],
            "naive_handoff_p95_jerk": naive_ho["p95_jerk"],
            "rtc_handoff_p95_jerk": rtc_ho["p95_jerk"],
            "handoff_peak_jerk_reduction_pct": float(ho_peak_red),
            "handoff_p95_jerk_reduction_pct": float(ho_p95_red),
        }


# Canonical aliases
RealTimeChunkingController = NoisyPrefixRTCController
RTCController = NoisyPrefixRTCController
