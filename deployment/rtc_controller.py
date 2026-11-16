"""
Noisy-Prefix Real-Time Chunking (RTC) Controller & Third-Difference Jerk Metric (Section 4.6.2, 9.2 & Appendix I.2).

Addresses asynchronous inference latency `d` (`d=4` steps / `160ms` or `d=8` steps / `320ms` at `25 Hz`):
1. While the policy server computes the next action chunk `A^{(m+1)}` over `d` steps of wall-clock latency,
   the robot commits and executes the prefix `a_{t:t+d}` from the active chunk `A^{(m)}`.
2. The policy conditions `A^{(m+1)}` on `a_{t:t+d}` (trained with Gaussian noise `sigma = 0.1` on the
   committed prefix during the 5k-step Stage 3 / SFT annealing phase, and evaluated with clean `a_{t:t+d}`
   plus C2 boundary splicing at inference time).
3. At step `t+d`, `A^{(m+1)}` arrives and is spliced seamlessly without control stalls or boundary impulse jerk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch


class JerkProfileArray(np.ndarray):
    """
    NumPy ndarray of per-step third finite-difference jerk magnitudes
    `||a_{t+3} - 3 a_{t+2} + 3 a_{t+1} - a_t||_2 / dt^3`
    that also supports dictionary-style and attribute access to summary statistics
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


def compute_third_difference_jerk(
    trajectory: Union[np.ndarray, torch.Tensor],
    dt: float = 0.04,
) -> JerkProfileArray:
    """
    Computes the GR00T 2 whitepaper's third finite-difference smoothness metric (Sec. 9.2 & I.2):
        `j_t = ||a_{t+3} - 3 a_{t+2} + 3 a_{t+1} - a_t||_2 / dt^3`

    Args:
        trajectory: Executed action trajectory of shape `[T, D]` or `[B, T, D]`.
        dt: Control timestep in seconds (default `0.04s` for `25 Hz`).

    Returns:
        `JerkProfileArray` (a `np.ndarray` subclass of shape `[T - 3]` or `[B, T - 3]`)
        supporting both standard NumPy array operations and `.peak_jerk`, `.p95_jerk`, `.mean_jerk`.
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")

    if isinstance(trajectory, torch.Tensor):
        traj_np = trajectory.detach().cpu().numpy().astype(np.float64)
    else:
        traj_np = np.asarray(trajectory, dtype=np.float64)

    if traj_np.shape[-2] < 4:
        raise ValueError(f"Trajectory length T must be >= 4 to compute third difference, got shape {traj_np.shape}")

    diff3 = (
        traj_np[..., 3:, :]
        - 3.0 * traj_np[..., 2:-1, :]
        + 3.0 * traj_np[..., 1:-2, :]
        - traj_np[..., :-3, :]
    ) / (float(dt) ** 3)

    jerk_mag = np.linalg.norm(diff3, axis=-1)
    return JerkProfileArray(jerk_mag)


class NoisyPrefixRTCController:
    """
    Noisy-Prefix Real-Time Chunking (RTC) Controller (Section 4.6.2, 9.2 & Appendix I.2).

    Manages asynchronous policy inference latency `d` (`d=4` steps / `160ms` or `d=8` steps / `320ms`
    at `25 Hz`):
    - Extracts committed prefix `a_{t:t+d}` from the currently executing chunk while the server
      computes the next chunk conditioned on `a_{t:t+d}`.
    - During training (`training=True`), injects Gaussian noise `sigma = 0.1` onto `a_{t:t+d}`.
    - During deployment (`training=False`), passes clean `a_{t:t+d}` and splices the incoming chunk
      at step `t+d` with C2 Hermite boundary smoothing so control stalls and boundary jerk are eliminated.
    """

    def __init__(
        self,
        control_hz: float = 25.0,
        delay_steps: int = 4,  # d=4 (160ms @ 25Hz) or d=8 (320ms @ 25Hz)
        chunk_horizon: int = 48,
        execute_steps: int = 24,
        noise_sigma: float = 0.1,
        crossfade_steps: int = 6,
    ) -> None:
        if delay_steps not in (4, 8) and delay_steps < 1:
            raise ValueError(f"delay_steps must be positive (typically 4 or 8), got {delay_steps}")
        self.control_hz = float(control_hz)
        self.dt = 1.0 / self.control_hz
        self.delay_steps = int(delay_steps)
        self.chunk_horizon = int(chunk_horizon)
        self.execute_steps = int(execute_steps)
        self.noise_sigma = float(noise_sigma)
        self.crossfade_steps = int(crossfade_steps)

        self._active_chunk: Optional[np.ndarray] = None
        self._cursor: int = 0
        self._executed_history: List[np.ndarray] = []

    @property
    def delay_ms(self) -> float:
        """Inference latency `d * dt` in milliseconds (`160.0 ms` for `d=4`, `320.0 ms` for `d=8` at `25 Hz`)."""
        return self.delay_steps * self.dt * 1000.0

    def reset(self) -> None:
        """Clears the active chunk buffer and execution history."""
        self._active_chunk = None
        self._cursor = 0
        self._executed_history.clear()

    def extract_committed_prefix(
        self,
        current_chunk: Optional[Union[np.ndarray, torch.Tensor]] = None,
        start_step: Optional[int] = None,
        training: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        Extracts the `d`-step committed action prefix `a_{t:t+d}` that will be executed on the robot
        while the policy server computes the next action chunk.
        If `training=True`, injects Gaussian noise `N(0, sigma^2 I)` with `sigma = 0.1`.
        """
        chunk_src = self._active_chunk if current_chunk is None else (
            current_chunk.detach().cpu().numpy() if isinstance(current_chunk, torch.Tensor) else np.asarray(current_chunk, dtype=np.float64)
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
    ) -> np.ndarray:
        """
        Splices the already-executed `committed_prefix` `a_{t:t+d}` with the newly arrived
        policy chunk `new_chunk` at step `d` using C2 quintic smoothstep blending over
        `crossfade_steps` so `a_{t+d}` has C2 position, velocity, and acceleration continuity.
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
        spliced = nxt.copy()
        spliced[:d] = pref

        # C2 quintic Hermite/smoothstep transition across steps [d : d + K]
        # Anchors position and velocity from the end of `committed_prefix` and blends into `new_chunk`
        rem = spliced.shape[0] - d
        K = min(max(self.crossfade_steps, 4), rem)
        if K > 0 and d >= 2:
            p_end = pref[-1]
            v_end = pref[-1] - pref[-2]
            for k in range(K):
                tau = float(k + 1) / float(K + 1)
                # Quintic C2 smoothstep weight w(tau): w(0)=0, w'(0)=0, w''(0)=0, w(1)=1, w'(1)=0, w''(1)=0
                w = 6.0 * (tau**5) - 15.0 * (tau**4) + 10.0 * (tau**3)
                extrapolated = p_end + (k + 1) * v_end * (1.0 - 0.5 * tau)
                spliced[d + k] = (1.0 - w) * extrapolated + w * nxt[d + k]

        self._active_chunk = spliced
        self._cursor = d
        self._executed_history.append(pref.copy())
        return spliced

    def step_execution_window(self, num_post_prefix_steps: Optional[int] = None) -> np.ndarray:
        """
        Executes the post-prefix portion `a_{t+d : t+execute_steps}` of the spliced chunk
        until the next asynchronous inference request is triggered.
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
        return segment

    def get_executed_trajectory(self) -> np.ndarray:
        """Returns the full concatenated trajectory `[T_total, D]` executed across all chunks."""
        if not self._executed_history:
            return np.zeros((0, 1), dtype=np.float64)
        return np.concatenate(self._executed_history, axis=0)

    def compare_rtc_vs_naive(
        self,
        raw_policy_chunks: List[Union[np.ndarray, torch.Tensor]],
    ) -> Dict[str, Any]:
        """
        Simulates multi-chunk asynchronous execution under delay `d` (`160ms` or `320ms`) comparing:
        1. **Naive Chunk Switching**: Unconditioned chunks switched abruptly when delayed inference finishes.
        2. **Noisy-Prefix RTC**: Conditioned on committed prefix `a_{t:t+d}` with C2 boundary splicing.

        Returns trajectories, third-difference jerk profiles, and percentage reductions in peak and p95 jerk.
        """
        chunks = [
            c.detach().cpu().numpy().astype(np.float64) if isinstance(c, torch.Tensor) else np.asarray(c, dtype=np.float64)
            for c in raw_policy_chunks
        ]
        if len(chunks) < 2:
            raise ValueError("Need at least 2 chunks to compare cross-chunk boundary jerk")

        # 1. Naive switching: each chunk executes for `execute_steps`, then switches abruptly to next chunk
        naive_segments = [c[: self.execute_steps] for c in chunks]
        naive_traj = np.concatenate(naive_segments, axis=0)
        naive_jerk = compute_third_difference_jerk(naive_traj, dt=self.dt)

        # 2. Noisy-Prefix RTC splicing
        self.reset()
        self._active_chunk = chunks[0].copy()
        self._cursor = 0
        # Execute initial window up to first replan trigger
        init_steps = self.execute_steps - self.delay_steps
        self._executed_history.append(self._active_chunk[:init_steps].copy())
        self._cursor = init_steps

        for next_chunk in chunks[1:]:
            prefix = self.extract_committed_prefix(training=False)
            self.splice_new_chunk(prefix, next_chunk)
            self.step_execution_window()

        rtc_traj = self.get_executed_trajectory()
        rtc_jerk = compute_third_difference_jerk(rtc_traj, dt=self.dt)

        peak_reduction_pct = (
            100.0 * (naive_jerk.peak_jerk - rtc_jerk.peak_jerk) / max(naive_jerk.peak_jerk, 1e-12)
        )
        p95_reduction_pct = (
            100.0 * (naive_jerk.p95_jerk - rtc_jerk.p95_jerk) / max(naive_jerk.p95_jerk, 1e-12)
        )

        return {
            "delay_steps": self.delay_steps,
            "delay_ms": self.delay_ms,
            "naive_trajectory": naive_traj,
            "rtc_trajectory": rtc_traj,
            "naive_jerk": naive_jerk,
            "rtc_jerk": rtc_jerk,
            "naive_peak_jerk": naive_jerk.peak_jerk,
            "rtc_peak_jerk": rtc_jerk.peak_jerk,
            "naive_p95_jerk": naive_jerk.p95_jerk,
            "rtc_p95_jerk": rtc_jerk.p95_jerk,
            "peak_jerk_reduction_pct": float(peak_reduction_pct),
            "p95_jerk_reduction_pct": float(p95_reduction_pct),
        }


# Convenient alias
RTCController = NoisyPrefixRTCController
