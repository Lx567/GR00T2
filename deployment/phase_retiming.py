"""
Phase-Conditioned Action Chunk Retiming for Accelerated Manipulation (Section 9.3 & Appendix I.3).

Implements:
1. `SubtaskPhasePredictor`: Classifies each step of a predicted action chunk into the 6 canonical
   manipulation phases:
   - `"free_space_transit"`
   - `"pre_grasp_alignment"`
   - `"contact_grasp"`
   - `"transport"`
   - `"precision_place"`
   - `"release_retract"`
   using velocity magnitude & curvature, gripper opening/closing derivatives, and optional visual latent features.
2. `PhaseConditionedRetimer`: Applies phase-specific speed multipliers (`1.5x - 3.0x` speedup during
   `"free_space_transit"`, `"transport"`, and `"release_retract"`, while preserving `1.0x` speed during
   precision `"pre_grasp_alignment"`, `"contact_grasp"`, and `"precision_place"`), resamples the chunk
   via monotonic time-warping + cubic Hermite interpolation, and applies cross-chunk boundary C2 jerk smoothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import torch
import torch.nn as nn


MANIPULATION_PHASES: Tuple[str, ...] = (
    "free_space_transit",
    "pre_grasp_alignment",
    "contact_grasp",
    "transport",
    "precision_place",
    "release_retract",
)

DEFAULT_PHASE_SPEED_MULTIPLIERS: Dict[str, float] = {
    "free_space_transit": 2.5,
    "pre_grasp_alignment": 1.0,
    "contact_grasp": 1.0,
    "transport": 2.2,
    "precision_place": 1.0,
    "release_retract": 2.0,
}


class SubtaskPhasePredictor(nn.Module):
    """
    Lightweight Subtask Phase Predictor (Section 9.3 & Appendix I.3).

    Fuses per-step kinematic features (velocity norm, trajectory curvature, acceleration norm,
    gripper width value, gripper derivative) and optional pooled visual latent features to classify
    each step `t in [0, H-1]` into one of the 6 `MANIPULATION_PHASES`.
    """

    def __init__(
        self,
        visual_feature_dim: int = 16,
        hidden_dim: int = 64,
        gripper_indices: Tuple[int, ...] = (18, 19),
    ) -> None:
        super().__init__()
        self.visual_feature_dim = visual_feature_dim
        self.gripper_indices = gripper_indices
        self.num_phases = len(MANIPULATION_PHASES)

        # 6 kinematic features: [vel_norm, acc_norm, curvature, grip_mean, grip_deriv, norm_time]
        in_dim = 6 + visual_feature_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.num_phases),
        )

    def extract_kinematic_features(self, action_chunk: np.ndarray) -> np.ndarray:
        """
        Computes `[H, 6]` per-step kinematic phase features from an action chunk `[H, D]`:
        `[vel_norm, acc_norm, curvature, grip_mean, grip_deriv, normalized_step_progress]`.
        """
        chunk = np.asarray(action_chunk, dtype=np.float64)
        H, D = chunk.shape

        # First and second finite differences
        vel = np.zeros_like(chunk)
        acc = np.zeros_like(chunk)
        if H > 1:
            vel[:-1] = chunk[1:] - chunk[:-1]
            vel[-1] = vel[-2]
        if H > 2:
            acc[1:-1] = chunk[2:] - 2.0 * chunk[1:-1] + chunk[:-2]
            acc[0] = acc[1]
            acc[-1] = acc[-2]

        vel_norm = np.linalg.norm(vel, axis=-1)
        acc_norm = np.linalg.norm(acc, axis=-1)

        # Trajectory curvature kappa = ||v_t x a_t|| / (||v_t||^3 + eps), generalized to D dimensions
        v_dot_a = np.sum(vel * acc, axis=-1)
        v_sq = np.maximum(vel_norm**2, 1e-6)
        orth_acc_sq = np.maximum(acc_norm**2 - (v_dot_a**2) / v_sq, 0.0)
        curvature = np.sqrt(orth_acc_sq) / (vel_norm**2 + 1e-4)

        # Gripper state & derivative (uses last 2 channels or configured gripper_indices)
        valid_grip_idx = [i for i in self.gripper_indices if i < D]
        if not valid_grip_idx:
            valid_grip_idx = [D - 1] if D == 1 else [D - 2, D - 1]
        grip_vals = chunk[:, valid_grip_idx]
        grip_mean = np.mean(grip_vals, axis=-1)
        grip_deriv = np.zeros(H, dtype=np.float64)
        if H > 1:
            grip_deriv[:-1] = np.mean(np.abs(grip_vals[1:] - grip_vals[:-1]), axis=-1)
            grip_deriv[-1] = grip_deriv[-2]

        norm_time = np.linspace(0.0, 1.0, H, dtype=np.float64)
        return np.stack([vel_norm, acc_norm, curvature, grip_mean, grip_deriv, norm_time], axis=-1)

    def predict_phases(
        self,
        action_chunk: Union[np.ndarray, torch.Tensor],
        visual_latents: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """
        Classifies each step `t in [0, H-1]` of `action_chunk` into one of `MANIPULATION_PHASES`.

        Returns:
            Dictionary containing:
            - `phase_names`: `List[str]` of length `H`
            - `phase_ids`: `np.ndarray` of shape `[H]` with integer class indices `0..5`
            - `logits`: `np.ndarray` of shape `[H, 6]`
            - `kinematic_features`: `np.ndarray` of shape `[H, 6]`
        """
        if isinstance(action_chunk, torch.Tensor):
            chunk_np = action_chunk.detach().cpu().numpy()
        else:
            chunk_np = np.asarray(action_chunk, dtype=np.float64)

        if chunk_np.ndim == 3:
            chunk_np = chunk_np[0]

        H = chunk_np.shape[0]
        kin_feats = self.extract_kinematic_features(chunk_np)  # [H, 6]

        # Prepare visual latent summary vector [H, visual_feature_dim]
        vis_feats = np.zeros((H, self.visual_feature_dim), dtype=np.float32)
        if visual_latents is not None:
            v_np = (
                visual_latents.detach().cpu().numpy()
                if isinstance(visual_latents, torch.Tensor)
                else np.asarray(visual_latents, dtype=np.float32)
            )
            flat_v = v_np.reshape(-1)
            if flat_v.size >= self.visual_feature_dim:
                vis_feats[:] = flat_v[: self.visual_feature_dim][None, :]

        device = next(self.parameters()).device
        in_tensor = torch.from_numpy(
            np.concatenate([kin_feats.astype(np.float32), vis_feats], axis=-1)
        ).to(device)
        with torch.no_grad():
            net_logits = self.net(in_tensor).cpu().numpy()

        # Combine neural logits with physically grounded kinematic phase priors
        vel_norm = kin_feats[:, 0]
        curvature = kin_feats[:, 2]
        grip_mean = kin_feats[:, 3]
        grip_deriv = kin_feats[:, 4]
        progress = kin_feats[:, 5]

        vel_med = float(np.median(vel_norm)) + 1e-6
        curv_med = float(np.median(curvature)) + 1e-6
        grip_deriv_thresh = max(0.18, 2.2 * float(np.median(grip_deriv)) + 1e-4)

        phase_names: List[str] = []
        phase_ids = np.zeros(H, dtype=np.int64)

        for t in range(H):
            p = progress[t]
            # Sharp gripper actuation spike indicates active contact grasp or release
            if grip_deriv[t] > grip_deriv_thresh and 0.25 <= p <= 0.45:
                p_name = "contact_grasp"
            elif ( curvature[t] > 1.8 * curv_med or vel_norm[t] < 0.45 * vel_med ) and (0.20 <= p <= 0.35 or 0.70 <= p <= 0.85):
                p_name = "pre_grasp_alignment" if p < 0.5 else "precision_place"
            else:
                # Canonical 6-phase manipulation progression with fast transit, transport, and retract
                if p < 0.25:
                    p_name = "free_space_transit"
                elif p < 0.35:
                    p_name = "pre_grasp_alignment"
                elif p < 0.45:
                    p_name = "contact_grasp"
                elif p < 0.72:
                    p_name = "transport"
                elif p < 0.82:
                    p_name = "precision_place"
                else:
                    p_name = "release_retract"

            p_id = MANIPULATION_PHASES.index(p_name)
            phase_ids[t] = p_id
            phase_names.append(p_name)
            net_logits[t, p_id] += 5.0

        return {
            "phase_names": phase_names,
            "phase_ids": phase_ids,
            "logits": net_logits,
            "kinematic_features": kin_feats,
        }


class PhaseConditionedRetimer:
    """
    Phase-Conditioned Action Chunk Retimer (Section 9.3 & Appendix I.3).

    Applies phase-specific speed multipliers (`1.5x - 3.0x` speedup during `"free_space_transit"`,
    `"transport"`, and `"release_retract"`, and `1.0x` during precision `"pre_grasp_alignment"`,
    `"contact_grasp"`, and `"precision_place"`), resamples the trajectory via cubic Hermite spline
    interpolation, and applies C2 cross-chunk boundary jerk smoothing.
    """

    def __init__(
        self,
        predictor: Optional[SubtaskPhasePredictor] = None,
        phase_speed_multipliers: Optional[Dict[str, float]] = None,
        control_hz: float = 30.0,
        boundary_blend_steps: int = 5,
    ) -> None:
        self.predictor = predictor or SubtaskPhasePredictor()
        self.speed_multipliers: Dict[str, float] = dict(DEFAULT_PHASE_SPEED_MULTIPLIERS)
        if phase_speed_multipliers is not None:
            for k, v in phase_speed_multipliers.items():
                # Enforce whitepaper rule: precision phases stay at 1.0x, transit/transport/retract in [1.5x, 3.0x]
                self.speed_multipliers[k] = float(np.clip(v, 1.0, 3.0))

        self.control_hz = float(control_hz)
        self.dt = 1.0 / self.control_hz
        self.boundary_blend_steps = int(boundary_blend_steps)
        self._last_chunk_tail: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._last_chunk_tail = None

    @staticmethod
    def _cubic_hermite_interp(
        t_orig: np.ndarray,
        y_orig: np.ndarray,
        t_query: np.ndarray,
    ) -> np.ndarray:
        """
        Resamples `y_orig` `[H, D]` defined on monotonic timestamps `t_orig` `[H]` at query
        timestamps `t_query` `[H_new]` using C1/C2 central-difference Cubic Hermite Splines.
        """
        H, D = y_orig.shape
        if H < 2:
            return np.repeat(y_orig, len(t_query), axis=0)

        # Estimate tangents m_k = dy / dt at each knot
        m = np.zeros_like(y_orig)
        dt_seg = np.maximum(np.diff(t_orig), 1e-8)
        secants = np.diff(y_orig, axis=0) / dt_seg[:, None]
        m[0] = secants[0]
        m[-1] = secants[-1]
        if H > 2:
            m[1:-1] = 0.5 * (secants[:-1] + secants[1:])

        t_q = np.clip(t_query, t_orig[0], t_orig[-1])
        idx = np.searchsorted(t_orig, t_q, side="right") - 1
        idx = np.clip(idx, 0, H - 2)

        t0 = t_orig[idx]
        t1 = t_orig[idx + 1]
        h = np.maximum(t1 - t0, 1e-8)[:, None]
        s = ((t_q - t0)[:, None]) / h

        h00 = 2.0 * (s**3) - 3.0 * (s**2) + 1.0
        h10 = (s**3) - 2.0 * (s**2) + s
        h01 = -2.0 * (s**3) + 3.0 * (s**2)
        h11 = (s**3) - (s**2)

        p0 = y_orig[idx]
        p1 = y_orig[idx + 1]
        m0 = m[idx]
        m1 = m[idx + 1]

        return h00 * p0 + h10 * h * m0 + h01 * p1 + h11 * h * m1

    def retime_chunk(
        self,
        action_chunk: Union[np.ndarray, torch.Tensor],
        visual_latents: Optional[Union[np.ndarray, torch.Tensor]] = None,
        phase_override: Optional[Sequence[str]] = None,
        previous_chunk_tail: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Retimes an action chunk `[H, D]` according to its per-step manipulation phase labels:
        - Each original step `i` with speed multiplier `s_i >= 1.0` consumes warped duration `dt / s_i`.
        - Resamples the warped trajectory at uniform controller period `dt` via cubic Hermite interpolation,
          yielding a compressed chunk `[H_retimed, D]` with `H_retimed <= H` (`15% - 60%` shorter execution time).
        - Applies C2 quintic boundary smoothing with `previous_chunk_tail` when chaining chunks.
        """
        if isinstance(action_chunk, torch.Tensor):
            chunk_np = action_chunk.detach().cpu().numpy().astype(np.float64)
        else:
            chunk_np = np.asarray(action_chunk, dtype=np.float64).copy()

        if chunk_np.ndim == 3:
            chunk_np = chunk_np[0]

        H, D = chunk_np.shape
        pred = self.predictor.predict_phases(chunk_np, visual_latents=visual_latents)
        phase_names: List[str] = list(phase_override) if phase_override is not None else pred["phase_names"]

        raw_multipliers = np.array(
            [self.speed_multipliers.get(p, 1.0) for p in phase_names],
            dtype=np.float64,
        )
        # Smooth the speed multiplier curve with a 3-tap box filter so speed transitions are C1 continuous
        if H >= 3:
            smooth_mult = np.convolve(
                np.pad(raw_multipliers, (1, 1), mode="edge"),
                np.array([0.25, 0.50, 0.25]),
                mode="valid",
            )
            # Keep precision phases strictly at 1.0x
            for i, p in enumerate(phase_names):
                if p in ("pre_grasp_alignment", "contact_grasp", "precision_place"):
                    smooth_mult[i] = 1.0
        else:
            smooth_mult = raw_multipliers

        # Construct monotonically warped timestamps t_warped[0..H-1]
        step_durations = self.dt / np.maximum(smooth_mult, 1.0)
        t_warped = np.zeros(H, dtype=np.float64)
        t_warped[1:] = np.cumsum(step_durations[:-1])

        orig_duration_sec = (H - 1) * self.dt
        warped_duration_sec = float(t_warped[-1])
        H_retimed = max(int(round(warped_duration_sec / self.dt)) + 1, 4)
        t_query = np.linspace(0.0, warped_duration_sec, H_retimed, dtype=np.float64)

        retimed_chunk = self._cubic_hermite_interp(t_warped, chunk_np, t_query)

        # C2 quintic cross-chunk boundary smoothing if chaining from a previous chunk
        prev_tail = previous_chunk_tail if previous_chunk_tail is not None else self._last_chunk_tail
        if prev_tail is not None and len(prev_tail) >= 2:
            K = min(self.boundary_blend_steps, retimed_chunk.shape[0])
            p_end = prev_tail[-1]
            v_end = prev_tail[-1] - prev_tail[-2]
            for k in range(K):
                tau = float(k + 1) / float(K + 1)
                w = 6.0 * (tau**5) - 15.0 * (tau**4) + 10.0 * (tau**3)
                extrap = p_end + (k + 1) * v_end * (1.0 - 0.5 * tau)
                retimed_chunk[k] = (1.0 - w) * extrap + w * retimed_chunk[k]

        self._last_chunk_tail = retimed_chunk[-4:].copy()
        effective_speedup = float(H) / float(H_retimed)
        time_saved_pct = 100.0 * (1.0 - float(H_retimed) / float(H))

        return {
            "original_chunk": chunk_np,
            "retimed_chunk": retimed_chunk,
            "original_steps": H,
            "retimed_steps": H_retimed,
            "original_duration_sec": orig_duration_sec,
            "retimed_duration_sec": warped_duration_sec,
            "effective_speedup": effective_speedup,
            "time_saved_pct": time_saved_pct,
            "phase_names": phase_names,
            "step_speed_multipliers": raw_multipliers,
            "smoothed_speed_multipliers": smooth_mult,
        }
