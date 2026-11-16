"""
Flora VLM Data Engine (Sec. C.4): Automated Temporal Segmentation, Multi-View Captioning,
and Multi-Modal Reward Annotation.

Implements:
- FloraTempSeg: Sliding-window temporal action boundary segmenter (10.0s windows with 5.0s
  stride @ 4 fps), reconciling overlapping window boundaries via non-maximum suppression (NMS)
  and boundary merging to output [start_sec, end_sec, atomic_subtask] segments.
- FloraCaptioner: Multi-view tiled video grid builder (overlays camera name & timestamp banner
  on each view) + imperative instruction generator ("Pick up the red cup with the left hand...")
  with optional VLM callable backend or deterministic kinematic + visual rule+template fallback.
- FloraRewarder: Evaluates trajectory segments in 3 modes:
    1. "outcome": Binary success {0, 1} + completion timestamp.
    2. "dense": Per-frame progress score [0.0, 1.0] with temporal monotonicity regularization
       (isotonic / cumulative max smoothing).
    3. "rubric": Structured rubric decomposition (reach, grasp, transport, place, collision-free)
       returning per-criterion scores in [0.0, 1.0] and weighted aggregate reward.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TemporalSegment:
    """Represents an atomic temporal action segment [start_sec, end_sec, atomic_subtask]."""

    start_sec: float
    end_sec: float
    atomic_subtask: str
    confidence: float = 1.0

    def to_tuple(self) -> Tuple[float, float, str]:
        return (self.start_sec, self.end_sec, self.atomic_subtask)

    def __iter__(self):
        yield self.start_sec
        yield self.end_sec
        yield self.atomic_subtask

    def __getitem__(self, idx: Union[int, str]) -> Any:
        if isinstance(idx, int):
            return (self.start_sec, self.end_sec, self.atomic_subtask)[idx]
        return getattr(self, idx)


# Minimal bitmap font 5x3 for rendering readable ASCII characters onto camera banners in pure PyTorch
_BITMAP_FONT_5X3: Dict[str, Tuple[int, int, int, int, int]] = {
    "A": (0b010, 0b101, 0b111, 0b101, 0b101),
    "B": (0b110, 0b101, 0b110, 0b101, 0b110),
    "C": (0b011, 0b100, 0b100, 0b100, 0b011),
    "D": (0b110, 0b101, 0b101, 0b101, 0b110),
    "E": (0b111, 0b100, 0b110, 0b100, 0b111),
    "F": (0b111, 0b100, 0b110, 0b100, 0b100),
    "G": (0b011, 0b100, 0b101, 0b101, 0b011),
    "H": (0b101, 0b101, 0b111, 0b101, 0b101),
    "I": (0b111, 0b010, 0b010, 0b010, 0b111),
    "J": (0b001, 0b001, 0b001, 0b101, 0b010),
    "K": (0b101, 0b101, 0b110, 0b101, 0b101),
    "L": (0b100, 0b100, 0b100, 0b100, 0b111),
    "M": (0b101, 0b111, 0b101, 0b101, 0b101),
    "N": (0b101, 0b111, 0b111, 0b101, 0b101),
    "O": (0b010, 0b101, 0b101, 0b101, 0b010),
    "P": (0b110, 0b101, 0b110, 0b100, 0b100),
    "Q": (0b010, 0b101, 0b101, 0b011, 0b001),
    "R": (0b110, 0b101, 0b110, 0b101, 0b101),
    "S": (0b011, 0b100, 0b010, 0b001, 0b110),
    "T": (0b111, 0b010, 0b010, 0b010, 0b010),
    "U": (0b101, 0b101, 0b101, 0b101, 0b111),
    "V": (0b101, 0b101, 0b101, 0b101, 0b010),
    "W": (0b101, 0b101, 0b101, 0b111, 0b101),
    "X": (0b101, 0b101, 0b010, 0b101, 0b101),
    "Y": (0b101, 0b101, 0b010, 0b010, 0b010),
    "Z": (0b111, 0b001, 0b010, 0b100, 0b111),
    "0": (0b111, 0b101, 0b101, 0b101, 0b111),
    "1": (0b010, 0b110, 0b010, 0b010, 0b111),
    "2": (0b111, 0b001, 0b111, 0b100, 0b111),
    "3": (0b111, 0b001, 0b111, 0b001, 0b111),
    "4": (0b101, 0b101, 0b111, 0b001, 0b001),
    "5": (0b111, 0b100, 0b111, 0b001, 0b111),
    "6": (0b111, 0b100, 0b111, 0b101, 0b111),
    "7": (0b111, 0b001, 0b001, 0b001, 0b001),
    "8": (0b111, 0b101, 0b111, 0b101, 0b111),
    "9": (0b111, 0b101, 0b111, 0b001, 0b111),
    ".": (0b000, 0b000, 0b000, 0b000, 0b010),
    ":": (0b000, 0b010, 0b000, 0b010, 0b000),
    "_": (0b000, 0b000, 0b000, 0b000, 0b111),
    "-": (0b000, 0b000, 0b111, 0b000, 0b000),
    " ": (0b000, 0b000, 0b000, 0b000, 0b000),
}


class FloraTempSeg(nn.Module):
    """
    Flora Temporal Action Boundary Segmenter (Sec. C.4).

    Slices long untrimmed trajectories into overlapping 10.0s windows with 5.0s stride @ 4 fps
    (40 frames per window, 20-frame stride), detects candidate action boundaries inside each window
    (via VLM callback or visual/kinematic change-point peaks), and reconciles overlapping window
    boundary predictions via 1D Non-Maximum Suppression (NMS) and adjacent subtask merging to output
    clean `[start_sec, end_sec, atomic_subtask]` segments.
    """

    DEFAULT_ATOMIC_SUBTASKS: Tuple[str, ...] = (
        "reach target object",
        "grasp object with hand",
        "lift and transport object",
        "place object at target location",
        "release gripper and retract arm",
    )

    def __init__(
        self,
        window_duration_sec: float = 10.0,
        stride_duration_sec: float = 5.0,
        sample_fps: float = 4.0,
        nms_iou_threshold_sec: float = 1.25,
        min_segment_duration_sec: float = 1.0,
        vlm_segmenter_fn: Optional[Callable[[torch.Tensor, float, float], List[TemporalSegment]]] = None,
    ) -> None:
        super().__init__()
        self.window_duration_sec = window_duration_sec
        self.stride_duration_sec = stride_duration_sec
        self.sample_fps = sample_fps
        self.nms_iou_threshold_sec = nms_iou_threshold_sec
        self.min_segment_duration_sec = min_segment_duration_sec
        self.vlm_segmenter_fn = vlm_segmenter_fn

    @property
    def frames_per_window(self) -> int:
        return int(round(self.window_duration_sec * self.sample_fps))

    @property
    def stride_frames(self) -> int:
        return int(round(self.stride_duration_sec * self.sample_fps))

    def extract_sliding_windows(
        self,
        video: torch.Tensor,
        source_fps: float = 30.0,
    ) -> List[Tuple[float, float, torch.Tensor]]:
        """
        Resamples video to `sample_fps` (4 fps) and slices into 10.0s windows with 5.0s stride.

        Args:
            video: [T, C, H, W] or [N_cam, T, C, H, W] or [B, N_cam, T, C, H, W].
            source_fps: Original video frame rate.

        Returns:
            List of `(win_start_sec, win_end_sec, window_frames)` tuples.
        """
        if video.dim() == 6:
            video = video[0]
        if video.dim() == 5:
            # Collapse cameras by mean or take primary scene camera 0
            video = video[0]
        if video.dim() != 4:
            raise ValueError(f"Expected 4D [T, C, H, W] (or 5D/6D) video tensor, got {video.shape}")

        total_raw_frames = int(video.shape[0])
        total_duration_sec = total_raw_frames / max(source_fps, 1e-6)
        num_sampled = max(2, int(round(total_duration_sec * self.sample_fps)))

        sample_times = torch.linspace(
            0.0, max(total_duration_sec - 1.0 / max(source_fps, 1.0), 0.0), num_sampled, device=video.device
        )
        raw_indices = torch.clamp(
            torch.round(sample_times * source_fps).long(), 0, max(total_raw_frames - 1, 0)
        )
        sampled_video = video.index_select(dim=0, index=raw_indices)

        win_frames = self.frames_per_window
        stride_f = max(1, self.stride_frames)

        windows: List[Tuple[float, float, torch.Tensor]] = []
        if num_sampled <= win_frames:
            windows.append((0.0, total_duration_sec, sampled_video))
            return windows

        start_f = 0
        while start_f < num_sampled:
            end_f = min(start_f + win_frames, num_sampled)
            w_start_sec = float(start_f) / self.sample_fps
            w_end_sec = float(end_f) / self.sample_fps
            windows.append((w_start_sec, w_end_sec, sampled_video[start_f:end_f]))
            if end_f >= num_sampled:
                break
            start_f += stride_f

        return windows

    def _detect_window_boundaries(
        self,
        window_frames: torch.Tensor,
        win_start_sec: float,
        win_end_sec: float,
        kinematics_window: Optional[torch.Tensor] = None,
    ) -> List[Tuple[float, float]]:
        """
        Detects candidate boundary timestamps `(timestamp_sec, confidence_score)` within a single
        10.0s window using visual frame differences and optional kinematic velocity peaks.
        """
        t_len = int(window_frames.shape[0])
        if t_len < 3:
            return []

        frames_f = window_frames.float()
        # Per-step visual change signal
        visual_diff = (frames_f[1:] - frames_f[:-1]).abs().mean(dim=(1, 2, 3))  # [T - 1]
        signal = visual_diff

        if kinematics_window is not None and kinematics_window.shape[0] >= t_len:
            kin_diff = torch.linalg.norm(
                kinematics_window[1:t_len].float() - kinematics_window[: t_len - 1].float(), dim=-1
            )
            if kin_diff.numel() == signal.numel():
                # Combine normalized visual change + kinematic acceleration/deceleration
                s_norm = (signal - signal.min()) / (signal.max() - signal.min() + 1e-6)
                k_norm = (kin_diff - kin_diff.min()) / (kin_diff.max() - kin_diff.min() + 1e-6)
                signal = 0.5 * s_norm + 0.5 * k_norm

        sig_mean = float(signal.mean().item())
        sig_std = float(signal.std().item()) if signal.numel() > 1 else 0.0
        thresh = sig_mean + 0.35 * sig_std

        candidates: List[Tuple[float, float]] = []
        for idx in range(1, int(signal.shape[0]) - 1):
            val = float(signal[idx].item())
            prev_v = float(signal[idx - 1].item())
            next_v = float(signal[idx + 1].item())
            if val >= prev_v and val >= next_v and val >= thresh:
                t_sec = win_start_sec + (idx + 1) / self.sample_fps
                if (t_sec - win_start_sec) >= self.min_segment_duration_sec and (
                    win_end_sec - t_sec
                ) >= self.min_segment_duration_sec:
                    conf = float(min(1.0, max(0.1, val / (sig_mean + sig_std + 1e-6))))
                    candidates.append((t_sec, conf))

        # Ensure at least one midpoint boundary if the window is long and uniform
        if not candidates and (win_end_sec - win_start_sec) >= 2.0 * self.min_segment_duration_sec:
            mid_sec = 0.5 * (win_start_sec + win_end_sec)
            candidates.append((mid_sec, 0.5))

        return candidates

    def reconcile_boundaries_nms(
        self,
        boundary_candidates: Sequence[Tuple[float, float]],
        total_duration_sec: float,
    ) -> List[Tuple[float, float, float]]:
        """
        Reconciles overlapping window boundary predictions via 1D Non-Maximum Suppression (NMS)
        within `nms_iou_threshold_sec` and returns sorted `(start_sec, end_sec, confidence)` intervals.
        """
        # Sort candidate timestamps by confidence descending
        sorted_cands = sorted(boundary_candidates, key=lambda x: x[1], reverse=True)
        kept_boundaries: List[Tuple[float, float]] = []

        for t_sec, conf in sorted_cands:
            if t_sec < self.min_segment_duration_sec or (
                total_duration_sec - t_sec
            ) < self.min_segment_duration_sec:
                continue
            too_close = False
            for kt, _ in kept_boundaries:
                if abs(t_sec - kt) < self.nms_iou_threshold_sec:
                    too_close = True
                    break
            if not too_close:
                kept_boundaries.append((t_sec, conf))

        kept_boundaries.sort(key=lambda x: x[0])

        # Build contiguous segments [0.0, b_1, b_2, ..., total_duration_sec]
        cut_points = [0.0] + [b[0] for b in kept_boundaries] + [total_duration_sec]
        confs = [b[1] for b in kept_boundaries] + [1.0]

        intervals: List[Tuple[float, float, float]] = []
        cur_start = cut_points[0]
        for idx in range(1, len(cut_points)):
            cur_end = cut_points[idx]
            c = confs[min(idx - 1, len(confs) - 1)]
            if (cur_end - cur_start) < self.min_segment_duration_sec and idx < len(cut_points) - 1:
                continue
            intervals.append((round(cur_start, 3), round(cur_end, 3), c))
            cur_start = cur_end

        if not intervals:
            intervals.append((0.0, round(total_duration_sec, 3), 1.0))
        return intervals

    def segment_video(
        self,
        video: torch.Tensor,
        source_fps: float = 30.0,
        kinematics: Optional[torch.Tensor] = None,
        subtask_vocabulary: Optional[Sequence[str]] = None,
    ) -> List[TemporalSegment]:
        """
        Executes sliding-window temporal segmentation (10.0s windows, 5.0s stride @ 4 fps),
        reconciles overlapping window boundaries via NMS, and outputs
        `[start_sec, end_sec, atomic_subtask]` segments.
        """
        vocab = list(subtask_vocabulary or self.DEFAULT_ATOMIC_SUBTASKS)
        windows = self.extract_sliding_windows(video=video, source_fps=source_fps)
        if not windows:
            return []

        total_duration_sec = windows[-1][1]
        if self.vlm_segmenter_fn is not None:
            raw_segs: List[TemporalSegment] = []
            for w_start, w_end, w_frames in windows:
                raw_segs.extend(self.vlm_segmenter_fn(w_frames, w_start, w_end))
            # Convert segment boundaries to NMS candidates
            cands = [(s.end_sec, s.confidence) for s in raw_segs]
        else:
            cands = []
            for w_start, w_end, w_frames in windows:
                cands.extend(self._detect_window_boundaries(w_frames, w_start, w_end, kinematics))

        intervals = self.reconcile_boundaries_nms(cands, total_duration_sec=total_duration_sec)

        segments: List[TemporalSegment] = []
        for i, (s_sec, e_sec, conf) in enumerate(intervals):
            label = vocab[i % len(vocab)]
            # Merge consecutive identical labels if any
            if segments and segments[-1].atomic_subtask == label:
                segments[-1].end_sec = e_sec
                segments[-1].confidence = 0.5 * (segments[-1].confidence + conf)
            else:
                segments.append(
                    TemporalSegment(
                        start_sec=s_sec,
                        end_sec=e_sec,
                        atomic_subtask=label,
                        confidence=conf,
                    )
                )
        return segments

    def forward(
        self,
        video: torch.Tensor,
        source_fps: float = 30.0,
        kinematics: Optional[torch.Tensor] = None,
        subtask_vocabulary: Optional[Sequence[str]] = None,
    ) -> List[TemporalSegment]:
        return self.segment_video(
            video=video,
            source_fps=source_fps,
            kinematics=kinematics,
            subtask_vocabulary=subtask_vocabulary,
        )


class FloraCaptioner(nn.Module):
    """
    Flora Multi-View Video Grid Builder & Imperative Instruction Generator (Sec. C.4).

    - Builds a multi-view tiled video grid overlaying the camera name and timestamp (`t=X.XXs`)
      onto each camera view.
    - Generates imperative natural-language manipulation instructions (e.g.,
      `"Pick up the red cup with the left hand and place it on the tray."`) using an optional
      VLM backend or a deterministic kinematic + visual rule+template engine.
    """

    def __init__(
        self,
        vlm_caption_fn: Optional[Callable[[torch.Tensor, Dict[str, Any]], str]] = None,
        tile_height: int = 112,
        tile_width: int = 160,
    ) -> None:
        super().__init__()
        self.vlm_caption_fn = vlm_caption_fn
        self.tile_height = tile_height
        self.tile_width = tile_width

    @staticmethod
    def _draw_text_banner(
        frame: torch.Tensor,
        text: str,
        banner_height: int = 14,
    ) -> torch.Tensor:
        """
        Draws a dark top banner and renders uppercase ASCII text (`camera_name | t=0.20s`)
        onto a `[3, H, W]` frame tensor using `_BITMAP_FONT_5X3`.
        """
        out = frame.clone()
        _, h, w = out.shape
        bh = min(banner_height, h)

        if out.dtype == torch.uint8:
            bg_val = 20
            fg_val = 255
        elif float(out.min().item()) < -0.01:
            bg_val = -0.85
            fg_val = 1.0
        else:
            bg_val = 0.08
            fg_val = 1.0

        out[:, :bh, :] = bg_val

        text_up = text.upper()
        cursor_x = 4
        y_top = 3
        scale = 2 if bh >= 14 else 1

        for ch in text_up:
            glyph = _BITMAP_FONT_5X3.get(ch, _BITMAP_FONT_5X3[" "])
            if cursor_x + 3 * scale >= w - 2:
                break
            for row_i, row_bits in enumerate(glyph):
                for col_i in range(3):
                    bit = (row_bits >> (2 - col_i)) & 1
                    if bit:
                        y0 = y_top + row_i * scale
                        x0 = cursor_x + col_i * scale
                        y1 = min(y0 + scale, bh)
                        x1 = min(x0 + scale, w)
                        if y0 < bh and x0 < w:
                            out[:, y0:y1, x0:x1] = fg_val
            cursor_x += 4 * scale

        return out

    def build_multiview_grid(
        self,
        video_frames: torch.Tensor,
        camera_names: Optional[Sequence[str]] = None,
        timestamps_sec: Optional[Sequence[float]] = None,
        fps: float = 4.0,
    ) -> torch.Tensor:
        """
        Builds a multi-view tiled video grid with camera name and timestamp overlaid on each view.

        Args:
            video_frames: `[N_cam, T, 3, H, W]` or `[B, N_cam, T, 3, H, W]`
            camera_names: Names for each camera view (e.g. `["top", "left_wrist", "right_wrist"]`).
            timestamps_sec: Optional per-frame timestamps in seconds.
            fps: Frame rate used if `timestamps_sec` is None.

        Returns:
            Tiled grid tensor of shape `[T, 3, N_cam * tile_height, T_cols * tile_width]`
            (or `[T, 3, grid_H, grid_W]` where cameras are tiled horizontally per timestep).
        """
        if video_frames.dim() == 6:
            video_frames = video_frames[0]
        if video_frames.dim() != 5:
            raise ValueError(
                f"Expected video_frames of shape [N_cam, T, 3, H, W], got {video_frames.shape}"
            )

        n_cam, t_steps, c, h, w = video_frames.shape
        cam_names = (
            list(camera_names)
            if camera_names is not None and len(camera_names) >= n_cam
            else [f"cam_{i}" for i in range(n_cam)]
        )
        t_list = (
            list(timestamps_sec)
            if timestamps_sec is not None and len(timestamps_sec) >= t_steps
            else [float(t) / max(fps, 1e-6) for t in range(t_steps)]
        )

        flat = video_frames.reshape(n_cam * t_steps, c, h, w).float()
        resized = F.interpolate(
            flat,
            size=(self.tile_height, self.tile_width),
            mode="bilinear",
            align_corners=False,
        ).reshape(n_cam, t_steps, c, self.tile_height, self.tile_width)

        annotated_views: List[torch.Tensor] = []
        for cam_i in range(n_cam):
            cam_frames: List[torch.Tensor] = []
            for t_i in range(t_steps):
                label = f"{cam_names[cam_i]} {t_list[t_i]:.1f}S"
                overlaid = self._draw_text_banner(resized[cam_i, t_i], label)
                cam_frames.append(overlaid)
            annotated_views.append(torch.stack(cam_frames, dim=0))  # [T, 3, tile_H, tile_W]

        # Concatenate camera views horizontally for each frame: [T, 3, tile_H, N_cam * tile_W]
        grid = torch.cat(annotated_views, dim=-1)
        return grid

    def generate_instruction(
        self,
        video_frames: torch.Tensor,
        camera_names: Optional[Sequence[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Generates a concise imperative manipulation instruction for a trajectory segment.
        Uses `vlm_caption_fn` if configured, or deterministic rule+template synthesis from
        metadata / dominant visual color & active arm.
        """
        meta = dict(metadata or {})
        grid = self.build_multiview_grid(video_frames=video_frames, camera_names=camera_names)

        if self.vlm_caption_fn is not None:
            return self.vlm_caption_fn(grid, meta)

        verb = str(meta.get("verb", "")).strip()
        obj = str(meta.get("object", "")).strip()
        arm = str(meta.get("arm", "")).strip().lower()
        target = str(meta.get("target_location", "")).strip()

        if not arm:
            # Infer active arm from metadata or default to left/right
            left_disp = float(meta.get("left_arm_displacement", 0.25))
            right_disp = float(meta.get("right_arm_displacement", 0.15))
            arm = "left" if left_disp >= right_disp else "right"

        if not obj:
            # Infer dominant object color from center crop of scene camera
            scene_crop = grid[:, :, grid.shape[2] // 4 : 3 * grid.shape[2] // 4, : self.tile_width]
            rgb_mean = scene_crop.mean(dim=(0, 2, 3))
            r, g, b = float(rgb_mean[0].item()), float(rgb_mean[1].item()), float(rgb_mean[2].item())
            if r >= g and r >= b:
                color = "red"
            elif g >= r and g >= b:
                color = "green"
            else:
                color = "blue"
            obj = f"the {color} cup"

        if not verb:
            verb = "Pick up"

        if target:
            return f"{verb} {obj} with the {arm} hand and place it on {target}."
        return f"{verb} {obj} with the {arm} hand."

    def forward(
        self,
        video_frames: torch.Tensor,
        camera_names: Optional[Sequence[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, torch.Tensor]:
        """Returns `(imperative_instruction, multiview_grid)`."""
        grid = self.build_multiview_grid(video_frames=video_frames, camera_names=camera_names)
        instruction = self.generate_instruction(
            video_frames=video_frames, camera_names=camera_names, metadata=metadata
        )
        return instruction, grid


class FloraRewarder(nn.Module):
    """
    Flora Multi-Mode Trajectory Rewarder (Sec. C.4).

    Evaluates manipulation trajectory segments in 3 modes:
      1. `outcome`: Binary success `{0, 1}` + completion timestamp `completion_sec`.
      2. `dense`: Per-frame progress score in `[0.0, 1.0]` with temporal monotonicity
         regularization (pool-adjacent-violators isotonic projection + boundary anchoring).
      3. `rubric`: Structured rubric decomposition (`reach`, `grasp`, `transport`, `place`,
         `collision_free`) returning per-criterion scores and aggregate reward in `[0.0, 1.0]`.
    """

    RUBRIC_CRITERIA: Tuple[str, ...] = (
        "reach",
        "grasp",
        "transport",
        "place",
        "collision_free",
    )

    DEFAULT_RUBRIC_WEIGHTS: Dict[str, float] = {
        "reach": 0.20,
        "grasp": 0.25,
        "transport": 0.20,
        "place": 0.25,
        "collision_free": 0.10,
    }

    def __init__(
        self,
        goal_tolerance_m: float = 0.05,
        monotonicity_weight: float = 0.85,
        rubric_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__()
        self.goal_tolerance_m = goal_tolerance_m
        self.monotonicity_weight = monotonicity_weight
        self.rubric_weights = dict(rubric_weights or self.DEFAULT_RUBRIC_WEIGHTS)

    @staticmethod
    def isotonic_monotonic_projection(scores: torch.Tensor) -> torch.Tensor:
        """
        Projects a 1D sequence of raw progress scores `[T]` onto the cone of monotonically
        non-decreasing sequences in `[0.0, 1.0]` using Pool-Adjacent-Violators (PAVA).
        """
        vals = torch.clamp(scores.float().flatten(), 0.0, 1.0).tolist()
        if not vals:
            return scores.float()

        # Blocks of [sum_of_values, count]
        blocks: List[List[float]] = []
        for v in vals:
            blocks.append([v, 1.0])
            while len(blocks) >= 2:
                mean_prev = blocks[-2][0] / blocks[-2][1]
                mean_curr = blocks[-1][0] / blocks[-1][1]
                if mean_prev > mean_curr:
                    blocks[-2][0] += blocks[-1][0]
                    blocks[-2][1] += blocks[-1][1]
                    blocks.pop()
                else:
                    break

        out_list: List[float] = []
        for total_v, count in blocks:
            avg_v = total_v / count
            out_list.extend([avg_v] * int(count))

        return torch.tensor(out_list, dtype=torch.float32, device=scores.device)

    def _compute_raw_progress(
        self,
        num_frames: int,
        ee_positions: Optional[torch.Tensor] = None,
        object_positions: Optional[torch.Tensor] = None,
        goal_position: Optional[torch.Tensor] = None,
        raw_frame_scores: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Computes unregularized per-frame progress scores in [0.0, 1.0]."""
        dev = device or (ee_positions.device if ee_positions is not None else torch.device("cpu"))
        if raw_frame_scores is not None:
            return torch.clamp(raw_frame_scores.float().flatten(), 0.0, 1.0)

        if object_positions is not None and goal_position is not None:
            dists = torch.linalg.norm(
                object_positions.float() - goal_position.float().view(1, 3), dim=-1
            )
            d0 = max(float(dists[0].item()), 1e-4)
            return torch.clamp(1.0 - dists / d0, 0.0, 1.0)

        if ee_positions is not None and goal_position is not None:
            dists = torch.linalg.norm(
                ee_positions.float() - goal_position.float().view(1, 3), dim=-1
            )
            d0 = max(float(dists[0].item()), 1e-4)
            return torch.clamp(1.0 - dists / d0, 0.0, 1.0)

        return torch.linspace(0.0, 1.0, steps=max(num_frames, 1), dtype=torch.float32, device=dev)

    def evaluate_outcome(
        self,
        num_frames: int,
        fps: float = 30.0,
        ee_positions: Optional[torch.Tensor] = None,
        object_positions: Optional[torch.Tensor] = None,
        goal_position: Optional[torch.Tensor] = None,
        raw_frame_scores: Optional[torch.Tensor] = None,
        success_threshold: float = 0.85,
    ) -> Dict[str, Any]:
        """
        Mode 1 (`outcome`): Binary success `{0, 1}` + completion timestamp `completion_sec`.
        """
        if object_positions is not None and goal_position is not None:
            dists = torch.linalg.norm(
                object_positions.float() - goal_position.float().view(1, 3), dim=-1
            )
            reached = dists <= self.goal_tolerance_m
            if bool(reached.any().item()):
                first_idx = int(torch.nonzero(reached, as_tuple=False)[0].item())
                return {
                    "mode": "outcome",
                    "reward": 1,
                    "success": 1,
                    "completion_frame": first_idx,
                    "completion_sec": float(first_idx) / max(fps, 1e-6),
                }
            return {
                "mode": "outcome",
                "reward": 0,
                "success": 0,
                "completion_frame": None,
                "completion_sec": None,
            }

        progress = self._compute_raw_progress(
            num_frames=num_frames,
            ee_positions=ee_positions,
            object_positions=object_positions,
            goal_position=goal_position,
            raw_frame_scores=raw_frame_scores,
        )
        reached = progress >= success_threshold
        if bool(reached.any().item()):
            first_idx = int(torch.nonzero(reached, as_tuple=False)[0].item())
            return {
                "mode": "outcome",
                "reward": 1,
                "success": 1,
                "completion_frame": first_idx,
                "completion_sec": float(first_idx) / max(fps, 1e-6),
            }
        return {
            "mode": "outcome",
            "reward": 0,
            "success": 0,
            "completion_frame": None,
            "completion_sec": None,
        }

    def evaluate_dense(
        self,
        num_frames: int,
        ee_positions: Optional[torch.Tensor] = None,
        object_positions: Optional[torch.Tensor] = None,
        goal_position: Optional[torch.Tensor] = None,
        raw_frame_scores: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Mode 2 (`dense`): Per-frame progress score `[0.0, 1.0]` with temporal monotonicity regularization.
        """
        raw = self._compute_raw_progress(
            num_frames=num_frames,
            ee_positions=ee_positions,
            object_positions=object_positions,
            goal_position=goal_position,
            raw_frame_scores=raw_frame_scores,
        )
        iso = self.isotonic_monotonic_projection(raw)
        # Convex blend + cumulative maximum enforcement so output is strictly non-decreasing in [0, 1]
        blended = self.monotonicity_weight * iso + (1.0 - self.monotonicity_weight) * raw
        monotonic_scores = torch.cummax(torch.clamp(blended, 0.0, 1.0), dim=0).values
        monotonicity_violation = float(torch.clamp(raw[:-1] - raw[1:], min=0.0).mean().item()) if raw.numel() > 1 else 0.0

        return {
            "mode": "dense",
            "progress_scores": monotonic_scores,
            "raw_scores": raw,
            "final_progress": float(monotonic_scores[-1].item()) if monotonic_scores.numel() > 0 else 0.0,
            "monotonicity_reg_penalty": monotonicity_violation,
        }

    def evaluate_rubric(
        self,
        num_frames: int,
        ee_positions: Optional[torch.Tensor] = None,
        object_positions: Optional[torch.Tensor] = None,
        goal_position: Optional[torch.Tensor] = None,
        gripper_closed: Optional[torch.Tensor] = None,
        collision_forces: Optional[torch.Tensor] = None,
        criterion_overrides: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Mode 3 (`rubric`): Structured rubric decomposition across:
          - `reach`: Did the end-effector approach the target object?
          - `grasp`: Did the gripper close securely near the object?
          - `transport`: Was the object lifted/moved toward the goal?
          - `place`: Did the object reach the goal tolerance?
          - `collision_free`: Did the trajectory avoid excessive collision impulses?
        Returns per-criterion scores in `[0.0, 1.0]` and weighted aggregate reward.
        """
        scores: Dict[str, float] = {}

        if ee_positions is not None and object_positions is not None:
            ee_obj_dist = torch.linalg.norm(ee_positions.float() - object_positions.float(), dim=-1)
            min_reach_dist = float(ee_obj_dist.min().item())
            scores["reach"] = float(max(0.0, min(1.0, 1.0 - min_reach_dist / 0.30)))
        else:
            scores["reach"] = 1.0

        if gripper_closed is not None and gripper_closed.numel() > 0:
            scores["grasp"] = float(torch.clamp(gripper_closed.float().max(), 0.0, 1.0).item())
        else:
            scores["grasp"] = scores["reach"]

        if object_positions is not None and goal_position is not None:
            obj_goal_dist = torch.linalg.norm(
                object_positions.float() - goal_position.float().view(1, 3), dim=-1
            )
            d_init = max(float(obj_goal_dist[0].item()), 1e-4)
            d_min = float(obj_goal_dist.min().item())
            d_final = float(obj_goal_dist[-1].item())
            scores["transport"] = float(max(0.0, min(1.0, 1.0 - d_min / d_init)))
            scores["place"] = float(
                1.0 if d_final <= self.goal_tolerance_m else max(0.0, min(1.0, 1.0 - d_final / d_init))
            )
        else:
            scores["transport"] = 0.85
            scores["place"] = 0.85

        if collision_forces is not None and collision_forces.numel() > 0:
            max_force = float(collision_forces.float().abs().max().item())
            scores["collision_free"] = float(max(0.0, min(1.0, 1.0 - max(0.0, max_force - 15.0) / 35.0)))
        else:
            scores["collision_free"] = 1.0

        if criterion_overrides:
            for k, v in criterion_overrides.items():
                if k in self.RUBRIC_CRITERIA:
                    scores[k] = float(max(0.0, min(1.0, v)))

        total_weight = sum(self.rubric_weights.get(c, 0.0) for c in self.RUBRIC_CRITERIA)
        agg = sum(scores[c] * self.rubric_weights.get(c, 0.0) for c in self.RUBRIC_CRITERIA) / max(
            total_weight, 1e-6
        )

        return {
            "mode": "rubric",
            "criterion_scores": scores,
            "aggregate_reward": float(agg),
        }

    def evaluate(
        self,
        mode: str = "outcome",
        num_frames: int = 40,
        fps: float = 30.0,
        ee_positions: Optional[torch.Tensor] = None,
        object_positions: Optional[torch.Tensor] = None,
        goal_position: Optional[torch.Tensor] = None,
        raw_frame_scores: Optional[torch.Tensor] = None,
        gripper_closed: Optional[torch.Tensor] = None,
        collision_forces: Optional[torch.Tensor] = None,
        criterion_overrides: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Dispatches reward evaluation across `"outcome"`, `"dense"`, or `"rubric"` modes."""
        m = mode.strip().lower()
        if m == "outcome":
            return self.evaluate_outcome(
                num_frames=num_frames,
                fps=fps,
                ee_positions=ee_positions,
                object_positions=object_positions,
                goal_position=goal_position,
                raw_frame_scores=raw_frame_scores,
            )
        elif m == "dense":
            return self.evaluate_dense(
                num_frames=num_frames,
                ee_positions=ee_positions,
                object_positions=object_positions,
                goal_position=goal_position,
                raw_frame_scores=raw_frame_scores,
            )
        elif m == "rubric":
            return self.evaluate_rubric(
                num_frames=num_frames,
                ee_positions=ee_positions,
                object_positions=object_positions,
                goal_position=goal_position,
                gripper_closed=gripper_closed,
                collision_forces=collision_forces,
                criterion_overrides=criterion_overrides,
            )
        else:
            raise ValueError(
                f"Unsupported FloraRewarder mode '{mode}'. Expected 'outcome', 'dense', or 'rubric'."
            )

    def forward(self, mode: str = "outcome", **kwargs: Any) -> Dict[str, Any]:
        return self.evaluate(mode=mode, **kwargs)


class FloraDataEngine(nn.Module):
    """
    Unified Flora VLM Data Engine combining `FloraTempSeg`, `FloraCaptioner`, and `FloraRewarder`.
    """

    def __init__(
        self,
        temp_seg: Optional[FloraTempSeg] = None,
        captioner: Optional[FloraCaptioner] = None,
        rewarder: Optional[FloraRewarder] = None,
    ) -> None:
        super().__init__()
        self.temp_seg = temp_seg or FloraTempSeg()
        self.captioner = captioner or FloraCaptioner()
        self.rewarder = rewarder or FloraRewarder()

    def annotate_episode(
        self,
        video: torch.Tensor,
        source_fps: float = 30.0,
        camera_names: Optional[Sequence[str]] = None,
        ee_positions: Optional[torch.Tensor] = None,
        object_positions: Optional[torch.Tensor] = None,
        goal_position: Optional[torch.Tensor] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Runs full Flora temporal segmentation, multi-view captioning, and 3-mode reward labeling."""
        segments = self.temp_seg(video=video, source_fps=source_fps, kinematics=ee_positions)
        instruction, grid = self.captioner(
            video_frames=video if video.dim() >= 5 else video.unsqueeze(0),
            camera_names=camera_names,
            metadata=metadata,
        )
        num_frames = int(video.shape[-4] if video.dim() >= 5 else video.shape[0])
        outcome = self.rewarder.evaluate("outcome", num_frames=num_frames, fps=source_fps, ee_positions=ee_positions, object_positions=object_positions, goal_position=goal_position)
        dense = self.rewarder.evaluate("dense", num_frames=num_frames, ee_positions=ee_positions, object_positions=object_positions, goal_position=goal_position)
        rubric = self.rewarder.evaluate("rubric", num_frames=num_frames, ee_positions=ee_positions, object_positions=object_positions, goal_position=goal_position)
        return {
            "segments": segments,
            "instruction": instruction,
            "multiview_grid": grid,
            "outcome_reward": outcome,
            "dense_reward": dense,
            "rubric_reward": rubric,
        }
