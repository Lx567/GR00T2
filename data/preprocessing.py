"""
GR00T 2 Multimodal Input Preprocessing, Visual Steering Overlays, and Noisy-Prefix RTC.

Implements:
- MultiViewVideoSlicer: Extracts 0.8s history @ 5 fps (T_hist = 5 frames/camera) and
  future video targets (T_future = 16 frames) at 224 x 320 RGB normalized to [-1.0, 1.0].
- VisualGuidanceOverlay (Sec. G.2): Renders visual steering markers onto the current frame t_0
  of the designated scene camera ("top" for YAM, "head" for Dexter):
    * Filled disc (•) for grasp targets
    * Plus-shaped cross (+) for release targets
    * Magenta RGB(255, 0, 255) for left arm, Cyan RGB(0, 255, 255) for right arm
- AutoVisualGuidanceLabeler (Sec. G.2): Automatically detects grasp/release transitions from
  gripper width trajectories (w_t) or fingertip contact forces (||f_t|| > 0.1N), looks up 3D
  end-effector pose, projects to 2D pixel coordinates (u, v) via K and T_cam_base, and overlays
  the steering markers.
- NoisyPrefixRTCInjector (Sec. 4.6.2 & I.2): Extracts committed action prefix a_{t:t+d}
  (e.g., d=4 for 160ms or d=8 for 320ms at 25 Hz) and injects Gaussian noise sigma=0.1
  during training/fine-tuning while passing clean prefixes during inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SteeringMarker:
    """Represents a single 2D visual steering marker on the scene camera."""

    u: float  # Horizontal pixel coordinate (column, [0, W-1])
    v: float  # Vertical pixel coordinate (row, [0, H-1])
    action_type: str  # "grasp" (filled disc) or "release" (plus-shaped cross)
    arm: str  # "left" (Magenta RGB(255,0,255)) or "right" (Cyan RGB(0,255,255))
    transition_step: int = 0
    confidence: float = 1.0


class MultiViewVideoSlicer(nn.Module):
    """
    Slices multi-view video streams into 0.8s history @ 5 fps (T_hist = 5 frames per camera)
    and future video targets (T_future = 16 frames per camera) at 224 x 320 RGB,
    normalized to [-1.0, 1.0].
    """

    def __init__(
        self,
        t_hist: int = 5,
        t_future: int = 16,
        hist_duration_sec: float = 0.8,
        hist_fps: float = 5.0,
        future_fps: float = 10.0,
        target_height: int = 224,
        target_width: int = 320,
    ) -> None:
        super().__init__()
        self.t_hist = t_hist
        self.t_future = t_future
        self.hist_duration_sec = hist_duration_sec
        self.hist_fps = hist_fps
        self.future_fps = future_fps
        self.target_height = target_height
        self.target_width = target_width

    @staticmethod
    def normalize_to_minus_one_one(frames: torch.Tensor) -> torch.Tensor:
        """
        Normalizes input RGB tensor to [-1.0, 1.0].
        Accepts uint8 [0, 255], float [0.0, 255.0], float [0.0, 1.0], or already [-1.0, 1.0].
        """
        if frames.dtype == torch.uint8:
            return frames.float() / 127.5 - 1.0
        frames_f = frames.float()
        f_min = float(frames_f.min().item()) if frames_f.numel() > 0 else 0.0
        f_max = float(frames_f.max().item()) if frames_f.numel() > 0 else 1.0
        if f_max > 1.05:
            return (frames_f / 127.5) - 1.0
        if f_min >= -0.01 and f_max <= 1.05:
            return frames_f * 2.0 - 1.0
        return torch.clamp(frames_f, -1.0, 1.0)

    def _resize_video_tensor(self, video: torch.Tensor) -> torch.Tensor:
        """
        Resizes a 6D tensor [B, N_cam, T, 3, H, W] to [B, N_cam, T, 3, target_height, target_width].
        """
        b, n_cam, t, c, h, w = video.shape
        if h == self.target_height and w == self.target_width:
            return video
        flat = video.reshape(b * n_cam * t, c, h, w)
        resized = F.interpolate(
            flat,
            size=(self.target_height, self.target_width),
            mode="bilinear",
            align_corners=False,
        )
        return resized.reshape(b, n_cam, t, c, self.target_height, self.target_width)

    def compute_frame_indices(
        self,
        t0_idx: int,
        total_frames: int,
        source_fps: float = 30.0,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes history and future frame indices relative to current frame t0_idx.
        History spans 0.8s up to t0_idx at 5 fps (5 frames: t0 - 0.8s, -0.6s, -0.4s, -0.2s, t0).
        Future spans T_future frames after t0_idx at future_fps.
        """
        if self.t_hist <= 1:
            hist_offsets_sec = torch.zeros(1, dtype=torch.float32, device=device)
        else:
            # 5 frames spanning [-0.8s, 0.0s] at 5 fps (0.2s step)
            step_sec = 1.0 / max(self.hist_fps, 1e-6)
            hist_offsets_sec = -torch.arange(
                self.t_hist - 1, -1, -1, dtype=torch.float32, device=device
            ) * step_sec

        hist_indices = torch.round(t0_idx + hist_offsets_sec * source_fps).long()
        hist_indices = torch.clamp(hist_indices, 0, max(total_frames - 1, 0))

        if self.t_future <= 0:
            future_indices = torch.empty(0, dtype=torch.long, device=device)
        else:
            future_step_sec = 1.0 / max(self.future_fps, 1e-6)
            future_offsets_sec = (
                torch.arange(1, self.t_future + 1, dtype=torch.float32, device=device)
                * future_step_sec
            )
            future_indices = torch.round(t0_idx + future_offsets_sec * source_fps).long()
            future_indices = torch.clamp(future_indices, 0, max(total_frames - 1, 0))

        return hist_indices, future_indices

    def slice_history_and_future(
        self,
        video: torch.Tensor,
        t0_idx: int = 0,
        source_fps: float = 30.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Extracts history and future multi-view video tensors.

        Args:
            video: Tensor of shape [B, N_cam, T_raw, 3, H, W] or [N_cam, T_raw, 3, H, W]
                   or channel-last [..., H, W, 3].
            t0_idx: Current frame index t_0 in the raw video stream.
            source_fps: Frame rate of the input raw video stream.

        Returns:
            Dictionary with:
                - "video_hist": [B, N_cam, T_hist, 3, 224, 320] in [-1.0, 1.0]
                - "video_future": [B, N_cam, T_future, 3, 224, 320] in [-1.0, 1.0]
                - "video_combined": [B, N_cam, T_hist + T_future, 3, 224, 320] in [-1.0, 1.0]
                - "hist_indices": [T_hist]
                - "future_indices": [T_future]
        """
        unbatched = False
        if video.dim() == 5:
            video = video.unsqueeze(0)
            unbatched = True
        if video.dim() != 6:
            raise ValueError(
                f"Expected 5D [N_cam, T, C, H, W] or 6D [B, N_cam, T, C, H, W] tensor, got {video.shape}"
            )

        # Handle channel-last [B, N_cam, T, H, W, 3] if needed
        if video.shape[3] != 3 and video.shape[-1] == 3:
            video = video.permute(0, 1, 2, 5, 3, 4).contiguous()

        total_frames = video.shape[2]
        hist_idx, fut_idx = self.compute_frame_indices(
            t0_idx=t0_idx,
            total_frames=total_frames,
            source_fps=source_fps,
            device=video.device,
        )

        hist_raw = video.index_select(dim=2, index=hist_idx)
        hist_norm = self.normalize_to_minus_one_one(hist_raw)
        hist_out = self._resize_video_tensor(hist_norm)

        if self.t_future > 0:
            fut_raw = video.index_select(dim=2, index=fut_idx)
            fut_norm = self.normalize_to_minus_one_one(fut_raw)
            fut_out = self._resize_video_tensor(fut_norm)
            combined = torch.cat([hist_out, fut_out], dim=2)
        else:
            b, n_cam = hist_out.shape[:2]
            fut_out = torch.empty(
                (b, n_cam, 0, 3, self.target_height, self.target_width),
                dtype=hist_out.dtype,
                device=hist_out.device,
            )
            combined = hist_out

        if unbatched:
            return {
                "video_hist": hist_out.squeeze(0),
                "video_future": fut_out.squeeze(0),
                "video_combined": combined.squeeze(0),
                "hist_indices": hist_idx,
                "future_indices": fut_idx,
            }
        return {
            "video_hist": hist_out,
            "video_future": fut_out,
            "video_combined": combined,
            "hist_indices": hist_idx,
            "future_indices": fut_idx,
        }

    def forward(
        self,
        video: torch.Tensor,
        t0_idx: int = 0,
        source_fps: float = 30.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (video_hist, video_future) of shapes:
        - video_hist: [B, N_cam, T_hist, 3, 224, 320] in [-1.0, 1.0]
        - video_future: [B, N_cam, T_future, 3, 224, 320] in [-1.0, 1.0]
        """
        out = self.slice_history_and_future(video=video, t0_idx=t0_idx, source_fps=source_fps)
        return out["video_hist"], out["video_future"]


class VisualGuidanceOverlay(nn.Module):
    """
    Visual Steering Overlay (Sec. G.2):
    Renders visual steering markers directly onto the current frame t_0 of the designated
    scene camera ("top" for YAM, "head" for Dexter):
      - Filled disc (•) for grasp targets
      - Plus-shaped cross (+) for release targets
      - Magenta RGB(255, 0, 255) for the left arm
      - Cyan RGB(0, 255, 255) for the right arm
    """

    LEFT_ARM_RGB_UINT8: Tuple[int, int, int] = (255, 0, 255)  # Magenta
    RIGHT_ARM_RGB_UINT8: Tuple[int, int, int] = (0, 255, 255)  # Cyan

    SCENE_CAMERA_BY_EMBODIMENT: Dict[str, str] = {
        "YAM": "top",
        "DEXTER": "head",
        "DEXUMI": "head",
        "G1": "head",
        "DROID": "ext1",
    }

    def __init__(
        self,
        disc_radius: int = 6,
        cross_half_size: int = 7,
        cross_thickness: int = 2,
    ) -> None:
        super().__init__()
        self.disc_radius = disc_radius
        self.cross_half_size = cross_half_size
        self.cross_thickness = cross_thickness

    @classmethod
    def get_scene_camera_name(cls, embodiment: str) -> str:
        """Returns the designated scene camera name for an embodiment ('top' for YAM, 'head' for Dexter)."""
        key = str(embodiment).upper().split(".")[-1]
        return cls.SCENE_CAMERA_BY_EMBODIMENT.get(key, "top")

    @classmethod
    def resolve_scene_camera_index(
        cls,
        camera_names: Optional[Sequence[str]] = None,
        embodiment: str = "YAM",
    ) -> int:
        """Finds the camera index corresponding to the embodiment's designated scene camera."""
        if not camera_names:
            return 0
        target_name = cls.get_scene_camera_name(embodiment)
        for idx, name in enumerate(camera_names):
            if name.lower() == target_name.lower():
                return idx
        # Fallback to "top" or "head" if present
        for idx, name in enumerate(camera_names):
            if name.lower() in ("top", "head"):
                return idx
        return 0

    def _color_for_arm(
        self,
        arm: str,
        dtype: torch.dtype,
        device: torch.device,
        value_range: str,
    ) -> torch.Tensor:
        """
        Returns a [3] RGB tensor in the matching scale:
          - "uint8" / "255": [0, 255]
          - "zero_one": [0.0, 1.0]
          - "minus_one_one": [-1.0, 1.0]
        """
        arm_clean = arm.strip().lower()
        if arm_clean.startswith("l"):
            rgb_255 = torch.tensor(self.LEFT_ARM_RGB_UINT8, dtype=torch.float32, device=device)
        elif arm_clean.startswith("r"):
            rgb_255 = torch.tensor(self.RIGHT_ARM_RGB_UINT8, dtype=torch.float32, device=device)
        else:
            raise ValueError(f"Unsupported arm '{arm}'. Expected 'left' or 'right'.")

        if value_range == "255":
            return rgb_255.to(dtype=dtype)
        elif value_range == "zero_one":
            return (rgb_255 / 255.0).to(dtype=dtype)
        else:
            # [-1.0, 1.0]
            return ((rgb_255 / 127.5) - 1.0).to(dtype=dtype)

    @staticmethod
    def _infer_value_range(frame: torch.Tensor) -> str:
        if frame.dtype == torch.uint8:
            return "255"
        f_min = float(frame.min().item()) if frame.numel() > 0 else -1.0
        f_max = float(frame.max().item()) if frame.numel() > 0 else 1.0
        if f_max > 1.05:
            return "255"
        if f_min < -0.01:
            return "minus_one_one"
        return "zero_one"

    def render_marker_on_frame(
        self,
        frame: torch.Tensor,
        u: float,
        v: float,
        action_type: str,
        arm: str,
        value_range: Optional[str] = None,
    ) -> torch.Tensor:
        """
        Renders a single marker onto a [3, H, W] frame tensor (returns a modified clone).
        - action_type == "grasp": filled disc (•) of radius `self.disc_radius`
        - action_type == "release": plus-shaped cross (+) of half-size `self.cross_half_size`
        - arm == "left": Magenta RGB(255, 0, 255)
        - arm == "right": Cyan RGB(0, 255, 255)
        """
        if frame.dim() != 3 or frame.shape[0] != 3:
            raise ValueError(f"Expected frame of shape [3, H, W], got {frame.shape}")

        out = frame.clone()
        _, h, w = out.shape
        v_range = value_range or self._infer_value_range(out)
        color = self._color_for_arm(arm, out.dtype, out.device, v_range).view(3, 1, 1)

        cx = int(round(float(u)))
        cy = int(round(float(v)))
        if cx < 0 or cx >= w or cy < 0 or cy >= h:
            return out

        act = action_type.strip().lower()
        yy = torch.arange(h, device=out.device).view(h, 1)
        xx = torch.arange(w, device=out.device).view(1, w)

        if act == "grasp":
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= (self.disc_radius ** 2)
        elif act == "release":
            horiz = (
                ( torch.abs(yy - cy) < self.cross_thickness )
                & ( torch.abs(xx - cx) <= self.cross_half_size )
            )
            vert = (
                ( torch.abs(xx - cx) < self.cross_thickness )
                & ( torch.abs(yy - cy) <= self.cross_half_size )
            )
            mask = horiz | vert
        else:
            raise ValueError(
                f"Unsupported action_type '{action_type}'. Expected 'grasp' or 'release'."
            )

        out = torch.where(mask.unsqueeze(0), color.expand_as(out), out)
        return out

    def forward(
        self,
        video_hist: torch.Tensor,
        markers: Union[Sequence[SteeringMarker], Sequence[Sequence[SteeringMarker]]],
        camera_names: Optional[Sequence[str]] = None,
        embodiment: str = "YAM",
        t0_frame_idx: int = -1,
    ) -> torch.Tensor:
        """
        Overlays visual steering markers onto current frame t_0 (default last history frame -1)
        of the designated scene camera ("top" for YAM, "head" for Dexter).

        Args:
            video_hist: [B, N_cam, T_hist, 3, H, W] or [N_cam, T_hist, 3, H, W] or [3, H, W]
            markers: Either a flat list of `SteeringMarker` (applied to all batch items)
                     or a per-batch list of lists of `SteeringMarker`.
            camera_names: Optional list of camera names (e.g. ["top", "left_wrist", "right_wrist"]).
            embodiment: Embodiment name ("YAM", "DEXTER", etc.).
            t0_frame_idx: Index of current frame t_0 along T_hist (default -1).
        """
        if video_hist.dim() == 3:
            # Single frame [3, H, W]
            v_range = self._infer_value_range(video_hist)
            out = video_hist.clone()
            flat_markers: Sequence[SteeringMarker] = (
                markers[0]  # type: ignore[index]
                if (len(markers) > 0 and isinstance(markers[0], (list, tuple)))
                else markers  # type: ignore[assignment]
            )
            for m in flat_markers:
                out = self.render_marker_on_frame(
                    out, m.u, m.v, m.action_type, m.arm, value_range=v_range
                )
            return out

        unbatched = False
        if video_hist.dim() == 5:
            video_hist = video_hist.unsqueeze(0)
            unbatched = True

        out = video_hist.clone()
        b = out.shape[0]
        cam_idx = self.resolve_scene_camera_index(camera_names=camera_names, embodiment=embodiment)
        v_range = self._infer_value_range(out)

        for batch_i in range(b):
            if len(markers) > 0 and isinstance(markers[0], (list, tuple)):
                batch_markers: Sequence[SteeringMarker] = markers[batch_i]  # type: ignore[index]
            else:
                batch_markers = markers  # type: ignore[assignment]

            frame_t0 = out[batch_i, cam_idx, t0_frame_idx]
            for m in batch_markers:
                frame_t0 = self.render_marker_on_frame(
                    frame_t0, m.u, m.v, m.action_type, m.arm, value_range=v_range
                )
            out[batch_i, cam_idx, t0_frame_idx] = frame_t0

        return out.squeeze(0) if unbatched else out


class AutoVisualGuidanceLabeler(nn.Module):
    """
    Automatic Visual Guidance Labeler (Sec. G.2):
    - Automatically detects grasp/release transition timestamps from gripper width trajectories (w_t)
      or fingertip contact forces (||f_t|| > 0.1N).
    - Looks up the 3D end-effector pose at each transition timestamp.
    - Projects the 3D position into the current frame's 2D camera pixel coordinates (u, v)
      using camera intrinsics K and extrinsics T_cam_base.
    - Overlays the corresponding Magenta (left) / Cyan (right) filled disc (grasp) or cross (release).
    """

    def __init__(
        self,
        contact_force_threshold_n: float = 0.1,
        gripper_close_threshold: float = 0.04,
        gripper_delta_threshold: float = 0.015,
        overlay: Optional[VisualGuidanceOverlay] = None,
    ) -> None:
        super().__init__()
        self.contact_force_threshold_n = contact_force_threshold_n
        self.gripper_close_threshold = gripper_close_threshold
        self.gripper_delta_threshold = gripper_delta_threshold
        self.overlay = overlay or VisualGuidanceOverlay()

    def detect_transitions_for_arm(
        self,
        arm: str,
        gripper_widths: Optional[torch.Tensor] = None,
        contact_forces: Optional[torch.Tensor] = None,
    ) -> List[Tuple[int, str]]:
        """
        Detects (step_index, action_type) where action_type in {"grasp", "release"}
        from a 1D gripper width trajectory `w_t` [T] and/or contact force trajectory `f_t` [T, 3] or [T].

        Priority:
          1. If `contact_forces` is provided, computes ||f_t||_2 (or abs if 1D) and detects rising edges
             crossing `contact_force_threshold_n` (0.1N) as "grasp" and falling edges as "release".
          2. If `gripper_widths` is provided, detects closing transitions (w_t drops below
             `gripper_close_threshold` or sharp negative delta) as "grasp" and opening transitions as "release".
        """
        transitions: List[Tuple[int, str]] = []

        if contact_forces is not None and contact_forces.numel() > 0:
            if contact_forces.dim() >= 2:
                force_mag = torch.linalg.norm(contact_forces.float(), dim=-1)
            else:
                force_mag = torch.abs(contact_forces.float())

            is_contact = force_mag > self.contact_force_threshold_n
            for t in range(1, int(is_contact.shape[0])):
                prev_c = bool(is_contact[t - 1].item())
                curr_c = bool(is_contact[t].item())
                if not prev_c and curr_c:
                    transitions.append((t, "grasp"))
                elif prev_c and not curr_c:
                    transitions.append((t, "release"))

        if not transitions and gripper_widths is not None and gripper_widths.numel() > 1:
            w = gripper_widths.float().flatten()
            # Determine adaptive threshold if normalized or metric
            w_min = float(w.min().item())
            w_max = float(w.max().item())
            if (w_max - w_min) > self.gripper_delta_threshold:
                mid_thresh = 0.5 * (w_min + w_max)
            else:
                mid_thresh = self.gripper_close_threshold

            is_closed = w < mid_thresh
            for t in range(1, int(w.shape[0])):
                prev_closed = bool(is_closed[t - 1].item())
                curr_closed = bool(is_closed[t].item())
                if not prev_closed and curr_closed:
                    transitions.append((t, "grasp"))
                elif prev_closed and not curr_closed:
                    transitions.append((t, "release"))

        return transitions

    @staticmethod
    def project_3d_to_2d(
        point_3d_base: torch.Tensor,
        K: torch.Tensor,
        T_cam_base: torch.Tensor,
    ) -> Tuple[float, float, float]:
        """
        Projects a 3D point in base frame `point_3d_base` ([3] or [4, 4] pose matrix) into
        2D camera pixel coordinates (u, v) and depth z_cam using intrinsics K [3, 3]
        and extrinsics T_cam_base [4, 4].
        """
        if point_3d_base.shape == (4, 4):
            pos_base = point_3d_base[:3, 3].float()
        else:
            pos_base = point_3d_base.float().flatten()[:3]

        T = T_cam_base.float()
        K_f = K.float()
        homog_base = torch.cat(
            [pos_base, torch.ones(1, dtype=torch.float32, device=pos_base.device)], dim=0
        )
        p_cam = (T @ homog_base)[:3]
        z_cam = float(p_cam[2].item())
        z_safe = max(z_cam, 1e-4) if z_cam >= 0.0 else min(z_cam, -1e-4)
        uvw = K_f @ p_cam
        u = float((uvw[0] / z_safe).item())
        v = float((uvw[1] / z_safe).item())
        return u, v, z_cam

    def extract_markers(
        self,
        ee_poses_base: Dict[str, torch.Tensor],
        K: torch.Tensor,
        T_cam_base: torch.Tensor,
        gripper_widths: Optional[Dict[str, torch.Tensor]] = None,
        contact_forces: Optional[Dict[str, torch.Tensor]] = None,
        image_size: Tuple[int, int] = (224, 320),
    ) -> List[SteeringMarker]:
        """
        Detects grasp/release transitions for left and right arms, projects 3D EE poses at
        those transitions into 2D camera coordinates (u, v), and returns SteeringMarker objects.

        Args:
            ee_poses_base: Dict mapping "left" and/or "right" to [T, 3], [T, 7], or [T, 4, 4] poses.
            K: Camera intrinsics [3, 3].
            T_cam_base: Camera extrinsics [4, 4] (transforms base frame points to camera frame).
            gripper_widths: Optional dict {"left": [T], "right": [T]}.
            contact_forces: Optional dict {"left": [T, 3], "right": [T, 3]}.
            image_size: (H, W) used to clamp/validate pixel coordinates.
        """
        h, w = image_size
        markers: List[SteeringMarker] = []

        for arm in ("left", "right"):
            if arm not in ee_poses_base:
                continue
            poses = ee_poses_base[arm]
            w_traj = gripper_widths.get(arm) if gripper_widths is not None else None
            f_traj = contact_forces.get(arm) if contact_forces is not None else None

            transitions = self.detect_transitions_for_arm(
                arm=arm,
                gripper_widths=w_traj,
                contact_forces=f_traj,
            )
            for step_idx, act_type in transitions:
                step_clamped = min(max(step_idx, 0), int(poses.shape[0]) - 1)
                pose_t = poses[step_clamped]
                u, v, z_cam = self.project_3d_to_2d(pose_t, K=K, T_cam_base=T_cam_base)
                if z_cam > 0.0:
                    u_clamped = min(max(u, 0.0), float(w - 1))
                    v_clamped = min(max(v, 0.0), float(h - 1))
                    markers.append(
                        SteeringMarker(
                            u=u_clamped,
                            v=v_clamped,
                            action_type=act_type,
                            arm=arm,
                            transition_step=step_clamped,
                        )
                    )
        return markers

    def forward(
        self,
        video_hist: torch.Tensor,
        ee_poses_base: Dict[str, torch.Tensor],
        K: torch.Tensor,
        T_cam_base: torch.Tensor,
        gripper_widths: Optional[Dict[str, torch.Tensor]] = None,
        contact_forces: Optional[Dict[str, torch.Tensor]] = None,
        camera_names: Optional[Sequence[str]] = None,
        embodiment: str = "YAM",
    ) -> Tuple[torch.Tensor, List[SteeringMarker]]:
        """
        Automatically labels and overlays grasp/release steering markers onto `video_hist`.
        Returns (overlaid_video_hist, markers).
        """
        h, w = int(video_hist.shape[-2]), int(video_hist.shape[-1])
        markers = self.extract_markers(
            ee_poses_base=ee_poses_base,
            K=K,
            T_cam_base=T_cam_base,
            gripper_widths=gripper_widths,
            contact_forces=contact_forces,
            image_size=(h, w),
        )
        overlaid = self.overlay(
            video_hist=video_hist,
            markers=markers,
            camera_names=camera_names,
            embodiment=embodiment,
        )
        return overlaid, markers


class NoisyPrefixRTCInjector(nn.Module):
    """
    Noisy-Prefix Real-Time Chunking (RTC) Injector (Sec. 4.6.2 & Sec. I.2).

    Given an action chunk `a_{t:t+H}` and committed prefix length `d`
    (e.g., `d=4` for 160ms or `d=8` for 320ms delay at 25 Hz), extracts `a_committed = a_{t:t+d}`.
    During training/fine-tuning (5k steps), injects Gaussian noise `sigma = 0.1`:
        `a_committed_noisy = a_committed + 0.1 * randn_like(a_committed)`
    to bridge the distribution shift between teacher-forced ground-truth prefixes and deployed
    model-predicted prefixes. During inference, passes clean `a_committed`.
    """

    def __init__(
        self,
        default_prefix_len: int = 4,
        noise_std: float = 0.1,
        anneal_steps: int = 5000,
    ) -> None:
        super().__init__()
        self.default_prefix_len = default_prefix_len
        self.noise_std = noise_std
        self.anneal_steps = anneal_steps

    def extract_committed_prefix(
        self,
        action_chunk: torch.Tensor,
        prefix_len: Optional[int] = None,
        inject_noise: Optional[bool] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extracts the committed prefix `a_{t:t+d}` from `action_chunk` (`[B, H, D_a]` or `[H, D_a]`),
        injecting Gaussian noise (`sigma = 0.1`) during training and passing clean `a_committed`
        during inference.

        Returns:
            (a_committed_out, prefix_mask):
              - a_committed_out: `[B, d, D_a]` (or `[d, D_a]` if unbatched)
              - prefix_mask: boolean mask `[B, H]` (or `[H]`) with True on `[0:d]`
        """
        unbatched = False
        if action_chunk.dim() == 2:
            action_chunk = action_chunk.unsqueeze(0)
            unbatched = True
        if action_chunk.dim() != 3:
            raise ValueError(
                f"Expected action_chunk of shape [B, H, D_a] or [H, D_a], got {action_chunk.shape}"
            )

        b, h, _ = action_chunk.shape
        d = self.default_prefix_len if prefix_len is None else int(prefix_len)
        d = max(0, min(d, h))

        a_committed = action_chunk[:, :d, :].clone()
        use_noise = self.training if inject_noise is None else bool(inject_noise)

        if use_noise and d > 0 and self.noise_std > 0.0:
            if generator is not None:
                noise = torch.randn(
                    a_committed.shape,
                    dtype=a_committed.dtype,
                    device=a_committed.device,
                    generator=generator,
                )
            else:
                noise = torch.randn_like(a_committed)
            a_committed = a_committed + self.noise_std * noise

        prefix_mask = torch.zeros((b, h), dtype=torch.bool, device=action_chunk.device)
        if d > 0:
            prefix_mask[:, :d] = True

        if unbatched:
            return a_committed.squeeze(0), prefix_mask.squeeze(0)
        return a_committed, prefix_mask

    def forward(
        self,
        action_chunk: torch.Tensor,
        prefix_len: Optional[int] = None,
        inject_noise: Optional[bool] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Returns `a_committed` (`[B, d, D_a]` or `[d, D_a]`), noisy in train mode and clean in eval mode."""
        a_committed, _ = self.extract_committed_prefix(
            action_chunk=action_chunk,
            prefix_len=prefix_len,
            inject_noise=inject_noise,
            generator=generator,
        )
        return a_committed
