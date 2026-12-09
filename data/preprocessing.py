"""
GR00T 2 Multimodal Input Preprocessing, Augmentations, Visual Steering Overlays, and Noisy-Prefix RTC.

Implements:
- MultiViewVideoSlicer: Extracts 0.8s history @ 5 fps (T_hist = 5 frames/camera) and
  future video targets (T_future = 16 frames) at 224 x 320 RGB normalized to [-1.0, 1.0],
  with explicit input_range control ("auto", "uint8", "unit", "signed") and joint
  episode-level scale inference so history & future always share the exact same affine transform.
- SpatialCropResizeAugmentation & CodecAugmentation & GR00T2VideoAugmentationPipeline (App. K.4.3):
  95% random spatial crop + resize to 224x320 and MP4V (PyAV) / JPEG (OpenCV) codec augmentation.
- VisualGuidanceOverlay (Sec. G.2): Renders visual steering markers onto the current frame t_0
  of the designated scene camera ("top" for YAM, "head" for Dexter):
    * Filled disc (•) for grasp targets
    * Plus-shaped cross (+) for release targets
    * Magenta RGB(255, 0, 255) for left arm, Cyan RGB(0, 255, 255) for right arm
- AutoVisualGuidanceLabeler (Sec. G.2): Automatically detects grasp/release transitions from
  fingertip contact forces (||f_t|| > 0.1N, Dexter) or gripper width trajectories (w_t, YAM),
  looks up 3D end-effector pose, projects to 2D pixel coordinates (u, v) via K and T_cam_base,
  strictly filters out-of-FOV projections (no border clamping), and overlays the steering markers.
- NoisyPrefixRTCInjector (Sec. 4.6.2 & I.2): Single authoritative source of training-time
  Noisy-Prefix RTC Gaussian noise (sigma=0.1) with optional annealing schedule and committed-prefix
  action loss mask generation.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import av  # type: ignore

    HAS_PYAV = True
except Exception:
    av = None
    HAS_PYAV = False

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except Exception:
    cv2 = None
    HAS_CV2 = False


InputRangeType = Literal["auto", "uint8", "unit", "signed"]


@dataclass
class SteeringMarker:
    """Represents a single 2D visual steering marker on the scene camera."""

    u: float  # Horizontal pixel coordinate (column, [0, W-1])
    v: float  # Vertical pixel coordinate (row, [0, H-1])
    action_type: str  # "grasp" (filled disc) or "release" (plus-shaped cross)
    arm: str  # "left" (Magenta RGB(255,0,255)) or "right" (Cyan RGB(0,255,255))
    transition_step: int = 0
    confidence: float = 1.0


class SpatialCropResizeAugmentation(nn.Module):
    """
    Whitepaper App. K.4.3 Spatial Augmentation:
    Randomly crops a sub-region retaining `crop_fraction` (default 0.95 = 95%) of each
    spatial dimension consistently across all frames of a clip, then resizes to
    `(target_height, target_width)` (default 224 x 320).

    In eval mode, performs a deterministic centered crop (or direct resize when `eval_center_crop=False`).
    """

    def __init__(
        self,
        crop_fraction: float = 0.95,
        target_height: int = 224,
        target_width: int = 320,
        shared_across_cameras: bool = False,
        eval_center_crop: bool = False,
    ) -> None:
        super().__init__()
        if not (0.0 < crop_fraction <= 1.0):
            raise ValueError(f"crop_fraction must be in (0, 1], got {crop_fraction}")
        self.crop_fraction = float(crop_fraction)
        self.target_height = int(target_height)
        self.target_width = int(target_width)
        self.shared_across_cameras = bool(shared_across_cameras)
        self.eval_center_crop = bool(eval_center_crop)

    def _crop_and_resize_clip(
        self,
        clip: torch.Tensor,
        top: int,
        left: int,
        crop_h: int,
        crop_w: int,
    ) -> torch.Tensor:
        """Crops `[T, C, H, W]` to `[T, C, crop_h, crop_w]` and resizes to `(target_height, target_width)`."""
        cropped = clip[:, :, top : top + crop_h, left : left + crop_w]
        if cropped.shape[-2] == self.target_height and cropped.shape[-1] == self.target_width:
            return cropped
        return F.interpolate(
            cropped.float(),
            size=(self.target_height, self.target_width),
            mode="bilinear",
            align_corners=False,
        ).to(dtype=clip.dtype)

    def forward(
        self,
        video: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        Applies consistent 95% spatial crop + resize to `(224, 320)`.

        Supports shapes:
          - `[B, N_cam, T, C, H, W]`
          - `[N_cam, T, C, H, W]`
          - `[T, C, H, W]`
          - `[C, H, W]`
        """
        orig_dim = video.dim()
        if orig_dim == 3:
            v6 = video.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        elif orig_dim == 4:
            v6 = video.unsqueeze(0).unsqueeze(0)
        elif orig_dim == 5:
            v6 = video.unsqueeze(0)
        elif orig_dim == 6:
            v6 = video
        else:
            raise ValueError(f"Expected 3D/4D/5D/6D video tensor, got shape {video.shape}")

        b, n_cam, t, c, h, w = v6.shape
        if not self.training and not self.eval_center_crop:
            flat = v6.reshape(b * n_cam * t, c, h, w)
            if h == self.target_height and w == self.target_width:
                out = v6
            else:
                out = (
                    F.interpolate(
                        flat.float(),
                        size=(self.target_height, self.target_width),
                        mode="bilinear",
                        align_corners=False,
                    )
                    .to(dtype=v6.dtype)
                    .reshape(b, n_cam, t, c, self.target_height, self.target_width)
                )
        else:
            crop_h = max(1, min(h, int(round(h * self.crop_fraction))))
            crop_w = max(1, min(w, int(round(w * self.crop_fraction))))
            max_top = max(0, h - crop_h)
            max_left = max(0, w - crop_w)

            out_batches: List[torch.Tensor] = []
            for bi in range(b):
                cam_outs: List[torch.Tensor] = []
                shared_top: Optional[int] = None
                shared_left: Optional[int] = None
                for ci in range(n_cam):
                    if self.shared_across_cameras and shared_top is not None and shared_left is not None:
                        top, left = shared_top, shared_left
                    elif self.training:
                        top = (
                            int(torch.randint(0, max_top + 1, (1,), generator=generator).item())
                            if max_top > 0
                            else 0
                        )
                        left = (
                            int(torch.randint(0, max_left + 1, (1,), generator=generator).item())
                            if max_left > 0
                            else 0
                        )
                    else:
                        top = max_top // 2
                        left = max_left // 2
                    shared_top, shared_left = top, left
                    cam_outs.append(
                        self._crop_and_resize_clip(v6[bi, ci], top, left, crop_h, crop_w)
                    )
                out_batches.append(torch.stack(cam_outs, dim=0))
            out = torch.stack(out_batches, dim=0)

        if orig_dim == 3:
            return out[0, 0, 0]
        if orig_dim == 4:
            return out[0, 0]
        if orig_dim == 5:
            return out[0]
        return out


class CodecAugmentation(nn.Module):
    """
    Whitepaper App. K.4.3 Video Codec Augmentation (MP4V / JPEG).

    Simulates real-world video compression artifacts (matching deployment camera / MP4V
    prefetched serving pipelines) by round-tripping clips through in-memory MP4V (`mpeg4`
    via PyAV, or OpenCV JPEG fallback) and restoring original dtype, value range, and device.
    """

    def __init__(
        self,
        codec: Literal["mp4v", "jpeg", "random"] = "mp4v",
        p: float = 0.5,
        fps: int = 10,
        mp4v_bitrate_range: Tuple[int, int] = (300_000, 2_000_000),
        jpeg_quality_range: Tuple[int, int] = (45, 92),
        input_range: InputRangeType = "signed",
    ) -> None:
        super().__init__()
        self.codec = codec
        self.p = float(p)
        self.fps = max(1, int(fps))
        self.mp4v_bitrate_range = (int(mp4v_bitrate_range[0]), int(mp4v_bitrate_range[1]))
        self.jpeg_quality_range = (int(jpeg_quality_range[0]), int(jpeg_quality_range[1]))
        self.input_range: InputRangeType = input_range

    @staticmethod
    def _to_uint8_hwc(clip: torch.Tensor, value_range: InputRangeType) -> np.ndarray:
        """Converts `[T, 3, H, W]` tensor to `[T, H, W, 3]` uint8 numpy array."""
        x = clip.detach().cpu()
        if value_range == "uint8" or x.dtype == torch.uint8:
            arr = torch.clamp(x.float(), 0.0, 255.0).round().to(torch.uint8)
        elif value_range == "unit":
            arr = torch.clamp(x.float() * 255.0, 0.0, 255.0).round().to(torch.uint8)
        else:
            arr = torch.clamp((x.float() + 1.0) * 127.5, 0.0, 255.0).round().to(torch.uint8)
        return arr.permute(0, 2, 3, 1).contiguous().numpy()

    @staticmethod
    def _from_uint8_hwc(
        arr: np.ndarray,
        value_range: InputRangeType,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2)
        if value_range == "uint8" or dtype == torch.uint8:
            return t.to(device=device, dtype=dtype)
        if value_range == "unit":
            return (t.float() / 255.0).to(device=device, dtype=dtype)
        return (t.float() / 127.5 - 1.0).to(device=device, dtype=dtype)

    def _roundtrip_mp4v(self, frames_u8: np.ndarray, bitrate: int) -> np.ndarray:
        """Encodes and decodes `[T, H, W, 3]` uint8 RGB frames via in-memory PyAV `mpeg4` (MP4V)."""
        if not HAS_PYAV:
            return self._roundtrip_jpeg(frames_u8, quality=70)

        t_len, h, w, _ = frames_u8.shape
        # yuv420p requires even width and height
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            work = np.pad(frames_u8, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        else:
            work = frames_u8
        eh, ew = work.shape[1], work.shape[2]

        buf = io.BytesIO()
        container = av.open(buf, mode="w", format="mp4")
        stream = container.add_stream("mpeg4", rate=self.fps)
        stream.width = ew
        stream.height = eh
        stream.pix_fmt = "yuv420p"
        stream.bit_rate = max(64_000, int(bitrate))

        for i in range(t_len):
            vframe = av.VideoFrame.from_ndarray(work[i], format="rgb24")
            for packet in stream.encode(vframe):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()

        buf.seek(0)
        dec_container = av.open(buf, mode="r", format="mp4")
        decoded: List[np.ndarray] = []
        for frame in dec_container.decode(video=0):
            decoded.append(frame.to_ndarray(format="rgb24")[:h, :w, :])
        dec_container.close()

        if len(decoded) == 0:
            return frames_u8
        while len(decoded) < t_len:
            decoded.append(decoded[-1].copy())
        return np.stack(decoded[:t_len], axis=0)

    def _roundtrip_jpeg(self, frames_u8: np.ndarray, quality: int) -> np.ndarray:
        """Encodes and decodes `[T, H, W, 3]` uint8 RGB frames via OpenCV JPEG codec."""
        if not HAS_CV2:
            # Deterministic quantization fallback when neither PyAV nor OpenCV is present
            step = max(1, int(round((100 - quality) / 10.0)))
            return ((frames_u8.astype(np.int32) // step) * step).clip(0, 255).astype(np.uint8)

        q = int(max(5, min(100, quality)))
        params = [int(cv2.IMWRITE_JPEG_QUALITY), q]
        decoded: List[np.ndarray] = []
        for i in range(frames_u8.shape[0]):
            bgr = frames_u8[i, :, :, ::-1]
            ok, encoded = cv2.imencode(".jpg", bgr, params)
            if ok:
                dec_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if dec_bgr is not None:
                    decoded.append(dec_bgr[:, :, ::-1].copy())
                    continue
            decoded.append(frames_u8[i].copy())
        return np.stack(decoded, axis=0)

    def apply_to_clip(
        self,
        clip: torch.Tensor,
        codec: Optional[Literal["mp4v", "jpeg"]] = None,
        input_range: Optional[InputRangeType] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Applies codec roundtrip unconditionally to a single `[T, 3, H, W]` clip."""
        eff_range = input_range or self.input_range
        if eff_range == "auto":
            eff_range = MultiViewVideoSlicer.infer_input_range(clip)

        chosen = codec
        if chosen is None:
            if self.codec == "random":
                u = float(torch.rand(1, generator=generator).item())
                chosen = "mp4v" if (u < 0.5 and HAS_PYAV) else "jpeg"
            else:
                chosen = self.codec

        u8 = self._to_uint8_hwc(clip, eff_range)
        if chosen == "mp4v":
            lo, hi = self.mp4v_bitrate_range
            br = lo if hi <= lo else int(torch.randint(lo, hi + 1, (1,), generator=generator).item())
            aug_u8 = self._roundtrip_mp4v(u8, bitrate=br)
        else:
            lo, hi = self.jpeg_quality_range
            q = lo if hi <= lo else int(torch.randint(lo, hi + 1, (1,), generator=generator).item())
            aug_u8 = self._roundtrip_jpeg(u8, quality=q)

        return self._from_uint8_hwc(aug_u8, eff_range, dtype=clip.dtype, device=clip.device)

    def forward(
        self,
        video: torch.Tensor,
        input_range: Optional[InputRangeType] = None,
        generator: Optional[torch.Generator] = None,
        force: bool = False,
    ) -> torch.Tensor:
        """
        Applies MP4V / JPEG codec augmentation with probability `self.p` in train mode
        (or unconditionally when `force=True`).
        Supports `[B, N_cam, T, 3, H, W]`, `[N_cam, T, 3, H, W]`, `[T, 3, H, W]`, `[3, H, W]`.
        """
        if not self.training and not force:
            return video
        if not force and self.p < 1.0:
            if float(torch.rand(1, generator=generator).item()) > self.p:
                return video

        orig_dim = video.dim()
        if orig_dim == 3:
            v6 = video.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        elif orig_dim == 4:
            v6 = video.unsqueeze(0).unsqueeze(0)
        elif orig_dim == 5:
            v6 = video.unsqueeze(0)
        elif orig_dim == 6:
            v6 = video
        else:
            raise ValueError(f"Expected 3D/4D/5D/6D video tensor, got shape {video.shape}")

        eff_range = input_range or self.input_range
        if eff_range == "auto":
            eff_range = MultiViewVideoSlicer.infer_input_range(v6)

        b, n_cam = v6.shape[0], v6.shape[1]
        out_batches: List[torch.Tensor] = []
        for bi in range(b):
            cam_outs = [
                self.apply_to_clip(v6[bi, ci], input_range=eff_range, generator=generator)
                for ci in range(n_cam)
            ]
            out_batches.append(torch.stack(cam_outs, dim=0))
        out = torch.stack(out_batches, dim=0)

        if orig_dim == 3:
            return out[0, 0, 0]
        if orig_dim == 4:
            return out[0, 0]
        if orig_dim == 5:
            return out[0]
        return out


class GR00T2VideoAugmentationPipeline(nn.Module):
    """
    Combines Whitepaper App. K.4.3 training video augmentations:
      1. Random spatial crop retaining 95% of each dimension + bilinear resize to 224x320.
      2. MP4V / JPEG codec augmentation.
    """

    def __init__(
        self,
        crop_fraction: float = 0.95,
        target_height: int = 224,
        target_width: int = 320,
        codec: Literal["mp4v", "jpeg", "random"] = "mp4v",
        codec_prob: float = 0.5,
        input_range: InputRangeType = "signed",
    ) -> None:
        super().__init__()
        self.spatial_crop = SpatialCropResizeAugmentation(
            crop_fraction=crop_fraction,
            target_height=target_height,
            target_width=target_width,
        )
        self.codec_aug = CodecAugmentation(
            codec=codec,
            p=codec_prob,
            input_range=input_range,
        )

    def forward(
        self,
        video: torch.Tensor,
        input_range: Optional[InputRangeType] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        out = self.spatial_crop(video, generator=generator)
        out = self.codec_aug(out, input_range=input_range, generator=generator)
        return out


class MultiViewVideoSlicer(nn.Module):
    """
    Slices multi-view video streams into 0.8s history @ 5 fps (T_hist = 5 frames per camera)
    and future video targets (T_future = 16 frames per camera) at 224 x 320 RGB,
    normalized to [-1.0, 1.0].

    Fixes range-guessing double-normalization via explicit `input_range` and resolves
    `"auto"` scale ONCE across the joint video before slicing history & future.
    Optionally applies App. K.4.3 training augmentations (95% crop+resize, MP4V/JPEG codec).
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
        input_range: InputRangeType = "auto",
        enable_train_augmentations: bool = False,
        crop_fraction: float = 0.95,
        codec_aug_type: Literal["mp4v", "jpeg", "random"] = "mp4v",
        codec_aug_prob: float = 0.5,
    ) -> None:
        super().__init__()
        self.t_hist = t_hist
        self.t_future = t_future
        self.hist_duration_sec = hist_duration_sec
        self.hist_fps = hist_fps
        self.future_fps = future_fps
        self.target_height = target_height
        self.target_width = target_width
        self.input_range: InputRangeType = input_range
        self.enable_train_augmentations = bool(enable_train_augmentations)
        self.train_augmentation: Optional[GR00T2VideoAugmentationPipeline] = (
            GR00T2VideoAugmentationPipeline(
                crop_fraction=crop_fraction,
                target_height=target_height,
                target_width=target_width,
                codec=codec_aug_type,
                codec_prob=codec_aug_prob,
                input_range="signed",
            )
            if enable_train_augmentations
            else None
        )

    @staticmethod
    def infer_input_range(frames: torch.Tensor) -> Literal["uint8", "unit", "signed"]:
        """
        Infers the input pixel range once over a full tensor/episode:
          - Integer / uint8 tensors -> "uint8" ([0, 255])
          - Float with max > 1.05 -> "uint8" ([0, 255])
          - Float with min < -0.01 -> "signed" ([-1, 1])
          - Otherwise -> "unit" ([0, 1])
        """
        if frames.dtype == torch.uint8 or not frames.is_floating_point():
            return "uint8"
        if frames.numel() == 0:
            return "unit"
        f_min = float(frames.min().item())
        f_max = float(frames.max().item())
        if f_max > 1.05:
            return "uint8"
        if f_min < -0.01:
            return "signed"
        return "unit"

    @classmethod
    def normalize_to_minus_one_one(
        cls,
        frames: torch.Tensor,
        input_range: InputRangeType = "auto",
    ) -> torch.Tensor:
        """
        Normalizes input RGB tensor to [-1.0, 1.0].

        Args:
            frames: Input RGB tensor.
            input_range: Explicit range specification:
              - `"uint8"`: input is in [0, 255] (uint8 or float).
              - `"unit"`: input is float in [0.0, 1.0].
              - `"signed"`: input is already float in [-1.0, 1.0] (never double-normalizes!).
              - `"auto"`: infer once from dtype & min/max values.
        """
        if input_range not in ("auto", "uint8", "unit", "signed"):
            raise ValueError(
                f"Unsupported input_range '{input_range}'. Expected one of 'auto', 'uint8', 'unit', 'signed'."
            )
        resolved = cls.infer_input_range(frames) if input_range == "auto" else input_range
        frames_f = frames.float()
        if resolved == "uint8":
            return torch.clamp((frames_f / 127.5) - 1.0, -1.0, 1.0)
        if resolved == "unit":
            return torch.clamp(frames_f * 2.0 - 1.0, -1.0, 1.0)
        # "signed": already in [-1.0, 1.0]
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
        input_range: Optional[InputRangeType] = None,
        apply_augmentations: Optional[bool] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Extracts history and future multi-view video tensors.

        Resolves input scale ONCE over the joint input episode before slicing history & future
        so both halves share the exact same affine normalization.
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

        # Resolve input range ONCE over the full joint episode!
        eff_range_req = input_range if input_range is not None else self.input_range
        resolved_range: Literal["uint8", "unit", "signed"] = (
            self.infer_input_range(video) if eff_range_req == "auto" else eff_range_req
        )

        total_frames = video.shape[2]
        hist_idx, fut_idx = self.compute_frame_indices(
            t0_idx=t0_idx,
            total_frames=total_frames,
            source_fps=source_fps,
            device=video.device,
        )

        hist_raw = video.index_select(dim=2, index=hist_idx)
        hist_norm = self.normalize_to_minus_one_one(hist_raw, input_range=resolved_range)

        if self.t_future > 0:
            fut_raw = video.index_select(dim=2, index=fut_idx)
            fut_norm = self.normalize_to_minus_one_one(fut_raw, input_range=resolved_range)
            joint_norm = torch.cat([hist_norm, fut_norm], dim=2)
        else:
            joint_norm = hist_norm

        use_aug = (
            (self.enable_train_augmentations and self.training)
            if apply_augmentations is None
            else bool(apply_augmentations)
        )
        if use_aug:
            aug_pipe = self.train_augmentation or GR00T2VideoAugmentationPipeline(
                target_height=self.target_height,
                target_width=self.target_width,
                input_range="signed",
            )
            aug_pipe.train(self.training)
            # Apply spatial crop & codec jointly across [hist, fut] so temporal alignment is preserved
            combined = aug_pipe(joint_norm, input_range="signed", generator=generator)
        else:
            combined = self._resize_video_tensor(joint_norm)

        hist_out = combined[:, :, : self.t_hist]
        if self.t_future > 0:
            fut_out = combined[:, :, self.t_hist :]
        else:
            b, n_cam = hist_out.shape[:2]
            fut_out = torch.empty(
                (b, n_cam, 0, 3, self.target_height, self.target_width),
                dtype=hist_out.dtype,
                device=hist_out.device,
            )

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
        input_range: Optional[InputRangeType] = None,
        apply_augmentations: Optional[bool] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (video_hist, video_future) of shapes:
        - video_hist: [B, N_cam, T_hist, 3, 224, 320] in [-1.0, 1.0]
        - video_future: [B, N_cam, T_future, 3, 224, 320] in [-1.0, 1.0]
        """
        out = self.slice_history_and_future(
            video=video,
            t0_idx=t0_idx,
            source_fps=source_fps,
            input_range=input_range,
            apply_augmentations=apply_augmentations,
            generator=generator,
        )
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
        "WUJI": "head",
        "G1": "head",
        "UNITREE_G1": "head",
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
          - "zero_one" / "unit": [0.0, 1.0]
          - "minus_one_one" / "signed": [-1.0, 1.0]
        """
        arm_clean = arm.strip().lower()
        if arm_clean.startswith("l"):
            rgb_255 = torch.tensor(self.LEFT_ARM_RGB_UINT8, dtype=torch.float32, device=device)
        elif arm_clean.startswith("r"):
            rgb_255 = torch.tensor(self.RIGHT_ARM_RGB_UINT8, dtype=torch.float32, device=device)
        else:
            raise ValueError(f"Unsupported arm '{arm}'. Expected 'left' or 'right'.")

        if value_range in ("255", "uint8"):
            return rgb_255.to(dtype=dtype)
        elif value_range in ("zero_one", "unit"):
            return (rgb_255 / 255.0).to(dtype=dtype)
        else:
            return ((rgb_255 / 127.5) - 1.0).to(dtype=dtype)

    @staticmethod
    def _infer_value_range(frame: torch.Tensor) -> str:
        inferred = MultiViewVideoSlicer.infer_input_range(frame)
        if inferred == "uint8":
            return "255"
        if inferred == "signed":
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
        - action_type == "grasp" (or "pick"/"disc"): filled disc (•) of radius `self.disc_radius`
        - action_type == "release" (or "place"/"cross"): plus-shaped cross (+) of half-size `self.cross_half_size`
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

        if act in ("grasp", "pick", "disc"):
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= (self.disc_radius ** 2)
        elif act in ("release", "place", "cross"):
            horiz = (torch.abs(yy - cy) < self.cross_thickness) & (
                torch.abs(xx - cx) <= self.cross_half_size
            )
            vert = (torch.abs(xx - cx) < self.cross_thickness) & (
                torch.abs(yy - cy) <= self.cross_half_size
            )
            mask = horiz | vert
        else:
            raise ValueError(
                f"Unsupported action_type '{action_type}'. Expected 'grasp' or 'release'."
            )

        out = torch.where(mask.unsqueeze(0), color.expand_as(out), out)
        return out

    def draw_marker(
        self,
        image: Union[torch.Tensor, np.ndarray],
        uv: Tuple[float, float],
        arm: str = "left",
        action_type: str = "grasp",
        value_range: Optional[str] = None,
    ) -> Union[torch.Tensor, np.ndarray]:
        """
        Convenience API compatible with Agentic MCP / Visual Steering callers.
        Accepts either `[H, W, 3]` or `[3, H, W]` numpy array or torch Tensor and returns
        the overlaid frame in the exact same type and layout.
        """
        is_numpy = isinstance(image, np.ndarray)
        t = torch.from_numpy(np.ascontiguousarray(image)) if is_numpy else image
        if t.dim() != 3:
            raise ValueError(f"Expected 3D image tensor/array, got shape {tuple(t.shape)}")
        is_hwc = t.shape[0] != 3 and t.shape[-1] == 3
        chw = t.permute(2, 0, 1).contiguous() if is_hwc else t
        rendered = self.render_marker_on_frame(
            chw,
            u=float(uv[0]),
            v=float(uv[1]),
            action_type=action_type,
            arm=arm,
            value_range=value_range,
        )
        out_t = rendered.permute(1, 2, 0).contiguous() if is_hwc else rendered
        return out_t.cpu().numpy() if is_numpy else out_t

    def forward(
        self,
        video_hist: torch.Tensor,
        markers: Union[Sequence[SteeringMarker], Sequence[Sequence[SteeringMarker]]],
        camera_names: Optional[Sequence[str]] = None,
        embodiment: str = "YAM",
        t0_frame_idx: int = -1,
        value_range: Optional[str] = None,
    ) -> torch.Tensor:
        """
        Overlays visual steering markers onto current frame t_0 (default last history frame -1)
        of the designated scene camera ("top" for YAM, "head" for Dexter).
        """
        if video_hist.dim() == 3:
            v_range = value_range or self._infer_value_range(video_hist)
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
        v_range = value_range or self._infer_value_range(out)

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
    - Automatically detects grasp/release transition timestamps from fingertip contact forces
      (||f_t|| > 0.1N, Dexter) or gripper width trajectories (w_t, YAM).
    - When force sensing is explicitly active (`contact_forces` is provided), zero-contact
      episodes do NOT erroneously fall back to gripper width heuristics.
    - Projects the 3D end-effector position into 2D camera pixel coordinates (u, v) via K and
      T_cam_base, strictly filtering out-of-FOV markers outside [0, W-1] x [0, H-1] (never clamping!).
    """

    def __init__(
        self,
        contact_force_threshold_n: Union[float, Dict[str, float]] = 0.1,
        gripper_close_threshold: Union[float, Dict[str, float]] = 0.04,
        gripper_delta_threshold: float = 0.015,
        overlay: Optional[VisualGuidanceOverlay] = None,
    ) -> None:
        super().__init__()
        self.contact_force_threshold_n = contact_force_threshold_n
        self.gripper_close_threshold = gripper_close_threshold
        self.gripper_delta_threshold = float(gripper_delta_threshold)
        self.overlay = overlay or VisualGuidanceOverlay()

    @staticmethod
    def _normalize_arm(arm: str) -> str:
        arm_clean = str(arm).strip().lower()
        if arm_clean in ("left", "l"):
            return "left"
        if arm_clean in ("right", "r"):
            return "right"
        raise ValueError(f"Unsupported arm '{arm}'. Expected 'left' or 'right'.")

    def _get_arm_threshold(
        self,
        threshold: Union[float, Dict[str, float]],
        arm: str,
        default: float,
    ) -> float:
        if isinstance(threshold, dict):
            return float(threshold.get(arm, default))
        return float(threshold)

    def detect_transitions_for_arm(
        self,
        arm: str,
        gripper_widths: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
        contact_forces: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
        allow_gripper_fallback: bool = False,
    ) -> List[Tuple[int, str]]:
        """
        Detects (step_index, action_type) where action_type in {"grasp", "release"} for `arm`.

        - Validates `arm` in {"left", "right"} and indexes dict or bimanual inputs for `arm`.
        - When `contact_forces` is supplied for `arm`, force sensing is active: detects rising edges
          crossing `contact_force_threshold_n` (0.1N) as "grasp" and falling edges as "release".
          Does NOT fall back to `gripper_widths` on zero-contact episodes unless
          `allow_gripper_fallback=True`.
        - When `contact_forces` is None, uses `gripper_widths` transitions.
        """
        arm_key = self._normalize_arm(arm)
        arm_idx = 0 if arm_key == "left" else 1

        # Extract arm-specific tensors if dict or bimanual [T, 2, ...] provided
        f_tensor: Optional[torch.Tensor] = (
            contact_forces.get(arm_key) if isinstance(contact_forces, dict) else contact_forces
        )
        w_tensor: Optional[torch.Tensor] = (
            gripper_widths.get(arm_key) if isinstance(gripper_widths, dict) else gripper_widths
        )

        if f_tensor is not None and f_tensor.dim() == 3 and f_tensor.shape[1] == 2:
            f_tensor = f_tensor[:, arm_idx, :]
        if w_tensor is not None and w_tensor.dim() == 2 and w_tensor.shape[1] == 2:
            w_tensor = w_tensor[:, arm_idx]

        transitions: List[Tuple[int, str]] = []
        force_sensing_active = f_tensor is not None and f_tensor.numel() > 0

        if force_sensing_active:
            assert f_tensor is not None
            force_thresh = self._get_arm_threshold(self.contact_force_threshold_n, arm_key, 0.1)
            if f_tensor.dim() >= 2:
                force_mag = torch.linalg.norm(f_tensor.float(), dim=-1)
            else:
                force_mag = torch.abs(f_tensor.float())

            is_contact = force_mag > force_thresh
            for t in range(1, int(is_contact.shape[0])):
                prev_c = bool(is_contact[t - 1].item())
                curr_c = bool(is_contact[t].item())
                if not prev_c and curr_c:
                    transitions.append((t, "grasp"))
                elif prev_c and not curr_c:
                    transitions.append((t, "release"))

            if not allow_gripper_fallback:
                return transitions

        if not transitions and w_tensor is not None and w_tensor.numel() > 1:
            w = w_tensor.float().flatten()
            close_thresh = self._get_arm_threshold(self.gripper_close_threshold, arm_key, 0.04)
            w_min = float(w.min().item())
            w_max = float(w.max().item())
            if (w_max - w_min) > self.gripper_delta_threshold:
                mid_thresh = 0.5 * (w_min + w_max)
            else:
                mid_thresh = close_thresh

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
        t0_idx: Optional[int] = None,
    ) -> List[SteeringMarker]:
        """
        Detects grasp/release transitions for left and right arms, projects 3D EE poses at
        those transitions into 2D camera coordinates (u, v), and returns in-FOV SteeringMarkers.

        Strictly filters out points behind the camera (`z_cam <= 0`) OR outside the image
        frustum `[0, W-1] x [0, H-1]` — never clamps out-of-FOV markers onto borders!

        If `t0_idx` is supplied, applies whitepaper App. G.2 active-step pairing:
          - If next event at/after `t0_idx` is grasp: emit that grasp + its following release.
          - If arm already holds object (next event is release): emit preceding grasp + next release.
        """
        h, w = int(image_size[0]), int(image_size[1])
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
            if t0_idx is not None and transitions:
                selected: List[Tuple[int, str]] = []
                next_idx = next((i for i, (ts, _) in enumerate(transitions) if ts >= t0_idx), None)
                if next_idx is not None:
                    ts_next, act_next = transitions[next_idx]
                    if act_next == "grasp":
                        selected.append((ts_next, "grasp"))
                        for ts_f, act_f in transitions[next_idx + 1 :]:
                            if act_f == "release":
                                selected.append((ts_f, "release"))
                                break
                    else:  # already holding -> preceding grasp + next release
                        for ts_p, act_p in reversed(transitions[:next_idx]):
                            if act_p == "grasp":
                                selected.append((ts_p, "grasp"))
                                break
                        selected.append((ts_next, "release"))
                transitions = selected

            for step_idx, act_type in transitions:
                step_clamped = min(max(step_idx, 0), int(poses.shape[0]) - 1)
                pose_t = poses[step_clamped]
                u, v, z_cam = self.project_3d_to_2d(pose_t, K=K, T_cam_base=T_cam_base)
                # Strict frustum filter: must be in front of camera AND strictly inside [0, W-1] x [0, H-1]
                if z_cam > 0.0 and (0.0 <= u <= float(w - 1)) and (0.0 <= v <= float(h - 1)):
                    markers.append(
                        SteeringMarker(
                            u=u,
                            v=v,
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
        t0_idx: Optional[int] = None,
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
            t0_idx=t0_idx,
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

    Authoritative SINGLE source of training-time RTC prefix noise (sigma = 0.1):
      - Given an action chunk `a_{t:t+H}` and committed prefix length `d`
        (e.g., `d=4` for 160ms or `d=8` for 320ms delay at 25 Hz), extracts `a_committed = a_{t:t+d}`.
      - During training/fine-tuning (5k steps), injects Gaussian noise `sigma = 0.1`:
            `a_committed_noisy = a_committed + sigma_eff * randn_like(a_committed)`
        where `sigma_eff = noise_std * anneal_factor(step)` when `enable_annealing=True`
        (or constant `noise_std` when `enable_annealing=False`, matching App. I.2).
      - During inference (`eval()` or `inject_noise=False`), returns clean `a_committed`.
      - Provides `build_action_loss_mask` zeroing committed prefix `[:, :d]` so flow-matching
        loss is computed strictly over newly predicted actions `[:, d:]`.
    """

    def __init__(
        self,
        default_prefix_len: int = 4,
        noise_std: float = 0.1,
        anneal_steps: int = 5000,
        enable_annealing: bool = False,
        anneal_mode: Literal["noise_std", "probability", "both"] = "noise_std",
        min_anneal_factor: float = 0.0,
    ) -> None:
        super().__init__()
        self.default_prefix_len = int(default_prefix_len)
        self.noise_std = float(noise_std)
        self.anneal_steps = max(1, int(anneal_steps))
        self.enable_annealing = bool(enable_annealing)
        self.anneal_mode = anneal_mode
        self.min_anneal_factor = float(max(0.0, min(1.0, min_anneal_factor)))

    def compute_anneal_factor(self, step: Optional[int] = None) -> float:
        """
        Returns the RTC schedule factor in `[min_anneal_factor, 1.0]`.
        When `enable_annealing=False` or `step is None`, returns `1.0`.
        """
        if not self.enable_annealing or step is None:
            return 1.0
        frac = min(1.0, max(0.0, float(int(step) + 1) / float(self.anneal_steps)))
        return self.min_anneal_factor + (1.0 - self.min_anneal_factor) * frac

    def compute_effective_noise_std(self, step: Optional[int] = None) -> float:
        factor = self.compute_anneal_factor(step)
        if self.enable_annealing and self.anneal_mode in ("noise_std", "both"):
            return self.noise_std * factor
        return self.noise_std

    def should_apply_prefix(
        self,
        step: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> bool:
        """Stochastic prefix conditioning gate when `anneal_mode in ('probability', 'both')`."""
        if not self.enable_annealing or self.anneal_mode == "noise_std" or step is None:
            return True
        prob = self.compute_anneal_factor(step)
        if prob >= 1.0:
            return True
        if prob <= 0.0:
            return False
        return float(torch.rand(1, generator=generator).item()) < prob

    @staticmethod
    def build_action_loss_mask(
        action_shape: Tuple[int, ...],
        prefix_len: int,
        base_mask: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """
        Builds a float action loss mask of shape `action_shape` (`[B, H, D_a]` or `[B, H]`)
        with `0.0` on committed prefix indices `[:, :d]` and `1.0` on free indices `[:, d:]`,
        intersected elementwise with `base_mask` if provided.
        """
        if base_mask is not None:
            mask = base_mask.to(device=device, dtype=dtype).clone()
        else:
            mask = torch.ones(action_shape, device=device, dtype=dtype)
        d = max(0, min(int(prefix_len), int(mask.shape[1]) if mask.dim() >= 2 else int(mask.shape[0])))
        if d > 0:
            if mask.dim() >= 2:
                mask[:, :d] = 0.0
            else:
                mask[:d] = 0.0
        return mask

    def extract_committed_prefix(
        self,
        action_chunk: torch.Tensor,
        prefix_len: Optional[int] = None,
        inject_noise: Optional[bool] = None,
        step: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extracts the committed prefix `a_{t:t+d}` from `action_chunk` (`[B, H, D_a]` or `[H, D_a]`),
        injecting Gaussian noise (`sigma_eff`) during training and passing clean `a_committed`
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
        eff_std = self.compute_effective_noise_std(step=step) if use_noise else 0.0

        if use_noise and d > 0 and eff_std > 0.0:
            if generator is not None:
                noise = torch.randn(
                    a_committed.shape,
                    dtype=a_committed.dtype,
                    device=a_committed.device,
                    generator=generator,
                )
            else:
                noise = torch.randn_like(a_committed)
            a_committed = a_committed + eff_std * noise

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
        step: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Returns `a_committed` (`[B, d, D_a]` or `[d, D_a]`), noisy in train mode and clean in eval mode."""
        a_committed, _ = self.extract_committed_prefix(
            action_chunk=action_chunk,
            prefix_len=prefix_len,
            inject_noise=inject_noise,
            step=step,
            generator=generator,
        )
        return a_committed
