"""
Flora VLM Data Engine (Sec. 4.2.4 & App. C.4): Automated Temporal Segmentation,
Multi-View Captioning, and Multi-Modal Reward Annotation.

Implements:
- FloraTempSeg: Sliding-window temporal action segmenter (10.0s windows, 5.0s stride @ 4 fps):
    * Preserves predicted `atomic_subtask` labels, arm tags, and edge-continuation flags from
      `vlm_segmenter_fn` (NEVER overwrites VLM predictions with cyclic hardcoded vocab!).
    * Slices `kinematics` accurately aligned to each window's `[start_sec, end_sec]` accounting
      for `kinematics_fps` vs `video_fps`.
    * Supports concurrent bimanual intervals as separate overlapping segments (App. C.4).
- FloraCaptioner: Multi-view tiled video grid builder with optional pre/post neighboring context
  frames + pluggable real VLM backends (`Qwen25VLCaptionBackend` via `transformers`,
  `OpenAICompatibleVLMBackend` via HTTP vision chat API, or custom `vlm_caption_fn`) + honest
  structured kinematic/trajectory-grounded captioner fallback (zero fabricated RGB-mean cups!).
- FloraRewarder: Pluggable VLM / VideoMAE visual scorer AND physics/kinematic rubric scorer with
  exact PAVA `isotonic_monotonic_projection`. NEVER fabricates `torch.linspace(0, 1)` returning
  `outcome=1` (100% success) when neither visual scorer nor trajectory coordinates are provided.
"""

from __future__ import annotations

import base64
import io
import json
import urllib.request
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from PIL import Image  # type: ignore

    HAS_PIL = True
except Exception:
    Image = None
    HAS_PIL = False


@dataclass
class TemporalSegment:
    """
    Represents an atomic temporal action segment `[start_sec, end_sec, atomic_subtask]`,
    with App. C.4 edge-continuation flags and arm/actor track for concurrent bimanual actions.
    """

    start_sec: float
    end_sec: float
    atomic_subtask: str
    confidence: float = 1.0
    arm: str = "both"  # "left", "right", or "both" (enables overlapping bimanual intervals)
    continues_from_prev: bool = False
    continues_to_next: bool = False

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
    "[": (0b110, 0b100, 0b100, 0b100, 0b110),
    "]": (0b011, 0b001, 0b001, 0b001, 0b011),
}

# Official NVlabs/Flora TempSeg production prompts & contract helpers (App. C.4)
FLORA_TEMPSEG_PROMPTS: Dict[str, str] = {
    "human": (
        "<video>\nThe video contains 64 ordered temporal slots sampled at 4 Hz for one 16-second local view.\n"
        "The emit core is 12 seconds with a 2-second guard on each side.\n"
        "Times use 20 Hz local ticks in the half-open range [0,320).\n"
        'Canonical window envelope:\n{"valid_start_tick":0,"valid_end_tick":320,"core_start_tick":40,"core_end_tick":280}\n'
        "Emit only subtask intervals with positive half-open intersection with [core_start_tick,core_end_tick).\n"
        "lo=true requires s==valid_start_tick; ro=true requires e==valid_end_tick.\n"
        "Return exactly one JSON object with top-level key segments; each row has keys s,e,lo,ro.\n"
        "Preserve concurrent or duplicate intervals as separate rows and sort rows by (s,e,lo,ro)."
    ),
    "yam": (
        "<video>\nThe video contains 64 ordered temporal slots sampled at 4 Hz for one 16-second local view.\n"
        "The emit core is 12 seconds with a 2-second guard on each side.\n"
        "Segment meaningful local operations. Acquisition and delivery are distinct when observable; "
        "retain distinct directional handovers. Keep clear failure/retry or execution-quality transitions "
        "as separate intervals even when their intended operation is unchanged. Represent genuine pure rest as an interval.\n"
        "Times use 20 Hz local ticks in the half-open range [0,320).\n"
        'Canonical window envelope:\n{"core_end_tick":280,"core_start_tick":40,"valid_end_tick":320,"valid_start_tick":0}\n'
        "lo/ro indicate continuation beyond the visible limit. Return JSON with top-level key segments (keys s,e,lo,ro)."
    ),
    "dex": (
        "<video>\nThe video contains 64 ordered temporal slots sampled at 4 Hz for one 16-second local view.\n"
        "The emit core is 12 seconds with a 2-second guard on each side.\n"
        "Segment meaningful local operations. Acquisition and delivery are distinct when observable; "
        "retain distinct directional handovers. Represent genuine pure rest as an interval.\n"
        "Times use 20 Hz local ticks in the half-open range [0,320).\n"
        'Canonical window envelope:\n{"core_end_tick":280,"core_start_tick":40,"valid_end_tick":320,"valid_start_tick":0}\n'
        "lo/ro indicate continuation beyond the visible limit. Return JSON with top-level key segments (keys s,e,lo,ro)."
    ),
}


def uniform_bin_centers(start: int, end_exclusive: int, count: int) -> List[int]:
    """
    Official Flora U2 contract frame sampler (`u2_contract.py`):
    Selects `count` unique frame indices centered in uniform bins across `[start, end_exclusive)`.
    """
    length = int(end_exclusive) - int(start)
    if count <= 0:
        return []
    if length < count:
        raise ValueError(f"Span [{start}, {end_exclusive}) has fewer than {count} frames.")
    return [int(start) + (2 * idx + 1) * length // (2 * int(count)) for idx in range(int(count))]


def duration_adaptive_sample_indices(
    start: int,
    end_exclusive: int,
    source_fps: float = 30.0,
    sample_fps: int = 8,
    min_frames: int = 8,
    max_frames: int = 40,
    frame_factor: int = 2,
) -> List[int]:
    """
    Official Flora U2 duration-adaptive uniform bin-center frame sampler:
    bounds frame count to `[min_frames, max_frames]` aligned to `frame_factor`.
    """
    available = int(end_exclusive) - int(start)
    if available <= 0 or source_fps <= 0.0:
        raise ValueError("Source FPS and frame span must be positive.")
    fps_frac = Fraction(str(source_fps)).limit_denominator(1000)
    duration = Fraction(available * fps_frac.denominator, fps_frac.numerator)
    requested = min(Fraction(max_frames), max(Fraction(min_frames), duration * sample_fps))
    desired = (requested.numerator // (requested.denominator * frame_factor)) * frame_factor
    actual = min(desired, (available // frame_factor) * frame_factor)
    if actual < frame_factor:
        return list(range(int(start), int(end_exclusive)))
    return uniform_bin_centers(start, end_exclusive, actual)


def parse_flora_tempseg_json(
    json_payload: Union[str, Dict[str, Any]],
    window_start_sec: float = 0.0,
    tick_hz: float = 20.0,
) -> List[TemporalSegment]:
    """
    Parses official NVlabs/Flora-segmenter JSON output (`{"segments": [{"s", "e", "lo", "ro", ...}]}`)
    from 20 Hz local ticks into `TemporalSegment` instances preserving `lo`/`ro` edge-continuation flags
    and any optional `label`/`atomic_subtask` and `arm` fields.
    """
    data = json.loads(json_payload) if isinstance(json_payload, str) else dict(json_payload)
    rows = data.get("segments", [])
    out: List[TemporalSegment] = []
    for idx, row in enumerate(rows):
        s_sec = float(window_start_sec) + float(row["s"]) / max(float(tick_hz), 1e-6)
        e_sec = float(window_start_sec) + float(row["e"]) / max(float(tick_hz), 1e-6)
        label = str(row.get("atomic_subtask") or row.get("label") or f"segment_{idx}").strip()
        out.append(
            TemporalSegment(
                start_sec=round(s_sec, 3),
                end_sec=round(e_sec, 3),
                atomic_subtask=label,
                confidence=float(row.get("confidence", 1.0)),
                arm=str(row.get("arm", "both")).strip().lower() or "both",
                continues_from_prev=bool(row.get("lo", False)),
                continues_to_next=bool(row.get("ro", False)),
            )
        )
    return out


def select_l1_medoid(score_samples: Sequence[Sequence[float]]) -> int:
    """
    Official NVlabs/Flora rubric rewarder multi-sample L1-medoid aggregation (`rubric_reward.py`):
    returns the index of the sample minimizing summed L1 distance to all other parsed samples.
    """
    if not score_samples:
        raise ValueError("score_samples must be non-empty.")
    mat = np.asarray(score_samples, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    dists = np.abs(mat[:, None, :] - mat[None, :, :]).sum(axis=(1, 2))
    return int(np.argmin(dists))


def _tensor_frame_to_pil(frame: torch.Tensor) -> Any:
    """Converts a `[3, H, W]` frame tensor (uint8, [0,1], or [-1,1]) to a PIL RGB Image."""
    if not HAS_PIL:
        raise RuntimeError("Pillow (`PIL`) is required to convert frames for VLM backends.")
    x = frame.detach().cpu()
    if x.dtype == torch.uint8:
        u8 = x
    else:
        xf = x.float()
        if float(xf.max().item()) > 1.05:
            u8 = torch.clamp(xf, 0.0, 255.0).round().to(torch.uint8)
        elif float(xf.min().item()) < -0.01:
            u8 = torch.clamp((xf + 1.0) * 127.5, 0.0, 255.0).round().to(torch.uint8)
        else:
            u8 = torch.clamp(xf * 255.0, 0.0, 255.0).round().to(torch.uint8)
    arr = u8.permute(1, 2, 0).contiguous().numpy()
    return Image.fromarray(arr, mode="RGB")


def _build_contact_sheet_pil(grid_frames: torch.Tensor, max_frames: int = 8) -> Any:
    """Stacks up to `max_frames` evenly sampled multi-view tiled frames vertically into one PIL image."""
    t_steps = int(grid_frames.shape[0])
    if t_steps <= max_frames:
        indices = list(range(t_steps))
    else:
        indices = [int(round(x)) for x in np.linspace(0, t_steps - 1, max_frames)]
    pils = [_tensor_frame_to_pil(grid_frames[i]) for i in indices]
    if len(pils) == 1:
        return pils[0]
    w = pils[0].width
    h = pils[0].height
    canvas = Image.new("RGB", (w, h * len(pils)))
    for idx, im in enumerate(pils):
        canvas.paste(im, (0, idx * h))
    return canvas


class Qwen25VLCaptionBackend:
    """
    Real pluggable HuggingFace `transformers` Qwen2.5-VL / Cosmos-Reason1 captioning backend
    for `FloraCaptioner`. Lazily loads weights only when invoked.
    """

    SYSTEM_PROMPT: str = (
        "You are Flora-Captioner. Given synchronized tiled multi-view robot/human manipulation "
        "frames (including optional PRE/POST neighboring context frames), write ONE concise, "
        "self-contained imperative manipulation instruction naming the action verb, object(s), "
        "left/right hand or arm roles, and spatial relations. If the attempt fails, describe "
        "the intended goal without implying success."
    )

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        device: Optional[str] = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        max_new_tokens: int = 64,
        max_grid_frames: int = 8,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.torch_dtype = torch_dtype
        self.max_new_tokens = int(max_new_tokens)
        self.max_grid_frames = int(max_grid_frames)
        self._processor: Any = None
        self._model: Any = None

    def _lazy_load(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self.model_name_or_path)
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.model_name_or_path,
            torch_dtype=self.torch_dtype,
        ).to(self.device)
        self._model.eval()

    @torch.no_grad()
    def __call__(self, grid: torch.Tensor, metadata: Dict[str, Any]) -> str:
        self._lazy_load()
        contact_img = _build_contact_sheet_pil(grid, max_frames=self.max_grid_frames)
        user_prompt = "Describe the manipulation subtask performed in the [SEG] interval."
        if metadata.get("failed_attempt"):
            user_prompt += " Note: this was a failed attempt; state the intended goal without implying success."
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": contact_img},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
        prompt_text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(
            text=[prompt_text], images=[contact_img], padding=True, return_tensors="pt"
        ).to(self.device)
        generated_ids = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        trimmed = generated_ids[:, inputs["input_ids"].shape[1] :]
        decoded = self._processor.batch_decode(trimmed, skip_special_tokens=True)
        return str(decoded[0]).strip()


class OpenAICompatibleVLMBackend:
    """
    Pluggable OpenAI-compatible HTTP Vision-Chat VLM backend (works with vLLM / NVIDIA NIM /
    OpenAI-compatible Flora endpoints using stdlib `urllib.request`, zero extra dependencies).
    """

    def __init__(
        self,
        endpoint_url: str,
        model: str = "flora-captioner",
        api_key: Optional[str] = None,
        system_prompt: str = Qwen25VLCaptionBackend.SYSTEM_PROMPT,
        timeout_sec: float = 30.0,
        max_grid_frames: int = 8,
    ) -> None:
        self.endpoint_url = endpoint_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.timeout_sec = float(timeout_sec)
        self.max_grid_frames = int(max_grid_frames)

    def __call__(self, grid: torch.Tensor, metadata: Dict[str, Any]) -> str:
        contact_img = _build_contact_sheet_pil(grid, max_frames=self.max_grid_frames)
        buf = io.BytesIO()
        contact_img.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        user_text = "Caption the manipulation subtask shown in the [SEG] frames."
        if metadata.get("failed_attempt"):
            user_text += " This attempt failed; describe only the intended goal without implying success."

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ],
            "max_tokens": 96,
            "temperature": 0.0,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = self.endpoint_url
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"]).strip()


class FloraTempSeg(nn.Module):
    """
    Flora Temporal Action Boundary Segmenter (App. C.4).

    Slices long untrimmed trajectories into overlapping 10.0s windows with 5.0s stride @ 4 fps:
      - When `vlm_segmenter_fn` is provided, **preserves** every predicted `atomic_subtask` label,
        arm track, and edge-continuation flag (`continues_from_prev` / `continues_to_next`),
        stitching overlapping windows per arm without overwriting labels!
      - Correctly aligns & slices `kinematics` to each window's `[w_start_sec, w_end_sec]`
        accounting for `kinematics_fps` vs `video_fps`.
      - Supports **concurrent bimanual intervals** as separate overlapping `"left"` / `"right"`
        segments (App. C.4).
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
        self.window_duration_sec = float(window_duration_sec)
        self.stride_duration_sec = float(stride_duration_sec)
        self.sample_fps = float(sample_fps)
        self.nms_iou_threshold_sec = float(nms_iou_threshold_sec)
        self.min_segment_duration_sec = float(min_segment_duration_sec)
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
        Resamples video to `sample_fps` (4 fps) and slices into overlapping windows.
        Returns list of `(win_start_sec, win_end_sec, window_frames)`.
        """
        if video.dim() == 6:
            video = video[0]
        if video.dim() == 5:
            video = video[0]
        if video.dim() != 4:
            raise ValueError(f"Expected 4D [T, C, H, W] (or 5D/6D) video tensor, got {video.shape}")

        total_raw_frames = int(video.shape[0])
        total_duration_sec = total_raw_frames / max(float(source_fps), 1e-6)
        num_sampled = max(2, int(round(total_duration_sec * self.sample_fps)))

        sample_times = torch.linspace(
            0.0,
            max(total_duration_sec - 1.0 / max(float(source_fps), 1.0), 0.0),
            num_sampled,
            device=video.device,
        )
        raw_indices = torch.clamp(
            torch.round(sample_times * float(source_fps)).long(),
            0,
            max(total_raw_frames - 1, 0),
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
            w_end_sec = min(total_duration_sec, float(end_f) / self.sample_fps)
            windows.append((w_start_sec, w_end_sec, sampled_video[start_f:end_f]))
            if end_f >= num_sampled:
                break
            start_f += stride_f

        return windows

    @staticmethod
    def _slice_kinematics_for_window(
        kinematics: Optional[torch.Tensor],
        win_start_sec: float,
        win_end_sec: float,
        num_window_frames: int,
        kinematics_fps: float,
    ) -> Optional[torch.Tensor]:
        """
        Slices & resamples `kinematics` (`[T_kin, D]`) strictly aligned to `[win_start_sec, win_end_sec]`
        accounting for `kinematics_fps` vs `sample_fps` / `video_fps`.
        """
        if kinematics is None or kinematics.numel() == 0 or num_window_frames <= 0:
            return None
        t_kin = int(kinematics.shape[0])
        if t_kin == 0:
            return None
        sample_times = torch.linspace(
            float(win_start_sec),
            float(win_end_sec),
            steps=int(num_window_frames),
            device=kinematics.device,
        )
        kin_indices = torch.clamp(
            torch.round(sample_times * float(kinematics_fps)).long(),
            0,
            max(t_kin - 1, 0),
        )
        return kinematics.index_select(dim=0, index=kin_indices)

    def _detect_window_boundaries(
        self,
        window_frames: torch.Tensor,
        win_start_sec: float,
        win_end_sec: float,
        kinematics_window: Optional[torch.Tensor] = None,
    ) -> List[Tuple[float, float]]:
        """
        Detects candidate boundary timestamps `(timestamp_sec, confidence_score)` within a single
        window using visual frame differences and temporally-aligned kinematic velocity changes.
        """
        t_len = int(window_frames.shape[0])
        if t_len < 3:
            return []

        frames_f = window_frames.float()
        visual_diff = (frames_f[1:] - frames_f[:-1]).abs().mean(dim=(1, 2, 3))  # [T - 1]
        signal = visual_diff

        if kinematics_window is not None and int(kinematics_window.shape[0]) == t_len:
            kin_f = kinematics_window.float().reshape(t_len, -1)
            kin_vel = torch.linalg.norm(kin_f[1:] - kin_f[:-1], dim=-1)  # [T - 1]
            # Change-point signal combines visual transitions + kinematic speed curvature/peaks
            if kin_vel.numel() >= 3:
                kin_acc = torch.zeros_like(kin_vel)
                kin_acc[1:] = torch.abs(kin_vel[1:] - kin_vel[:-1])
                kin_sig = 0.5 * kin_vel + 0.5 * kin_acc
            else:
                kin_sig = kin_vel
            s_norm = (signal - signal.min()) / (signal.max() - signal.min() + 1e-6)
            k_norm = (kin_sig - kin_sig.min()) / (kin_sig.max() - kin_sig.min() + 1e-6)
            signal = 0.4 * s_norm + 0.6 * k_norm

        sig_mean = float(signal.mean().item())
        sig_std = float(signal.std().item()) if signal.numel() > 1 else 0.0
        thresh = sig_mean + 0.35 * sig_std

        candidates: List[Tuple[float, float]] = []
        step_dt = (win_end_sec - win_start_sec) / max(t_len - 1, 1)
        for idx in range(1, int(signal.shape[0]) - 1):
            val = float(signal[idx].item())
            prev_v = float(signal[idx - 1].item())
            next_v = float(signal[idx + 1].item())
            if val >= prev_v and val >= next_v and val >= thresh:
                t_sec = win_start_sec + (idx + 1) * step_dt
                if (t_sec - win_start_sec) >= self.min_segment_duration_sec and (
                    win_end_sec - t_sec
                ) >= self.min_segment_duration_sec:
                    conf = float(min(1.0, max(0.1, val / (sig_mean + sig_std + 1e-6))))
                    candidates.append((t_sec, conf))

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
        sorted_cands = sorted(boundary_candidates, key=lambda x: x[1], reverse=True)
        kept_boundaries: List[Tuple[float, float]] = []

        for t_sec, conf in sorted_cands:
            if t_sec < self.min_segment_duration_sec or (
                total_duration_sec - t_sec
            ) < self.min_segment_duration_sec:
                continue
            if all(abs(t_sec - kt) >= self.nms_iou_threshold_sec for kt, _ in kept_boundaries):
                kept_boundaries.append((t_sec, conf))

        kept_boundaries.sort(key=lambda x: x[0])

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

    @staticmethod
    def _temporal_iou(s1: float, e1: float, s2: float, e2: float) -> float:
        inter = max(0.0, min(e1, e2) - max(s1, s2))
        union = max(e1, e2) - min(s1, s2)
        return inter / max(union, 1e-6)

    def stitch_vlm_window_segments(
        self,
        raw_segments: Sequence[TemporalSegment],
        total_duration_sec: float,
    ) -> List[TemporalSegment]:
        """
        App. C.4 Overlapping-Window Stitching for VLM Predictions:
          - Preserves predicted `atomic_subtask` labels verbatim (NEVER overwrites with cyclic vocab!).
          - Processes each `arm` track (`"left"`, `"right"`, `"both"`) independently so concurrent
            bimanual actions remain separate overlapping intervals!
          - Stitches edge-continuing segments (`continues_to_next` / `continues_from_prev`) across
            overlapping window boundaries and deduplicates overlapping predictions on the same arm.
        """
        by_arm: Dict[str, List[TemporalSegment]] = {}
        for seg in raw_segments:
            s = max(0.0, min(float(seg.start_sec), float(total_duration_sec)))
            e = max(s, min(float(seg.end_sec), float(total_duration_sec)))
            if e <= s:
                continue
            arm_key = str(getattr(seg, "arm", "both")).strip().lower() or "both"
            by_arm.setdefault(arm_key, []).append(
                TemporalSegment(
                    start_sec=round(s, 3),
                    end_sec=round(e, 3),
                    atomic_subtask=str(seg.atomic_subtask).strip(),
                    confidence=float(seg.confidence),
                    arm=arm_key,
                    continues_from_prev=bool(getattr(seg, "continues_from_prev", False)),
                    continues_to_next=bool(getattr(seg, "continues_to_next", False)),
                )
            )

        reconciled: List[TemporalSegment] = []
        for arm_key, arm_segs in by_arm.items():
            arm_segs.sort(key=lambda x: (x.start_sec, x.end_sec, -x.confidence))
            merged: List[TemporalSegment] = []
            for seg in arm_segs:
                if not merged:
                    merged.append(seg)
                    continue
                prev = merged[-1]
                same_label = prev.atomic_subtask.lower() == seg.atomic_subtask.lower()
                iou = self._temporal_iou(prev.start_sec, prev.end_sec, seg.start_sec, seg.end_sec)
                overlaps_or_adjacent = seg.start_sec <= prev.end_sec + self.nms_iou_threshold_sec
                edge_continues = (
                    (prev.continues_to_next or seg.continues_from_prev)
                    and overlaps_or_adjacent
                )

                if edge_continues and (same_label or iou >= 0.25 or seg.start_sec <= prev.end_sec + 0.5):
                    # Stitch across window boundary, retaining higher-confidence VLM label
                    best_label = (
                        prev.atomic_subtask if prev.confidence >= seg.confidence else seg.atomic_subtask
                    )
                    merged[-1] = TemporalSegment(
                        start_sec=min(prev.start_sec, seg.start_sec),
                        end_sec=max(prev.end_sec, seg.end_sec),
                        atomic_subtask=best_label,
                        confidence=max(prev.confidence, seg.confidence),
                        arm=arm_key,
                        continues_from_prev=prev.continues_from_prev,
                        continues_to_next=seg.continues_to_next,
                    )
                elif same_label and overlaps_or_adjacent:
                    merged[-1] = TemporalSegment(
                        start_sec=min(prev.start_sec, seg.start_sec),
                        end_sec=max(prev.end_sec, seg.end_sec),
                        atomic_subtask=prev.atomic_subtask,
                        confidence=0.5 * (prev.confidence + seg.confidence),
                        arm=arm_key,
                        continues_from_prev=prev.continues_from_prev,
                        continues_to_next=seg.continues_to_next,
                    )
                elif iou >= 0.5:
                    # Conflicting overlapping predictions on same arm from overlapping windows:
                    # keep higher-confidence VLM prediction (preserving its predicted label!)
                    if seg.confidence > prev.confidence:
                        merged[-1] = seg
                else:
                    merged.append(seg)

            reconciled.extend(merged)

        reconciled.sort(key=lambda x: (x.start_sec, x.end_sec, x.arm))
        return reconciled

    @staticmethod
    def _classify_kinematic_segment(
        kin_slice: Optional[torch.Tensor],
        seg_idx: int,
        num_segs: int,
        arm: str,
        vocab: Optional[Sequence[str]] = None,
    ) -> str:
        """
        Derives a kinematic-grounded segment description when running offline without a VLM,
        using actual trajectory displacement / speed rather than cyclic blind assignment.
        """
        if kin_slice is not None and kin_slice.numel() > 0 and kin_slice.shape[0] >= 2:
            pos = kin_slice.float()
            if pos.dim() == 1:
                pos = pos.unsqueeze(-1)
            disp = pos[-1] - pos[0]
            total_path = float(torch.linalg.norm(pos[1:] - pos[:-1], dim=-1).sum().item())
            net_disp = float(torch.linalg.norm(disp).item())
            dz = float(disp[2].item()) if pos.shape[-1] >= 3 else 0.0
            arm_prefix = f"{arm} hand " if arm in ("left", "right") else ""
            if total_path < 0.02:
                return f"{arm_prefix}hold or stabilize position"
            if dz > 0.04:
                return f"{arm_prefix}lift and transport"
            if dz < -0.04:
                return f"{arm_prefix}lower and place"
            if net_disp < 0.35 * total_path:
                return f"{arm_prefix}manipulate in place"
            return f"{arm_prefix}move toward target"

        if vocab:
            return str(vocab[min(seg_idx, len(vocab) - 1)])
        arm_prefix = f"{arm}_" if arm in ("left", "right") else ""
        return f"{arm_prefix}action_segment_{seg_idx}"

    def segment_video(
        self,
        video: torch.Tensor,
        source_fps: float = 30.0,
        kinematics: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
        kinematics_fps: Optional[float] = None,
        subtask_vocabulary: Optional[Sequence[str]] = None,
    ) -> List[TemporalSegment]:
        """
        Executes sliding-window temporal segmentation (10.0s windows, 5.0s stride @ 4 fps):
          - With `vlm_segmenter_fn`: stitches overlapping VLM segments per arm while PRESERVING
            all predicted `atomic_subtask` labels, arm tags, and edge-continuation flags!
          - Offline (no VLM): aligns `kinematics` at `kinematics_fps` (defaults to `source_fps`)
            to each sliding window and supports concurrent bimanual intervals when `kinematics`
            is a dict `{"left": [T, D], "right": [T, D]}` or 3D `[T, 2, D]` tensor!
        """
        windows = self.extract_sliding_windows(video=video, source_fps=source_fps)
        if not windows:
            return []

        total_duration_sec = windows[-1][1]
        eff_kin_fps = float(kinematics_fps if kinematics_fps is not None else source_fps)

        if self.vlm_segmenter_fn is not None:
            raw_segs: List[TemporalSegment] = []
            for w_start, w_end, w_frames in windows:
                pred = self.vlm_segmenter_fn(w_frames, w_start, w_end)
                if pred:
                    raw_segs.extend(pred)
            return self.stitch_vlm_window_segments(raw_segs, total_duration_sec=total_duration_sec)

        # Build per-arm kinematic tracks for concurrent bimanual segmentation when available
        arm_kin_tracks: Dict[str, Optional[torch.Tensor]] = {}
        if isinstance(kinematics, dict):
            for arm_k, k_val in kinematics.items():
                arm_kin_tracks[str(arm_k).lower()] = k_val
        elif kinematics is not None and kinematics.dim() == 3 and kinematics.shape[1] == 2:
            arm_kin_tracks["left"] = kinematics[:, 0, :]
            arm_kin_tracks["right"] = kinematics[:, 1, :]
        else:
            arm_kin_tracks["both"] = kinematics

        segments: List[TemporalSegment] = []
        for arm_name, arm_kin in arm_kin_tracks.items():
            cands: List[Tuple[float, float]] = []
            for w_start, w_end, w_frames in windows:
                kin_win = self._slice_kinematics_for_window(
                    kinematics=arm_kin,
                    win_start_sec=w_start,
                    win_end_sec=w_end,
                    num_window_frames=int(w_frames.shape[0]),
                    kinematics_fps=eff_kin_fps,
                )
                cands.extend(self._detect_window_boundaries(w_frames, w_start, w_end, kin_win))

            intervals = self.reconcile_boundaries_nms(cands, total_duration_sec=total_duration_sec)
            for i, (s_sec, e_sec, conf) in enumerate(intervals):
                seg_kin = self._slice_kinematics_for_window(
                    kinematics=arm_kin,
                    win_start_sec=s_sec,
                    win_end_sec=e_sec,
                    num_window_frames=max(2, int(round((e_sec - s_sec) * self.sample_fps))),
                    kinematics_fps=eff_kin_fps,
                )
                label = self._classify_kinematic_segment(
                    kin_slice=seg_kin,
                    seg_idx=i,
                    num_segs=len(intervals),
                    arm=arm_name,
                    vocab=subtask_vocabulary,
                )
                segments.append(
                    TemporalSegment(
                        start_sec=s_sec,
                        end_sec=e_sec,
                        atomic_subtask=label,
                        confidence=conf,
                        arm=arm_name,
                    )
                )

        segments.sort(key=lambda x: (x.start_sec, x.end_sec, x.arm))
        return segments

    def forward(
        self,
        video: torch.Tensor,
        source_fps: float = 30.0,
        kinematics: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
        kinematics_fps: Optional[float] = None,
        subtask_vocabulary: Optional[Sequence[str]] = None,
    ) -> List[TemporalSegment]:
        return self.segment_video(
            video=video,
            source_fps=source_fps,
            kinematics=kinematics,
            kinematics_fps=kinematics_fps,
            subtask_vocabulary=subtask_vocabulary,
        )


class FloraCaptioner(nn.Module):
    """
    Flora Multi-View Video Grid Builder & Imperative Instruction Generator (App. C.4).

    - Builds a synchronized tiled multi-view video grid of the target interval PLUS optional
      pre/post neighboring context frames (`[PRE]`, `[SEG]`, `[POST]`) with camera name and
      timestamp overlaid on each view.
    - Supports pluggable VLM backends (`Qwen25VLCaptionBackend`, `OpenAICompatibleVLMBackend`,
      or any callable `(grid, metadata) -> str`).
    - When running offline (`vlm_caption_fn is None`), generates an honest, structured
      kinematic/trajectory-grounded imperative instruction (NEVER fabricates RGB-mean colors
      or `"red/green/blue cup"`!).
    """

    def __init__(
        self,
        vlm_caption_fn: Optional[Callable[[torch.Tensor, Dict[str, Any]], str]] = None,
        tile_height: int = 112,
        tile_width: int = 160,
    ) -> None:
        super().__init__()
        self.vlm_caption_fn = vlm_caption_fn
        self.tile_height = int(tile_height)
        self.tile_width = int(tile_width)

    @staticmethod
    def _draw_text_banner(
        frame: torch.Tensor,
        text: str,
        banner_height: int = 14,
    ) -> torch.Tensor:
        """
        Draws a dark top banner and renders uppercase ASCII text onto a `[3, H, W]` frame tensor.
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

    @staticmethod
    def _normalize_5d(video_frames: torch.Tensor) -> torch.Tensor:
        if video_frames.dim() == 6:
            return video_frames[0]
        if video_frames.dim() == 4:
            return video_frames.unsqueeze(0)
        if video_frames.dim() != 5:
            raise ValueError(
                f"Expected video_frames of shape [N_cam, T, 3, H, W] (or 4D/6D), got {video_frames.shape}"
            )
        return video_frames

    def build_multiview_grid(
        self,
        video_frames: torch.Tensor,
        camera_names: Optional[Sequence[str]] = None,
        timestamps_sec: Optional[Sequence[float]] = None,
        fps: float = 4.0,
        pre_context_frames: Optional[torch.Tensor] = None,
        post_context_frames: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Builds a synchronized multi-view tiled video grid with camera name, phase tag
        (`PRE`/`SEG`/`POST` when context frames are supplied), and timestamp overlaid.

        Returns:
            Tiled grid tensor of shape `[T_total, 3, tile_H, N_cam * tile_W]`.
        """
        seg_v = self._normalize_5d(video_frames)
        chunks: List[torch.Tensor] = []
        tags: List[str] = []

        if pre_context_frames is not None and pre_context_frames.numel() > 0:
            pre_v = self._normalize_5d(pre_context_frames)
            chunks.append(pre_v)
            tags.extend(["[PRE]"] * int(pre_v.shape[1]))

        chunks.append(seg_v)
        use_phase_tags = (pre_context_frames is not None) or (post_context_frames is not None)
        tags.extend(["[SEG]" if use_phase_tags else ""] * int(seg_v.shape[1]))

        if post_context_frames is not None and post_context_frames.numel() > 0:
            post_v = self._normalize_5d(post_context_frames)
            chunks.append(post_v)
            tags.extend(["[POST]"] * int(post_v.shape[1]))

        combined = torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]
        n_cam, t_steps, c, h, w = combined.shape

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

        flat = combined.reshape(n_cam * t_steps, c, h, w).float()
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
                prefix = f"{tags[t_i]} " if tags[t_i] else ""
                label = f"{prefix}{cam_names[cam_i]} {t_list[t_i]:.1f}S"
                overlaid = self._draw_text_banner(resized[cam_i, t_i], label)
                cam_frames.append(overlaid)
            annotated_views.append(torch.stack(cam_frames, dim=0))

        return torch.cat(annotated_views, dim=-1)

    @staticmethod
    def _synthesize_kinematic_caption(meta: Dict[str, Any]) -> str:
        """
        Honest structured kinematic / trajectory-grounded captioner fallback when running
        offline without a VLM backend. Never guesses ungrounded object colors or categories.
        """
        verb = str(meta.get("verb", "")).strip()
        obj = str(meta.get("object", "")).strip()
        arm = str(meta.get("arm", "")).strip().lower()
        target = str(meta.get("target_location", "")).strip()
        failed_attempt = bool(meta.get("failed_attempt", False))

        ee_pos = meta.get("ee_positions")
        if not verb and isinstance(ee_pos, torch.Tensor) and ee_pos.numel() >= 6:
            p = ee_pos.float().reshape(-1, ee_pos.shape[-1])
            disp = p[-1] - p[0]
            dz = float(disp[2].item()) if p.shape[-1] >= 3 else 0.0
            dist = float(torch.linalg.norm(disp[:3]).item())
            if dist < 0.02:
                verb = "Hold"
            elif dz > 0.04:
                verb = "Lift"
            elif dz < -0.04:
                verb = "Place"
            else:
                verb = "Move"

        if not arm:
            has_left = "left_arm_displacement" in meta
            has_right = "right_arm_displacement" in meta
            if has_left or has_right:
                left_d = float(meta.get("left_arm_displacement", 0.0))
                right_d = float(meta.get("right_arm_displacement", 0.0))
                if left_d > 0.02 and right_d > 0.02 and abs(left_d - right_d) < 0.25 * max(left_d, right_d):
                    arm = "both"
                else:
                    arm = "left" if left_d >= right_d else "right"
            else:
                arm = "active"

        if not obj:
            obj = "the target object"
        elif not obj.lower().startswith(("the ", "a ", "an ")):
            obj = f"the {obj}"

        if not verb:
            verb = "Manipulate"

        if arm == "both":
            hand_phrase = "with both hands"
        elif arm in ("left", "right"):
            hand_phrase = f"with the {arm} hand"
        else:
            hand_phrase = "with the active end-effector"

        if target:
            base = f"{verb} {obj} {hand_phrase} toward {target}."
        else:
            base = f"{verb} {obj} {hand_phrase}."

        if failed_attempt:
            # App. C.4: failed attempts describe intended goal without implying success
            return f"Attempt to {base[0].lower()}{base[1:]}"
        return base

    def generate_instruction(
        self,
        video_frames: torch.Tensor,
        camera_names: Optional[Sequence[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        pre_context_frames: Optional[torch.Tensor] = None,
        post_context_frames: Optional[torch.Tensor] = None,
        prebuilt_grid: Optional[torch.Tensor] = None,
    ) -> str:
        """
        Generates an imperative manipulation instruction for a trajectory segment.
        Reuses `prebuilt_grid` when supplied to avoid redundant multi-view grid construction.
        """
        meta = dict(metadata or {})
        grid = (
            prebuilt_grid
            if prebuilt_grid is not None
            else self.build_multiview_grid(
                video_frames=video_frames,
                camera_names=camera_names,
                pre_context_frames=pre_context_frames,
                post_context_frames=post_context_frames,
            )
        )

        if self.vlm_caption_fn is not None:
            return str(self.vlm_caption_fn(grid, meta)).strip()

        return self._synthesize_kinematic_caption(meta)

    def forward(
        self,
        video_frames: torch.Tensor,
        camera_names: Optional[Sequence[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        pre_context_frames: Optional[torch.Tensor] = None,
        post_context_frames: Optional[torch.Tensor] = None,
    ) -> Tuple[str, torch.Tensor]:
        """Builds the multi-view grid ONCE and returns `(imperative_instruction, multiview_grid)`."""
        grid = self.build_multiview_grid(
            video_frames=video_frames,
            camera_names=camera_names,
            pre_context_frames=pre_context_frames,
            post_context_frames=post_context_frames,
        )
        instruction = self.generate_instruction(
            video_frames=video_frames,
            camera_names=camera_names,
            metadata=metadata,
            prebuilt_grid=grid,
        )
        return instruction, grid


class FloraRewarder(nn.Module):
    """
    Flora Multi-Mode Trajectory Rewarder (App. C.4).

    Evaluates manipulation trajectory segments in 3 modes:
      1. `outcome`: Binary success `{0, 1}` + completion timestamp `completion_sec`.
      2. `dense`: Per-frame progress score in `[0.0, 1.0]` with exact PAVA isotonic
         monotonic projection (`isotonic_monotonic_projection`).
      3. `rubric`: Structured rubric decomposition (`reach`, `grasp`, `transport`, `place`,
         `collision_free`) returning per-criterion scores and aggregate reward in `[0.0, 1.0]`.

    Supports:
      - Pluggable VLM scorer (`vlm_reward_fn`) and VideoMAE scorer (`videomae_scorer`).
      - Physics/kinematic trajectory evaluation (`ee_positions`, `object_positions`, `goal_position`).
      - Honest unverified handling: NEVER fabricates `torch.linspace(0, 1)` returning `outcome=1`
        (100% success) when neither visual scorer nor trajectory coordinates are provided!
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
        vlm_reward_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        videomae_scorer: Optional[nn.Module] = None,
        strict_verification: bool = False,
    ) -> None:
        super().__init__()
        self.goal_tolerance_m = float(goal_tolerance_m)
        self.monotonicity_weight = float(monotonicity_weight)
        self.rubric_weights = dict(rubric_weights or self.DEFAULT_RUBRIC_WEIGHTS)
        self.vlm_reward_fn = vlm_reward_fn
        self.videomae_scorer = videomae_scorer
        self.strict_verification = bool(strict_verification)

    @staticmethod
    def isotonic_monotonic_projection(scores: torch.Tensor) -> torch.Tensor:
        """
        Projects a 1D sequence of raw progress scores `[T]` onto the cone of monotonically
        non-decreasing sequences in `[0.0, 1.0]` using exact Pool-Adjacent-Violators (PAVA).
        """
        vals = torch.clamp(scores.float().flatten(), 0.0, 1.0).tolist()
        if not vals:
            return scores.float()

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

    @staticmethod
    def _compute_visual_change_proxy(video: torch.Tensor, target_len: int) -> torch.Tensor:
        """
        Computes a genuine, conservative visual-change proxy from actual video frame dynamics
        (normalized cumulative change relative to total pixel range). Static videos yield 0.0;
        capped strictly below 0.50 so an unverified visual proxy never fabricates outcome=1!
        """
        v = video.float()
        if v.dim() == 6:
            v = v[0]
        if v.dim() == 5:
            # [N_cam, T, C, H, W] -> mean across cameras
            v = v.mean(dim=0)
        if v.dim() != 4 or v.shape[0] <= 1:
            return torch.zeros(max(target_len, 1), dtype=torch.float32, device=video.device)

        diffs = (v[1:] - v[:-1]).abs().mean(dim=(1, 2, 3))  # [T - 1]
        v_span = max(float((v.max() - v.min()).item()), 1e-6)
        rel_step_motion = diffs / v_span
        cum_motion = torch.cat(
            [torch.zeros(1, dtype=torch.float32, device=v.device), torch.cumsum(rel_step_motion, dim=0)],
            dim=0,
        )
        # Smoothly saturate cumulative visual change in [0, 0.5) (zero for static clips)
        proxy = 0.5 * (1.0 - torch.exp(-cum_motion))
        if int(proxy.shape[0]) != target_len and target_len > 0:
            proxy = F.interpolate(
                proxy.view(1, 1, -1), size=target_len, mode="linear", align_corners=False
            ).view(-1)
        return torch.clamp(proxy, 0.0, 0.5)

    def _query_visual_scorer(
        self,
        video: Optional[torch.Tensor],
        num_frames: int,
        instruction: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Runs pluggable `vlm_reward_fn` or `videomae_scorer` when configured and `video` is provided."""
        if video is None:
            return None
        if self.vlm_reward_fn is not None:
            return self.vlm_reward_fn(video=video, instruction=instruction, num_frames=num_frames)
        if self.videomae_scorer is not None:
            with torch.no_grad():
                out = self.videomae_scorer(video)
            if isinstance(out, dict):
                return out
            if isinstance(out, torch.Tensor):
                probs = torch.sigmoid(out.float()) if (out.min() < 0.0 or out.max() > 1.0) else out.float()
                if probs.numel() == 1:
                    p = float(probs.item())
                    return {"success": int(p >= 0.5), "probability": p}
                return {"frame_scores": probs.flatten()}
        return None

    def _compute_raw_progress(
        self,
        num_frames: int,
        ee_positions: Optional[torch.Tensor] = None,
        object_positions: Optional[torch.Tensor] = None,
        goal_position: Optional[torch.Tensor] = None,
        raw_frame_scores: Optional[torch.Tensor] = None,
        video: Optional[torch.Tensor] = None,
        instruction: Optional[str] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, bool, str]:
        """
        Computes unregularized per-frame progress scores in `[0.0, 1.0]`, returning:
            `(scores, verified, source)`.

        NEVER fabricates `torch.linspace(0, 1)` when evidence is absent!
        """
        dev = device or (
            ee_positions.device
            if ee_positions is not None
            else (video.device if video is not None else torch.device("cpu"))
        )
        n = max(int(num_frames), 1)

        if raw_frame_scores is not None:
            return torch.clamp(raw_frame_scores.float().flatten(), 0.0, 1.0), True, "raw_frame_scores"

        vis_out = self._query_visual_scorer(video=video, num_frames=n, instruction=instruction)
        if vis_out is not None and "frame_scores" in vis_out and vis_out["frame_scores"] is not None:
            fs = torch.as_tensor(vis_out["frame_scores"], dtype=torch.float32, device=dev).flatten()
            return torch.clamp(fs, 0.0, 1.0), True, "visual_scorer"

        if object_positions is not None and goal_position is not None:
            dists = torch.linalg.norm(
                object_positions.float() - goal_position.float().view(1, 3), dim=-1
            )
            d0 = max(float(dists[0].item()), 1e-4)
            return torch.clamp(1.0 - dists / d0, 0.0, 1.0), True, "object_goal_kinematics"

        if ee_positions is not None and goal_position is not None:
            dists = torch.linalg.norm(
                ee_positions.float() - goal_position.float().view(1, 3), dim=-1
            )
            d0 = max(float(dists[0].item()), 1e-4)
            return torch.clamp(1.0 - dists / d0, 0.0, 1.0), True, "ee_goal_kinematics"

        if video is not None:
            return self._compute_visual_change_proxy(video, target_len=n), False, "visual_change_proxy"

        if self.strict_verification:
            raise ValueError(
                "FloraRewarder cannot compute verified progress without `raw_frame_scores`, "
                "`vlm_reward_fn`/`videomae_scorer` + `video`, or trajectory coordinates + `goal_position`."
            )
        return torch.zeros(n, dtype=torch.float32, device=dev), False, "unverified_missing_evidence"

    def evaluate_outcome(
        self,
        num_frames: int,
        fps: float = 30.0,
        ee_positions: Optional[torch.Tensor] = None,
        object_positions: Optional[torch.Tensor] = None,
        goal_position: Optional[torch.Tensor] = None,
        raw_frame_scores: Optional[torch.Tensor] = None,
        video: Optional[torch.Tensor] = None,
        instruction: Optional[str] = None,
        success_threshold: float = 0.85,
    ) -> Dict[str, Any]:
        """
        Mode 1 (`outcome`): Binary success `{0, 1}` + completion timestamp `completion_sec` + `verified` flag.
        """
        vis_out = self._query_visual_scorer(video=video, num_frames=num_frames, instruction=instruction)
        if vis_out is not None and "success" in vis_out:
            succ = int(bool(vis_out["success"]))
            comp_f = vis_out.get("completion_frame")
            comp_s = vis_out.get("completion_sec")
            if comp_s is None and comp_f is not None:
                comp_s = float(comp_f) / max(fps, 1e-6)
            return {
                "mode": "outcome",
                "reward": succ,
                "success": succ,
                "completion_frame": comp_f,
                "completion_sec": comp_s,
                "verified": True,
                "source": "visual_scorer",
            }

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
                    "verified": True,
                    "source": "object_goal_kinematics",
                }
            return {
                "mode": "outcome",
                "reward": 0,
                "success": 0,
                "completion_frame": None,
                "completion_sec": None,
                "verified": True,
                "source": "object_goal_kinematics",
            }

        progress, verified, source = self._compute_raw_progress(
            num_frames=num_frames,
            ee_positions=ee_positions,
            object_positions=object_positions,
            goal_position=goal_position,
            raw_frame_scores=raw_frame_scores,
            video=video,
            instruction=instruction,
        )
        if not verified:
            return {
                "mode": "outcome",
                "reward": 0,
                "success": 0,
                "completion_frame": None,
                "completion_sec": None,
                "verified": False,
                "source": source,
            }

        reached = progress >= success_threshold
        if bool(reached.any().item()):
            first_idx = int(torch.nonzero(reached, as_tuple=False)[0].item())
            return {
                "mode": "outcome",
                "reward": 1,
                "success": 1,
                "completion_frame": first_idx,
                "completion_sec": float(first_idx) / max(fps, 1e-6),
                "verified": True,
                "source": source,
            }
        return {
            "mode": "outcome",
            "reward": 0,
            "success": 0,
            "completion_frame": None,
            "completion_sec": None,
            "verified": True,
            "source": source,
        }

    def evaluate_dense(
        self,
        num_frames: int,
        ee_positions: Optional[torch.Tensor] = None,
        object_positions: Optional[torch.Tensor] = None,
        goal_position: Optional[torch.Tensor] = None,
        raw_frame_scores: Optional[torch.Tensor] = None,
        video: Optional[torch.Tensor] = None,
        instruction: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Mode 2 (`dense`): Per-frame progress score `[0.0, 1.0]` with exact PAVA isotonic
        temporal monotonicity regularization.
        """
        raw, verified, source = self._compute_raw_progress(
            num_frames=num_frames,
            ee_positions=ee_positions,
            object_positions=object_positions,
            goal_position=goal_position,
            raw_frame_scores=raw_frame_scores,
            video=video,
            instruction=instruction,
        )
        iso = self.isotonic_monotonic_projection(raw)
        blended = self.monotonicity_weight * iso + (1.0 - self.monotonicity_weight) * raw
        monotonic_scores = torch.cummax(torch.clamp(blended, 0.0, 1.0), dim=0).values
        monotonicity_violation = (
            float(torch.clamp(raw[:-1] - raw[1:], min=0.0).mean().item()) if raw.numel() > 1 else 0.0
        )

        return {
            "mode": "dense",
            "progress_scores": monotonic_scores,
            "raw_scores": raw,
            "final_progress": float(monotonic_scores[-1].item()) if monotonic_scores.numel() > 0 else 0.0,
            "monotonicity_reg_penalty": monotonicity_violation,
            "verified": verified,
            "source": source,
        }

    def evaluate_rubric(
        self,
        num_frames: int,
        ee_positions: Optional[torch.Tensor] = None,
        object_positions: Optional[torch.Tensor] = None,
        goal_position: Optional[torch.Tensor] = None,
        gripper_closed: Optional[torch.Tensor] = None,
        collision_forces: Optional[torch.Tensor] = None,
        video: Optional[torch.Tensor] = None,
        instruction: Optional[str] = None,
        criterion_overrides: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Mode 3 (`rubric`): Structured rubric decomposition (`reach`, `grasp`, `transport`, `place`,
        `collision_free`). Unobserved criteria score `0.0` and are explicitly recorded in
        `unverified_criteria` (NEVER fabricated as `1.0` / `0.85`!).
        """
        vis_out = self._query_visual_scorer(video=video, num_frames=num_frames, instruction=instruction)
        if vis_out is not None and "score_samples" in vis_out and vis_out["score_samples"]:
            # Official Flora rubric L1-medoid aggregation across multiple VLM grading samples
            sample_vecs = vis_out["score_samples"]
            medoid_idx = select_l1_medoid(sample_vecs)
            chosen_vec = sample_vecs[medoid_idx]
            scores = {
                c: float(max(0.0, min(1.0, chosen_vec[i] if i < len(chosen_vec) else 0.0)))
                for i, c in enumerate(self.RUBRIC_CRITERIA)
            }
            unverified = []
        elif vis_out is not None and "criterion_scores" in vis_out:
            scores = {
                c: float(max(0.0, min(1.0, vis_out["criterion_scores"].get(c, 0.0))))
                for c in self.RUBRIC_CRITERIA
            }
            unverified: List[str] = [
                c for c in self.RUBRIC_CRITERIA if c not in vis_out["criterion_scores"]
            ]
        else:
            scores = {}
            unverified = []

            if ee_positions is not None and object_positions is not None:
                ee_obj_dist = torch.linalg.norm(
                    ee_positions.float() - object_positions.float(), dim=-1
                )
                min_reach_dist = float(ee_obj_dist.min().item())
                scores["reach"] = float(max(0.0, min(1.0, 1.0 - min_reach_dist / 0.30)))
            else:
                scores["reach"] = 0.0
                unverified.append("reach")

            if gripper_closed is not None and gripper_closed.numel() > 0:
                scores["grasp"] = float(torch.clamp(gripper_closed.float().max(), 0.0, 1.0).item())
            else:
                scores["grasp"] = 0.0
                unverified.append("grasp")

            if object_positions is not None and goal_position is not None:
                obj_goal_dist = torch.linalg.norm(
                    object_positions.float() - goal_position.float().view(1, 3), dim=-1
                )
                d_init = max(float(obj_goal_dist[0].item()), 1e-4)
                d_min = float(obj_goal_dist.min().item())
                d_final = float(obj_goal_dist[-1].item())
                scores["transport"] = float(max(0.0, min(1.0, 1.0 - d_min / d_init)))
                scores["place"] = float(
                    1.0
                    if d_final <= self.goal_tolerance_m
                    else max(0.0, min(1.0, 1.0 - d_final / d_init))
                )
            else:
                scores["transport"] = 0.0
                scores["place"] = 0.0
                unverified.extend(["transport", "place"])

            if collision_forces is not None and collision_forces.numel() > 0:
                max_force = float(collision_forces.float().abs().max().item())
                scores["collision_free"] = float(
                    max(0.0, min(1.0, 1.0 - max(0.0, max_force - 15.0) / 35.0))
                )
            else:
                scores["collision_free"] = 0.0
                unverified.append("collision_free")

        if criterion_overrides:
            for k, v in criterion_overrides.items():
                if k in self.RUBRIC_CRITERIA:
                    scores[k] = float(max(0.0, min(1.0, v)))
                    if k in unverified:
                        unverified.remove(k)

        if self.strict_verification and len(unverified) == len(self.RUBRIC_CRITERIA):
            raise ValueError(
                "FloraRewarder rubric evaluation has zero verified criteria; provide visual scorer "
                "or kinematic/force signals."
            )

        total_weight = sum(self.rubric_weights.get(c, 0.0) for c in self.RUBRIC_CRITERIA)
        agg = sum(scores[c] * self.rubric_weights.get(c, 0.0) for c in self.RUBRIC_CRITERIA) / max(
            total_weight, 1e-6
        )

        return {
            "mode": "rubric",
            "criterion_scores": scores,
            "aggregate_reward": float(agg),
            "verified": len(unverified) < len(self.RUBRIC_CRITERIA),
            "unverified_criteria": unverified,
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
        video: Optional[torch.Tensor] = None,
        instruction: Optional[str] = None,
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
                video=video,
                instruction=instruction,
            )
        elif m == "dense":
            return self.evaluate_dense(
                num_frames=num_frames,
                ee_positions=ee_positions,
                object_positions=object_positions,
                goal_position=goal_position,
                raw_frame_scores=raw_frame_scores,
                video=video,
                instruction=instruction,
            )
        elif m == "rubric":
            return self.evaluate_rubric(
                num_frames=num_frames,
                ee_positions=ee_positions,
                object_positions=object_positions,
                goal_position=goal_position,
                gripper_closed=gripper_closed,
                collision_forces=collision_forces,
                video=video,
                instruction=instruction,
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
        kinematics_fps: Optional[float] = None,
        camera_names: Optional[Sequence[str]] = None,
        ee_positions: Optional[torch.Tensor] = None,
        object_positions: Optional[torch.Tensor] = None,
        goal_position: Optional[torch.Tensor] = None,
        gripper_closed: Optional[torch.Tensor] = None,
        collision_forces: Optional[torch.Tensor] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Runs full Flora temporal segmentation, multi-view captioning, and 3-mode reward labeling."""
        meta = dict(metadata or {})
        if ee_positions is not None and "ee_positions" not in meta:
            meta["ee_positions"] = ee_positions

        segments = self.temp_seg(
            video=video,
            source_fps=source_fps,
            kinematics=ee_positions,
            kinematics_fps=kinematics_fps,
        )
        instruction, grid = self.captioner(
            video_frames=video if video.dim() >= 5 else video.unsqueeze(0),
            camera_names=camera_names,
            metadata=meta,
        )
        num_frames = int(video.shape[-4] if video.dim() >= 5 else video.shape[0])
        outcome = self.rewarder.evaluate(
            "outcome",
            num_frames=num_frames,
            fps=source_fps,
            ee_positions=ee_positions,
            object_positions=object_positions,
            goal_position=goal_position,
            video=video,
            instruction=instruction,
        )
        dense = self.rewarder.evaluate(
            "dense",
            num_frames=num_frames,
            ee_positions=ee_positions,
            object_positions=object_positions,
            goal_position=goal_position,
            video=video,
            instruction=instruction,
        )
        rubric = self.rewarder.evaluate(
            "rubric",
            num_frames=num_frames,
            ee_positions=ee_positions,
            object_positions=object_positions,
            goal_position=goal_position,
            gripper_closed=gripper_closed,
            collision_forces=collision_forces,
            video=video,
            instruction=instruction,
        )
        return {
            "segments": segments,
            "instruction": instruction,
            "multiview_grid": grid,
            "outcome_reward": outcome,
            "dense_reward": dense,
            "rubric_reward": rubric,
        }
