"""
Consumer-Driven Multimodal Data Ingestion Pipeline (Sec. K.6).

Implements:
- StorageAdmissionController: Hysteresis watermark admission controller that throttles incoming
  uploads when the preprocessing backlog reaches or exceeds the High-Watermark (`HWM`) and only
  resumes admission once the consumer pipeline drains the backlog down to or below the
  Low-Watermark (`LWM`).
- ConsumerDrivenIngestionPipeline: Decoupled upload queue -> StorageAdmissionController ->
  parallel video transcoding (224x320 normalization) + SLAM & camera calibration verification +
  Flora VLM auto-labeling -> atomic promotion into `LanceDSColumnarStore` with versioned snapshots.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import torch

from groot2.data.flora import FloraDataEngine
from groot2.data.preprocessing import MultiViewVideoSlicer
from groot2.infrastructure.lanceds_loader import DatasetSnapshot, LanceDSColumnarStore


@dataclass
class RawEpisodeUpload:
    """Represents a raw uploaded teleoperation or egocentric human demonstration episode."""

    upload_id: str
    embodiment: str = "YAM"
    video: Optional[torch.Tensor] = None  # [N_cam, T, 3, H, W]
    state: Optional[torch.Tensor] = None  # [T, D_state]
    action: Optional[torch.Tensor] = None  # [T, D_action]
    camera_K: Optional[torch.Tensor] = None  # [3, 3]
    camera_extrinsics: Optional[torch.Tensor] = None  # [4, 4]
    slam_poses: Optional[torch.Tensor] = None  # [T, 4, 4]
    fps: float = 30.0
    camera_names: Optional[List[str]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class StorageAdmissionController:
    """
    Hysteresis Watermark Admission Controller (Sec. K.6).

    Prevents preprocessing storage exhaustion by monitoring the active backlog:
      - When `backlog >= high_watermark` (`HWM`), sets `is_throttled = True` and blocks new uploads.
      - Remains throttled until consumer workers drain `backlog <= low_watermark` (`LWM`),
        at which point `is_throttled` resets to `False`.
    """

    def __init__(self, high_watermark: int = 64, low_watermark: int = 16) -> None:
        if low_watermark < 0 or high_watermark <= 0 or low_watermark >= high_watermark:
            raise ValueError(
                f"Require 0 <= low_watermark ({low_watermark}) < high_watermark ({high_watermark})."
            )
        self.high_watermark = int(high_watermark)
        self.low_watermark = int(low_watermark)
        self._backlog: int = 0
        self._is_throttled: bool = False
        self.total_admitted: int = 0
        self.total_throttled: int = 0

    @property
    def backlog(self) -> int:
        return self._backlog

    @property
    def is_throttled(self) -> bool:
        return self._is_throttled

    def _update_state(self) -> None:
        if not self._is_throttled and self._backlog >= self.high_watermark:
            self._is_throttled = True
        elif self._is_throttled and self._backlog <= self.low_watermark:
            self._is_throttled = False

    def can_admit(self, count: int = 1) -> bool:
        self._update_state()
        if self._is_throttled:
            return False
        return (self._backlog + count) <= self.high_watermark

    def on_enqueue(self, count: int = 1) -> bool:
        """
        Attempts to admit `count` items into the preprocessing backlog.
        Returns `True` if admitted, or `False` if throttled by HWM/LWM hysteresis.
        """
        if not self.can_admit(count):
            self.total_throttled += count
            self._update_state()
            return False
        self._backlog += count
        self.total_admitted += count
        self._update_state()
        return True

    def on_dequeue(self, count: int = 1) -> None:
        """Notifies the controller that `count` items have completed preprocessing."""
        self._backlog = max(0, self._backlog - int(count))
        self._update_state()

    def status(self) -> Dict[str, Any]:
        return {
            "backlog": self._backlog,
            "high_watermark": self.high_watermark,
            "low_watermark": self.low_watermark,
            "is_throttled": self._is_throttled,
            "total_admitted": self.total_admitted,
            "total_throttled": self.total_throttled,
        }


class ConsumerDrivenIngestionPipeline:
    """
    End-to-End Consumer-Driven Multimodal Data Ingestion Pipeline (Sec. K.6):
      1. Decoupled upload queue gated by `StorageAdmissionController` (HWM/LWM hysteresis).
      2. Parallel video transcoding to standardized 224x320 RGB in [-1.0, 1.0].
      3. SLAM trajectory & camera intrinsics/extrinsics calibration verification (`SE(3)` validity).
      4. Automated Flora VLM temporal segmentation, multi-view captioning, and reward scoring.
      5. Promotion of verified episodes into `LanceDSColumnarStore` with immutable snapshots.
    """

    def __init__(
        self,
        store: Optional[LanceDSColumnarStore] = None,
        admission_controller: Optional[StorageAdmissionController] = None,
        flora_engine: Optional[FloraDataEngine] = None,
        video_slicer: Optional[MultiViewVideoSlicer] = None,
        max_workers: int = 4,
    ) -> None:
        self.store = store or LanceDSColumnarStore()
        self.admission = admission_controller or StorageAdmissionController(
            high_watermark=32, low_watermark=8
        )
        self.flora = flora_engine or FloraDataEngine()
        self.video_slicer = video_slicer or MultiViewVideoSlicer(
            target_height=224, target_width=320
        )
        self.max_workers = max(1, int(max_workers))
        self._upload_queue: Deque[RawEpisodeUpload] = deque()
        self._rejected_uploads: List[Tuple[str, str]] = []
        self._promoted_episode_ids: List[int] = []

    @property
    def queue_size(self) -> int:
        return len(self._upload_queue)

    def submit_upload(self, upload: RawEpisodeUpload) -> bool:
        """
        Submits a `RawEpisodeUpload` to the decoupled ingestion queue if allowed by the
        `StorageAdmissionController`. Returns `True` if accepted, `False` if throttled.
        """
        if not self.admission.on_enqueue(1):
            return False
        self._upload_queue.append(upload)
        return True

    @staticmethod
    def verify_slam_and_calibration(upload: RawEpisodeUpload) -> Tuple[bool, str]:
        """
        Verifies camera intrinsics `K`, extrinsics `T_cam_base`, and optional SLAM `SE(3)` poses:
          - `K` must have positive focal lengths `fx > 0, fy > 0` and finite entries.
          - `camera_extrinsics` (if present) must be a valid `4x4` `SE(3)` matrix (`det(R) ~ 1`).
          - `slam_poses` (if present) must be finite `[T, 4, 4]` `SE(3)` poses without NaN/Inf jumps.
        """
        if upload.camera_K is not None:
            K = upload.camera_K.float()
            if K.shape != (3, 3) or not bool(torch.isfinite(K).all().item()):
                return False, "invalid_camera_K_shape_or_nan"
            if float(K[0, 0].item()) <= 0.0 or float(K[1, 1].item()) <= 0.0:
                return False, "non_positive_focal_length"

        if upload.camera_extrinsics is not None:
            T_ext = upload.camera_extrinsics.float()
            if T_ext.shape != (4, 4) or not bool(torch.isfinite(T_ext).all().item()):
                return False, "invalid_extrinsics_shape_or_nan"
            R = T_ext[:3, :3]
            det_r = float(torch.linalg.det(R).item())
            if abs(det_r - 1.0) > 0.15:
                return False, f"invalid_extrinsics_rotation_det_{det_r:.3f}"

        if upload.slam_poses is not None:
            poses = upload.slam_poses.float()
            if poses.dim() != 3 or poses.shape[-2:] != (4, 4):
                return False, "invalid_slam_poses_shape"
            if not bool(torch.isfinite(poses).all().item()):
                return False, "slam_poses_contain_nan_or_inf"
            dets = torch.linalg.det(poses[:, :3, :3])
            if bool((torch.abs(dets - 1.0) > 0.2).any().item()):
                return False, "slam_poses_non_orthogonal_rotation"

        return True, "ok"

    def _transcode_video(self, video: Optional[torch.Tensor], t_len: int) -> torch.Tensor:
        """Transcodes/normalizes raw multi-view video to `[-1.0, 1.0]` at `(224, 320)`."""
        if video is None:
            return torch.zeros((1, t_len, 3, 224, 320), dtype=torch.float32)
        v = video
        if v.dim() == 4:
            v = v.unsqueeze(0)  # [1, T, 3, H, W]
        v_norm = self.video_slicer.normalize_to_minus_one_one(v)
        v_resized = self.video_slicer._resize_video_tensor(v_norm.unsqueeze(0)).squeeze(0)
        return v_resized

    def _process_single_upload(self, upload: RawEpisodeUpload) -> Tuple[bool, Dict[str, Any]]:
        """Worker task: calibration check -> video transcoding -> Flora auto-labeling."""
        calib_ok, reason = self.verify_slam_and_calibration(upload)
        if not calib_ok:
            return False, {"upload_id": upload.upload_id, "reason": reason}

        t_len = 16
        if upload.state is not None:
            t_len = int(upload.state.shape[0])
        elif upload.action is not None:
            t_len = int(upload.action.shape[0])
        elif upload.video is not None:
            t_len = int(upload.video.shape[-4] if upload.video.dim() >= 5 else upload.video.shape[0])

        transcoded_video = self._transcode_video(upload.video, t_len=t_len)
        flora_annotations = self.flora.annotate_episode(
            video=transcoded_video,
            source_fps=upload.fps,
            camera_names=upload.camera_names,
            metadata=upload.metadata,
        )

        state = (
            upload.state.float()
            if upload.state is not None
            else torch.zeros((t_len, 32), dtype=torch.float32)
        )
        action = (
            upload.action.float()
            if upload.action is not None
            else torch.zeros((t_len, 32), dtype=torch.float32)
        )
        dense_scores = flora_annotations["dense_reward"]["progress_scores"]
        quality_mask = torch.ones(t_len, dtype=torch.bool)

        merged_meta = dict(upload.metadata)
        merged_meta.update(
            {
                "upload_id": upload.upload_id,
                "segments": [s.to_tuple() for s in flora_annotations["segments"]],
                "outcome_reward": flora_annotations["outcome_reward"]["reward"],
                "rubric_reward": flora_annotations["rubric_reward"]["aggregate_reward"],
                "final_dense_progress": float(dense_scores[-1].item()) if dense_scores.numel() > 0 else 1.0,
            }
        )

        return True, {
            "embodiment": upload.embodiment,
            "instruction": flora_annotations["instruction"],
            "video": transcoded_video,
            "state": state,
            "action": action,
            "quality_mask": quality_mask,
            "metadata": merged_meta,
        }

    def process_pending(
        self,
        max_items: Optional[int] = None,
        create_snapshot: bool = True,
        snapshot_tag: str = "ingested",
    ) -> Dict[str, Any]:
        """
        Drains up to `max_items` (or all) uploads from the queue in parallel, updates the
        `StorageAdmissionController` backlog, and promotes verified episodes to `LanceDSColumnarStore`.
        """
        to_process: List[RawEpisodeUpload] = []
        limit = len(self._upload_queue) if max_items is None else min(int(max_items), len(self._upload_queue))
        for _ in range(limit):
            to_process.append(self._upload_queue.popleft())

        if not to_process:
            snap = self.store.create_snapshot(tag=snapshot_tag) if create_snapshot else None
            return {
                "processed": 0,
                "promoted": 0,
                "rejected": 0,
                "snapshot_id": snap.snapshot_id if snap is not None else None,
                "admission_status": self.admission.status(),
            }

        if self.max_workers > 1 and len(to_process) > 1:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                results = list(pool.map(self._process_single_upload, to_process))
        else:
            results = [self._process_single_upload(u) for u in to_process]

        promoted_count = 0
        rejected_count = 0
        for ok, payload in results:
            self.admission.on_dequeue(1)
            if ok:
                ep_id = self.store.add_episode(
                    embodiment=payload["embodiment"],
                    instruction=payload["instruction"],
                    video=payload["video"],
                    state=payload["state"],
                    action=payload["action"],
                    quality_mask=payload["quality_mask"],
                    metadata=payload["metadata"],
                )
                self._promoted_episode_ids.append(ep_id)
                promoted_count += 1
            else:
                self._rejected_uploads.append((payload["upload_id"], payload["reason"]))
                rejected_count += 1

        snap: Optional[DatasetSnapshot] = None
        if create_snapshot:
            snap = self.store.create_snapshot(tag=snapshot_tag)

        return {
            "processed": len(to_process),
            "promoted": promoted_count,
            "rejected": rejected_count,
            "snapshot_id": snap.snapshot_id if snap is not None else None,
            "admission_status": self.admission.status(),
        }
