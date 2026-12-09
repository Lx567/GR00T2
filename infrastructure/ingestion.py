"""
Consumer-Driven Scalable Multi-Modal Data Ingestion Pipeline (Sec. 4.7.3 & App. K.6, Fig. 70).

Implements:
- StorageAdmissionController (thread-safe via `threading.RLock`):
    * Committed-budget storage admission (`resident_bytes + pending_bytes + output_headroom <= budget`).
    * Reference-counted consumer claim retention & release for shared long videos: shared inputs
      are retained until the LAST consuming episode uploads its intermediate outputs and releases
      its claim, triggering storage reclamation and relieving backpressure.
    * Backwards-compatible HWM/LWM hysteresis properties & API (`high_watermark`, `low_watermark`,
      `backlog`, `is_throttled`, `can_admit`, `on_enqueue`, `on_dequeue`, `status`).
- DualBoundaryCheckpointManager (Fig. 70D):
    * Separate durable checkpoints for conversion groups vs shard publication, enabling safe
      interruption recovery without re-running completed conversion work or duplicating shards.
- ConsumerDrivenIngestionPipeline:
    * Strict SO(3) + SE(3) verification: checks BOTH orthogonality `||R^T R - I||_F <= tol`
      AND determinant `|det(R) - 1.0| <= tol` (rejecting reflections and shear matrices!).
    * Real video file decoding via PyAV (`av`) / OpenCV (`cv2`) alongside in-memory tensors.
    * Real `Human1MQuantitativeFilter` QC integration (never hardcoding `quality_mask = ones`!).
    * Flora VLM annotation & atomic promotion into `LanceDSColumnarStore`.
"""

from __future__ import annotations

import json
import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch

from groot2.data.flora import FloraDataEngine
from groot2.data.human1m_qc import Human1MQuantitativeFilter
from groot2.data.preprocessing import MultiViewVideoSlicer
from groot2.infrastructure.lanceds_loader import DatasetSnapshot, LanceDSColumnarStore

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


@dataclass
class RawEpisodeUpload:
    """Represents a raw uploaded teleoperation or egocentric human demonstration episode."""

    upload_id: str
    embodiment: str = "YAM"
    video: Optional[torch.Tensor] = None  # [N_cam, T, 3, H, W]
    video_paths: Optional[List[Union[str, Path]]] = None  # Real video file paths decoded via PyAV/cv2
    state: Optional[torch.Tensor] = None  # [T, D_state]
    action: Optional[torch.Tensor] = None  # [T, D_action]
    camera_K: Optional[torch.Tensor] = None  # [3, 3]
    camera_extrinsics: Optional[torch.Tensor] = None  # [4, 4]
    slam_poses: Optional[torch.Tensor] = None  # [T, 4, 4]
    left_hand_keypoints_3d: Optional[torch.Tensor] = None  # [T, 21, 3]
    right_hand_keypoints_3d: Optional[torch.Tensor] = None  # [T, 21, 3]
    wrist_positions: Optional[torch.Tensor] = None  # [T, 2, 3]
    hand_visibility_mask: Optional[torch.Tensor] = None
    keypoints_frame: Literal["camera", "world"] = "camera"
    fps: float = 30.0
    control_hz: Optional[float] = None
    camera_names: Optional[List[str]] = None
    input_group_id: Optional[str] = None  # Shared source video/group ID for claim tracking
    conversion_group_id: Optional[str] = None  # Conversion checkpoint boundary ID
    size_bytes: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class DualBoundaryCheckpointManager:
    """
    App. K.6 (Fig. 70D) Dual-Boundary Checkpoint Recovery Manager.
    Separates durable checkpoints for:
      1. `conversion_groups`: completed modality conversion / intermediate output uploads.
      2. `published_shards`: finalized & published LanceDS snapshots/shards.
    """

    def __init__(self, checkpoint_dir: Optional[Union[str, Path]] = None) -> None:
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self._lock = threading.RLock()
        self.completed_conversions: Dict[str, Dict[str, Any]] = {}
        self.published_shards: Dict[str, Dict[str, Any]] = {}
        if self.checkpoint_dir is not None:
            self.load()

    def _atomic_save(self, path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)

    def load(self) -> None:
        if self.checkpoint_dir is None:
            return
        with self._lock:
            conv_path = self.checkpoint_dir / "conversion_checkpoint.json"
            pub_path = self.checkpoint_dir / "publication_checkpoint.json"
            if conv_path.exists():
                self.completed_conversions = json.loads(conv_path.read_text(encoding="utf-8"))
            if pub_path.exists():
                self.published_shards = json.loads(pub_path.read_text(encoding="utf-8"))

    def record_conversion_complete(self, group_id: str, info: Dict[str, Any]) -> None:
        with self._lock:
            self.completed_conversions[str(group_id)] = dict(info)
            if self.checkpoint_dir is not None:
                self._atomic_save(
                    self.checkpoint_dir / "conversion_checkpoint.json",
                    self.completed_conversions,
                )

    def is_conversion_complete(self, group_id: str) -> bool:
        with self._lock:
            return str(group_id) in self.completed_conversions

    def record_shard_published(self, shard_id: str, info: Dict[str, Any]) -> None:
        with self._lock:
            self.published_shards[str(shard_id)] = dict(info)
            if self.checkpoint_dir is not None:
                self._atomic_save(
                    self.checkpoint_dir / "publication_checkpoint.json",
                    self.published_shards,
                )

    def is_shard_published(self, shard_id: str) -> bool:
        with self._lock:
            return str(shard_id) in self.published_shards

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "completed_conversion_groups": len(self.completed_conversions),
                "published_shards": len(self.published_shards),
            }


class StorageAdmissionController:
    """
    Thread-Safe Committed-Budget & Claim-Release Storage Admission Controller (App. K.6, Fig. 70).

    Combines:
      1. Committed-budget storage admission:
             `resident_bytes + pending_bytes + requested_bytes + output_headroom_bytes <= storage_budget_bytes`
      2. Reference-counted consumer claims (`reserve_and_claim`, `mark_input_resident`,
         `release_consumer_claim`, `abort_consumer_claims`): retains shared input videos until
         the LAST consumer episode uploads its outputs and releases its claim, then reclaims space
         and lifts backpressure.
      3. Backwards-compatible count-based HWM/LWM hysteresis (`high_watermark`, `low_watermark`,
         `backlog`, `is_throttled`, `can_admit`, `on_enqueue`, `on_dequeue`, `status`).
    """

    def __init__(
        self,
        high_watermark: int = 64,
        low_watermark: int = 16,
        storage_budget_bytes: Optional[int] = None,
        default_output_headroom_bytes: int = 0,
    ) -> None:
        if low_watermark < 0 or high_watermark <= 0 or low_watermark >= high_watermark:
            raise ValueError(
                f"Require 0 <= low_watermark ({low_watermark}) < high_watermark ({high_watermark})."
            )
        if storage_budget_bytes is not None and int(storage_budget_bytes) <= 0:
            raise ValueError(f"storage_budget_bytes must be positive, got {storage_budget_bytes}")

        self._lock = threading.RLock()
        self.high_watermark = int(high_watermark)
        self.low_watermark = int(low_watermark)
        self.storage_budget_bytes: Optional[int] = (
            int(storage_budget_bytes) if storage_budget_bytes is not None else None
        )
        self.default_output_headroom_bytes = max(0, int(default_output_headroom_bytes))

        # Count-based backlog & hysteresis state
        self._backlog: int = 0
        self._is_throttled: bool = False
        self.total_admitted: int = 0
        self.total_throttled: int = 0

        # Committed-budget & reference-counted claim state (App. K.6 Fig. 70)
        self._resident_bytes: int = 0
        self._pending_bytes: int = 0
        self._output_headroom_bytes: int = 0
        self._input_sizes: Dict[str, int] = {}
        self._input_headrooms: Dict[str, int] = {}
        self._input_state: Dict[str, Literal["pending", "resident"]] = {}
        self._claims: Dict[str, Set[str]] = {}
        self.total_reclaimed_inputs: int = 0
        self.total_reclaimed_bytes: int = 0

    @property
    def backlog(self) -> int:
        with self._lock:
            return self._backlog

    @property
    def is_throttled(self) -> bool:
        with self._lock:
            return self._is_throttled

    @property
    def resident_bytes(self) -> int:
        with self._lock:
            return self._resident_bytes

    @property
    def pending_bytes(self) -> int:
        with self._lock:
            return self._pending_bytes

    @property
    def committed_bytes(self) -> int:
        with self._lock:
            return self._resident_bytes + self._pending_bytes + self._output_headroom_bytes

    def _update_state_locked(self) -> None:
        budget_full = (
            self.storage_budget_bytes is not None
            and (self._resident_bytes + self._pending_bytes + self._output_headroom_bytes)
            >= self.storage_budget_bytes
        )
        if not self._is_throttled and (self._backlog >= self.high_watermark or budget_full):
            self._is_throttled = True
        elif self._is_throttled and (self._backlog <= self.low_watermark and not budget_full):
            self._is_throttled = False

    def can_admit(
        self,
        count: int = 1,
        size_bytes: int = 0,
        output_headroom_bytes: Optional[int] = None,
    ) -> bool:
        with self._lock:
            self._update_state_locked()
            if self._is_throttled:
                return False
            if (self._backlog + int(count)) > self.high_watermark:
                return False
            if self.storage_budget_bytes is not None:
                headroom = (
                    self.default_output_headroom_bytes
                    if output_headroom_bytes is None
                    else max(0, int(output_headroom_bytes))
                )
                projected = (
                    self._resident_bytes
                    + self._pending_bytes
                    + self._output_headroom_bytes
                    + max(0, int(size_bytes))
                    + headroom
                )
                if projected > self.storage_budget_bytes:
                    return False
            return True

    def on_enqueue(
        self,
        count: int = 1,
        size_bytes: int = 0,
        output_headroom_bytes: Optional[int] = None,
    ) -> bool:
        """
        Thread-safe admission check + backlog increment.
        Returns `True` if admitted, or `False` if throttled by storage budget or HWM/LWM hysteresis.
        """
        with self._lock:
            if not self.can_admit(
                count=count,
                size_bytes=size_bytes,
                output_headroom_bytes=output_headroom_bytes,
            ):
                self.total_throttled += int(count)
                self._update_state_locked()
                return False
            self._backlog += int(count)
            self.total_admitted += int(count)
            self._update_state_locked()
            return True

    def on_dequeue(self, count: int = 1) -> None:
        """Thread-safe notification that `count` items have completed preprocessing."""
        with self._lock:
            self._backlog = max(0, self._backlog - int(count))
            self._update_state_locked()

    def reserve_and_claim(
        self,
        input_group_id: str,
        size_bytes: int,
        consumer_ids: Sequence[str],
        output_headroom_bytes: Optional[int] = None,
    ) -> bool:
        """
        App. K.6 Storage-Budget Admission + Shared Input Claim Reservation:
          - If `input_group_id` is already resident/pending, attaches additional consumer claims
            without double-counting its input bytes!
          - Otherwise checks `resident + pending + size_bytes + output_headroom <= storage_budget_bytes`
            and reserves pending space + claims atomically under lock.
        """
        gid = str(input_group_id)
        consumers = {str(c) for c in consumer_ids}
        if not consumers:
            raise ValueError("consumer_ids must be non-empty when reserving an input group.")

        with self._lock:
            if gid in self._claims:
                # Shared input already staged: attach additional consumers with zero extra input bytes
                self._claims[gid].update(consumers)
                return True

            sz = max(0, int(size_bytes))
            headroom = (
                self.default_output_headroom_bytes
                if output_headroom_bytes is None
                else max(0, int(output_headroom_bytes))
            )
            if self.storage_budget_bytes is not None:
                projected = (
                    self._resident_bytes
                    + self._pending_bytes
                    + self._output_headroom_bytes
                    + sz
                    + headroom
                )
                if projected > self.storage_budget_bytes:
                    self.total_throttled += 1
                    self._is_throttled = True
                    return False

            self._pending_bytes += sz
            self._output_headroom_bytes += headroom
            self._input_sizes[gid] = sz
            self._input_headrooms[gid] = headroom
            self._input_state[gid] = "pending"
            self._claims[gid] = consumers
            self._update_state_locked()
            return True

    def mark_input_resident(self, input_group_id: str) -> None:
        """Transitions an admitted input group from `pending` download to `resident` in local cache."""
        gid = str(input_group_id)
        with self._lock:
            if self._input_state.get(gid) == "pending":
                sz = self._input_sizes[gid]
                self._pending_bytes = max(0, self._pending_bytes - sz)
                self._resident_bytes += sz
                self._input_state[gid] = "resident"
                self._update_state_locked()

    def active_claims_count(self, input_group_id: str) -> int:
        with self._lock:
            return len(self._claims.get(str(input_group_id), ()))

    def release_consumer_claim(self, input_group_id: str, consumer_id: str) -> bool:
        """
        Releases a single consumer's claim after its intermediate outputs are uploaded & cleaned up.
        When the LAST consumer releases its claim, immediately reclaims the shared input bytes
        and lifts backpressure. Returns `True` iff the input group was reclaimed.
        """
        gid = str(input_group_id)
        cid = str(consumer_id)
        with self._lock:
            cset = self._claims.get(gid)
            if cset is None:
                return False
            cset.discard(cid)
            if len(cset) > 0:
                return False

            # Last consumer released -> reclaim input & headroom!
            del self._claims[gid]
            sz = self._input_sizes.pop(gid, 0)
            headroom = self._input_headrooms.pop(gid, 0)
            state = self._input_state.pop(gid, "resident")
            if state == "pending":
                self._pending_bytes = max(0, self._pending_bytes - sz)
            else:
                self._resident_bytes = max(0, self._resident_bytes - sz)
            self._output_headroom_bytes = max(0, self._output_headroom_bytes - headroom)
            self.total_reclaimed_inputs += 1
            self.total_reclaimed_bytes += sz
            self._update_state_locked()
            return True

    def abort_consumer_claims(self, consumer_ids: Sequence[str]) -> List[str]:
        """Releases obsolete claims from failed/stopped attempts, reclaiming any orphaned inputs."""
        cids = {str(c) for c in consumer_ids}
        reclaimed: List[str] = []
        with self._lock:
            for gid in list(self._claims.keys()):
                overlap = self._claims[gid].intersection(cids)
                for cid in overlap:
                    if self.release_consumer_claim(gid, cid):
                        reclaimed.append(gid)
        return reclaimed

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "backlog": self._backlog,
                "high_watermark": self.high_watermark,
                "low_watermark": self.low_watermark,
                "is_throttled": self._is_throttled,
                "total_admitted": self.total_admitted,
                "total_throttled": self.total_throttled,
                "storage_budget_bytes": self.storage_budget_bytes,
                "resident_bytes": self._resident_bytes,
                "pending_bytes": self._pending_bytes,
                "output_headroom_bytes": self._output_headroom_bytes,
                "committed_bytes": self._resident_bytes
                + self._pending_bytes
                + self._output_headroom_bytes,
                "active_input_groups": len(self._claims),
                "total_reclaimed_inputs": self.total_reclaimed_inputs,
                "total_reclaimed_bytes": self.total_reclaimed_bytes,
            }


def decode_video_file(
    video_path: Union[str, Path],
    max_frames: Optional[int] = None,
) -> Tuple[torch.Tensor, float]:
    """
    Decodes a real video file from disk into a `[T, 3, H, W]` uint8 RGB tensor and reports FPS.
    Uses PyAV (`av`) first and falls back to OpenCV (`cv2.VideoCapture`).
    """
    p = Path(video_path)
    if not p.exists():
        raise FileNotFoundError(f"Video file does not exist: '{p}'")

    if HAS_PYAV and av is not None:
        container = av.open(str(p))
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 30.0
        frames: List[np.ndarray] = []
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
            if max_frames is not None and len(frames) >= max_frames:
                break
        container.close()
        if not frames:
            raise ValueError(f"Decoded 0 video frames from '{p}'.")
        arr = np.stack(frames, axis=0)  # [T, H, W, 3]
        return torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).contiguous(), fps

    if HAS_CV2 and cv2 is not None:
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open video file '{p}'.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frames = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(bgr[:, :, ::-1].copy())
            if max_frames is not None and len(frames) >= max_frames:
                break
        cap.release()
        if not frames:
            raise ValueError(f"Decoded 0 video frames from '{p}'.")
        arr = np.stack(frames, axis=0)
        return torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).contiguous(), fps

    raise RuntimeError("Neither PyAV (`av`) nor OpenCV (`cv2`) is available to decode video files.")


class ConsumerDrivenIngestionPipeline:
    """
    End-to-End Consumer-Driven Multimodal Data Ingestion Pipeline (Sec. 4.7.3 & App. K.6):
      1. Thread-safe upload queue gated by `StorageAdmissionController` (budget + claims + hysteresis).
      2. Real video file decoding (`av`/`cv2`) + transcoding to 224x320 RGB in `[-1.0, 1.0]`.
      3. Strict SO(3)/SE(3) calibration & SLAM verification (`||R^T R - I||_F <= tol` AND
         `|det(R) - 1.0| <= tol`, rejecting shear & reflection matrices!).
      4. Real `Human1MQuantitativeFilter` QC (computing genuine per-frame `quality_mask`) +
         Flora VLM annotation.
      5. Dual-boundary checkpointing (conversion groups vs shard publication) and atomic promotion
         into `LanceDSColumnarStore`.
    """

    def __init__(
        self,
        store: Optional[LanceDSColumnarStore] = None,
        admission_controller: Optional[StorageAdmissionController] = None,
        flora_engine: Optional[FloraDataEngine] = None,
        video_slicer: Optional[MultiViewVideoSlicer] = None,
        human1m_qc: Optional[Human1MQuantitativeFilter] = None,
        checkpoint_manager: Optional[DualBoundaryCheckpointManager] = None,
        max_workers: int = 4,
        so3_ortho_tol: float = 1e-2,
        so3_det_tol: float = 1e-2,
    ) -> None:
        self.store = store if store is not None else LanceDSColumnarStore()
        self.admission = (
            admission_controller
            if admission_controller is not None
            else StorageAdmissionController(high_watermark=32, low_watermark=8)
        )
        self.flora = flora_engine if flora_engine is not None else FloraDataEngine()
        self.video_slicer = (
            video_slicer
            if video_slicer is not None
            else MultiViewVideoSlicer(target_height=224, target_width=320)
        )
        self.human1m_qc = (
            human1m_qc if human1m_qc is not None else Human1MQuantitativeFilter()
        )
        self.checkpoints = (
            checkpoint_manager
            if checkpoint_manager is not None
            else DualBoundaryCheckpointManager()
        )
        self.max_workers = max(1, int(max_workers))
        self.so3_ortho_tol = float(so3_ortho_tol)
        self.so3_det_tol = float(so3_det_tol)

        self._queue_lock = threading.RLock()
        self._upload_queue: Deque[RawEpisodeUpload] = deque()
        self._rejected_uploads: List[Tuple[str, str]] = []
        self._promoted_episode_ids: List[int] = []

    @property
    def queue_size(self) -> int:
        with self._queue_lock:
            return len(self._upload_queue)

    @staticmethod
    def _estimate_upload_bytes(upload: RawEpisodeUpload) -> int:
        if upload.size_bytes > 0:
            return int(upload.size_bytes)
        total = 0
        for t in (upload.video, upload.state, upload.action):
            if t is not None:
                total += int(t.numel() * t.element_size())
        if upload.video_paths:
            for vp in upload.video_paths:
                p = Path(vp)
                if p.exists():
                    total += int(p.stat().st_size)
        return total

    def submit_upload(self, upload: RawEpisodeUpload) -> bool:
        """
        Submits a `RawEpisodeUpload` to the decoupled ingestion queue if allowed by the
        `StorageAdmissionController` (committed budget + claim reservation + HWM/LWM hysteresis).
        Returns `True` if accepted, `False` if throttled.
        """
        est_bytes = self._estimate_upload_bytes(upload)
        gid = upload.input_group_id or upload.upload_id
        with self._queue_lock:
            # Skip already-converted groups during recovery
            if upload.conversion_group_id and self.checkpoints.is_conversion_complete(
                upload.conversion_group_id
            ):
                return True

            if not self.admission.on_enqueue(1, size_bytes=est_bytes):
                return False

            if not self.admission.reserve_and_claim(
                input_group_id=gid,
                size_bytes=est_bytes,
                consumer_ids=[upload.upload_id],
            ):
                self.admission.on_dequeue(1)
                return False

            self.admission.mark_input_resident(gid)
            self._upload_queue.append(upload)
            return True

    @staticmethod
    def is_valid_so3(
        R: torch.Tensor,
        ortho_tol: float = 1e-2,
        det_tol: float = 1e-2,
    ) -> Tuple[bool, str]:
        """
        Strictly verifies that `R` (`[3, 3]` or `[T, 3, 3]`) lies on SO(3):
          1. Finite entries
          2. Orthogonality: `||R^T R - I_3||_F <= ortho_tol` (rejects shear & scaling matrices!)
          3. Proper rotation: `|det(R) - 1.0| <= det_tol` (rejects reflections with det = -1!)
        """
        r_f = R.float()
        if r_f.shape[-2:] != (3, 3):
            return False, "invalid_rotation_shape"
        if not bool(torch.isfinite(r_f).all().item()):
            return False, "rotation_contains_nan_or_inf"

        eye = torch.eye(3, dtype=torch.float32, device=r_f.device)
        rtr = torch.matmul(r_f.transpose(-1, -2), r_f)
        ortho_err = torch.linalg.norm(rtr - eye, ord="fro", dim=(-2, -1))
        max_ortho_err = float(ortho_err.amax().item())
        if max_ortho_err > float(ortho_tol):
            return False, f"rotation_non_orthogonal_fro_err_{max_ortho_err:.4f}"

        dets = torch.linalg.det(r_f)
        max_det_err = float(torch.abs(dets - 1.0).amax().item())
        if max_det_err > float(det_tol):
            return False, f"rotation_invalid_det_err_{max_det_err:.4f}"

        return True, "ok"

    @classmethod
    def verify_slam_and_calibration(
        cls,
        upload: RawEpisodeUpload,
        ortho_tol: float = 1e-2,
        det_tol: float = 1e-2,
    ) -> Tuple[bool, str]:
        """
        Verifies camera intrinsics `K`, extrinsics `T_cam_base`, and optional SLAM `SE(3)` poses:
          - `K`: shape `(3, 3)`, finite, positive focal lengths `fx > 0, fy > 0`.
          - `camera_extrinsics`: valid `SE(3)` (`R in SO(3)` checking BOTH orthogonality and det=+1,
            plus homogeneous bottom row `[0, 0, 0, 1]`).
          - `slam_poses`: `[T, 4, 4]` finite `SE(3)` poses where every `R_t in SO(3)`.
        """
        if upload.camera_K is not None:
            K = upload.camera_K.float()
            if K.shape != (3, 3) or not bool(torch.isfinite(K).all().item()):
                return False, "invalid_camera_K_shape_or_nan"
            if float(K[0, 0].item()) <= 0.0 or float(K[1, 1].item()) <= 0.0:
                return False, "non_positive_focal_length"

        expected_bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32)

        if upload.camera_extrinsics is not None:
            T_ext = upload.camera_extrinsics.float()
            if T_ext.shape != (4, 4) or not bool(torch.isfinite(T_ext).all().item()):
                return False, "invalid_extrinsics_shape_or_nan"
            ok_so3, reason_so3 = cls.is_valid_so3(
                T_ext[:3, :3], ortho_tol=ortho_tol, det_tol=det_tol
            )
            if not ok_so3:
                return False, f"invalid_extrinsics_{reason_so3}"
            if float(torch.abs(T_ext[3, :] - expected_bottom.to(T_ext.device)).max().item()) > 1e-3:
                return False, "invalid_extrinsics_homogeneous_row"

        if upload.slam_poses is not None:
            poses = upload.slam_poses.float()
            if poses.dim() != 3 or poses.shape[-2:] != (4, 4):
                return False, "invalid_slam_poses_shape"
            if not bool(torch.isfinite(poses).all().item()):
                return False, "slam_poses_contain_nan_or_inf"
            ok_so3, reason_so3 = cls.is_valid_so3(
                poses[:, :3, :3], ortho_tol=ortho_tol, det_tol=det_tol
            )
            if not ok_so3:
                return False, f"slam_poses_{reason_so3}"
            if (
                float(
                    torch.abs(poses[:, 3, :] - expected_bottom.to(poses.device).unsqueeze(0))
                    .max()
                    .item()
                )
                > 1e-3
            ):
                return False, "slam_poses_invalid_homogeneous_row"

        return True, "ok"

    def _decode_or_transcode_video(
        self,
        upload: RawEpisodeUpload,
        t_len: int,
    ) -> Tuple[torch.Tensor, float]:
        """Decodes real video files (via PyAV/cv2) if provided, or transcodes tensor video to 224x320 [-1, 1]."""
        fps = float(upload.fps)
        video = upload.video

        if video is None and upload.video_paths:
            cam_tensors: List[torch.Tensor] = []
            for vp in upload.video_paths:
                frames_u8, decoded_fps = decode_video_file(vp)
                fps = decoded_fps
                cam_tensors.append(frames_u8)
            min_t = min(int(c.shape[0]) for c in cam_tensors)
            video = torch.stack([c[:min_t] for c in cam_tensors], dim=0)  # [N_cam, T, 3, H, W]

        if video is None:
            return torch.zeros((1, t_len, 3, 224, 320), dtype=torch.float32), fps

        v = video
        if v.dim() == 4:
            v = v.unsqueeze(0)  # [1, T, 3, H, W]
        if v.shape[2] != 3 and v.shape[-1] == 3:
            v = v.permute(0, 1, 4, 2, 3).contiguous()

        # Infer scale ONCE over the entire multi-view video tensor!
        v_norm = self.video_slicer.normalize_to_minus_one_one(v, input_range="auto")
        v_resized = self.video_slicer._resize_video_tensor(v_norm.unsqueeze(0)).squeeze(0)
        return v_resized, fps

    def _compute_quality_mask(
        self,
        upload: RawEpisodeUpload,
        state: torch.Tensor,
        action: torch.Tensor,
        t_len: int,
        fps: float,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Computes a genuine per-frame `quality_mask` (`[T]` bool):
          - When Human-1M hand keypoints + SLAM head poses are present: runs real
            `Human1MQuantitativeFilter` (full Table 8 72-frame sliding windows when `T >= 72`,
            or frame-level Table 8 criteria for shorter clips).
          - Otherwise checks finite, non-NaN state/action values (no blind `torch.ones`!).
        """
        finite_s = torch.isfinite(state).all(dim=-1)
        finite_a = torch.isfinite(action).all(dim=-1)
        base_valid = (finite_s & finite_a).bool()

        has_human_kp = (
            upload.left_hand_keypoints_3d is not None
            and upload.right_hand_keypoints_3d is not None
            and upload.slam_poses is not None
        )
        if not has_human_kp:
            return base_valid, {"qc_mode": "finite_kinematics", "qc_pass_rate": float(base_valid.float().mean().item())}

        assert upload.left_hand_keypoints_3d is not None
        assert upload.right_hand_keypoints_3d is not None
        assert upload.slam_poses is not None

        kp_len = min(
            t_len,
            int(upload.slam_poses.shape[0]),
            int(upload.left_hand_keypoints_3d.shape[0]),
            int(upload.right_hand_keypoints_3d.shape[0]),
        )
        poses = upload.slam_poses[:kp_len]
        left_kp = upload.left_hand_keypoints_3d[:kp_len]
        right_kp = upload.right_hand_keypoints_3d[:kp_len]

        if kp_len >= self.human1m_qc.config.window_size:
            qc_res = self.human1m_qc.evaluate_trajectory(
                head_poses_se3=poses,
                left_hand_keypoints_3d=left_kp,
                right_hand_keypoints_3d=right_kp,
                wrist_positions=upload.wrist_positions[:kp_len] if upload.wrist_positions is not None else None,
                hand_visibility_mask=upload.hand_visibility_mask[:kp_len] if upload.hand_visibility_mask is not None else None,
                camera_K=upload.camera_K,
                fps=fps,
                keypoints_frame=upload.keypoints_frame,
            )
            q_mask = torch.zeros(t_len, dtype=torch.bool)
            if qc_res.frame_quality_mask is not None:
                q_mask[:kp_len] = qc_res.frame_quality_mask.cpu()
            q_mask = q_mask & base_valid
            return q_mask, {
                "qc_mode": "human1m_table8_window",
                "qc_pass_rate": qc_res.summary["pass_rate"],
                "qc_summary": qc_res.summary,
            }

        # Shorter clip with hand keypoints + head poses: evaluate all 5 Table 8 criteria per-frame
        if upload.keypoints_frame == "world":
            left_cam = self.human1m_qc.transform_world_keypoints_to_camera(
                left_kp, poses[:, :3, :3], poses[:, :3, 3]
            )
            right_cam = self.human1m_qc.transform_world_keypoints_to_camera(
                right_kp, poses[:, :3, :3], poses[:, :3, 3]
            )
        else:
            left_cam, right_cam = left_kp, right_kp

        fov_ok = self.human1m_qc.check_hands_in_fov(
            left_cam,
            right_cam,
            K=upload.camera_K,
            hand_visibility_mask=upload.hand_visibility_mask[:kp_len] if upload.hand_visibility_mask is not None else None,
        )
        frame_ok = fov_ok.clone()
        if kp_len >= 2:
            hr = self.human1m_qc.compute_so3_rotational_speed_deg_s(poses[:, :3, :3], fps=fps)
            ht = self.human1m_qc.compute_translational_speed_m_s(poses[:, :3, 3], fps=fps)
            wrists = (
                upload.wrist_positions[:kp_len]
                if upload.wrist_positions is not None
                else torch.stack([left_kp[:, 0, :], right_kp[:, 0, :]], dim=1)
            )
            ws = self.human1m_qc.compute_translational_speed_m_s(wrists, fps=fps).amax(dim=-1)
            step_ok = (
                (hr <= self.human1m_qc.config.max_head_rot_speed_deg_s)
                & (ht <= self.human1m_qc.config.max_head_trans_speed_m_s)
                & (ws <= self.human1m_qc.config.max_wrist_trans_speed_m_s)
            )
            frame_ok[1:] = frame_ok[1:] & step_ok

        q_mask = torch.zeros(t_len, dtype=torch.bool)
        q_mask[:kp_len] = frame_ok.cpu()
        q_mask = q_mask & base_valid
        return q_mask, {
            "qc_mode": "human1m_table8_frame",
            "qc_pass_rate": float(q_mask.float().mean().item()),
        }

    def _process_single_upload(self, upload: RawEpisodeUpload) -> Tuple[bool, Dict[str, Any]]:
        """Worker task: SO(3)/SE(3) check -> video decode/transcode -> Human-1M QC -> Flora labeling."""
        calib_ok, reason = self.verify_slam_and_calibration(
            upload, ortho_tol=self.so3_ortho_tol, det_tol=self.so3_det_tol
        )
        if not calib_ok:
            return False, {
                "upload_id": upload.upload_id,
                "input_group_id": upload.input_group_id or upload.upload_id,
                "reason": reason,
            }

        t_len = 16
        if upload.state is not None:
            t_len = int(upload.state.shape[0])
        elif upload.action is not None:
            t_len = int(upload.action.shape[0])
        elif upload.video is not None:
            t_len = int(upload.video.shape[-4] if upload.video.dim() >= 5 else upload.video.shape[0])

        try:
            transcoded_video, video_fps = self._decode_or_transcode_video(upload, t_len=t_len)
        except Exception as exc:
            return False, {
                "upload_id": upload.upload_id,
                "input_group_id": upload.input_group_id or upload.upload_id,
                "reason": f"video_decode_error:{exc}",
            }

        if upload.state is None and upload.action is None and upload.video is None and upload.video_paths:
            t_len = int(transcoded_video.shape[1])

        control_hz = float(upload.control_hz if upload.control_hz is not None else video_fps)

        flora_annotations = self.flora.annotate_episode(
            video=transcoded_video,
            source_fps=video_fps,
            kinematics_fps=control_hz,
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
        quality_mask, qc_info = self._compute_quality_mask(
            upload=upload, state=state, action=action, t_len=t_len, fps=control_hz
        )

        dense_scores = flora_annotations["dense_reward"]["progress_scores"]
        merged_meta = dict(upload.metadata)
        merged_meta.update(
            {
                "upload_id": upload.upload_id,
                "input_group_id": upload.input_group_id or upload.upload_id,
                "video_fps": video_fps,
                "control_hz": control_hz,
                "segments": [s.to_tuple() for s in flora_annotations["segments"]],
                "outcome_reward": flora_annotations["outcome_reward"]["reward"],
                "outcome_verified": flora_annotations["outcome_reward"].get("verified", False),
                "rubric_reward": flora_annotations["rubric_reward"]["aggregate_reward"],
                "final_dense_progress": float(dense_scores[-1].item()) if dense_scores.numel() > 0 else 0.0,
                **qc_info,
            }
        )

        if upload.conversion_group_id:
            self.checkpoints.record_conversion_complete(
                upload.conversion_group_id,
                {"upload_id": upload.upload_id, "num_steps": t_len, "qc_mode": qc_info["qc_mode"]},
            )

        return True, {
            "upload_id": upload.upload_id,
            "input_group_id": upload.input_group_id or upload.upload_id,
            "embodiment": upload.embodiment,
            "instruction": flora_annotations["instruction"],
            "video": transcoded_video,
            "state": state,
            "action": action,
            "quality_mask": quality_mask,
            "video_fps": video_fps,
            "control_hz": control_hz,
            "metadata": merged_meta,
        }

    def process_pending(
        self,
        max_items: Optional[int] = None,
        create_snapshot: bool = True,
        snapshot_tag: str = "ingested",
    ) -> Dict[str, Any]:
        """
        Drains up to `max_items` (or all) uploads from the queue in parallel, releases consumer
        storage claims ONLY after intermediate processing/promotion completes, updates dual-boundary
        checkpoints, and publishes a versioned snapshot into `LanceDSColumnarStore`.
        """
        to_process: List[RawEpisodeUpload] = []
        with self._queue_lock:
            limit = (
                len(self._upload_queue)
                if max_items is None
                else min(int(max_items), len(self._upload_queue))
            )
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
                "checkpoint_summary": self.checkpoints.summary(),
            }

        if self.max_workers > 1 and len(to_process) > 1:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                results = list(pool.map(self._process_single_upload, to_process))
        else:
            results = [self._process_single_upload(u) for u in to_process]

        promoted_count = 0
        rejected_count = 0
        newly_promoted: List[int] = []
        for ok, payload in results:
            gid = str(payload.get("input_group_id", payload.get("upload_id", "")))
            cid = str(payload.get("upload_id", ""))
            if ok:
                ep_id = self.store.add_episode(
                    embodiment=payload["embodiment"],
                    instruction=payload["instruction"],
                    video=payload["video"],
                    state=payload["state"],
                    action=payload["action"],
                    quality_mask=payload["quality_mask"],
                    metadata=payload["metadata"],
                    video_fps=payload["video_fps"],
                    control_hz=payload["control_hz"],
                )
                self._promoted_episode_ids.append(ep_id)
                newly_promoted.append(ep_id)
                promoted_count += 1
            else:
                self._rejected_uploads.append((cid, str(payload["reason"])))
                rejected_count += 1

            # Release consumer claim & decrement backlog ONLY after promotion/cleanup completes!
            self.admission.release_consumer_claim(gid, cid)
            self.admission.on_dequeue(1)

        snap: Optional[DatasetSnapshot] = None
        if create_snapshot:
            snap = self.store.create_snapshot(tag=snapshot_tag)
            self.checkpoints.record_shard_published(
                snap.snapshot_id,
                {"snapshot_id": snap.snapshot_id, "promoted_episodes": newly_promoted},
            )

        return {
            "processed": len(to_process),
            "promoted": promoted_count,
            "rejected": rejected_count,
            "snapshot_id": snap.snapshot_id if snap is not None else None,
            "admission_status": self.admission.status(),
            "checkpoint_summary": self.checkpoints.summary(),
        }
