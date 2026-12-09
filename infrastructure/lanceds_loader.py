"""
LanceDS 3-Table Columnar Dataset Store, Offline Window QC Views, Deterministic Multi-Source
Shard Mixer, and Variable-Length 32k Sequence Packer (Sec. 4.7.2 & App. K.4.3).

Implements:
- LanceDSColumnarStore & DatasetSnapshot:
    * Real disk-backed 3-table columnar storage (`step`, `episode`, `media`) using native `lance`
      when installed, or real PyArrow Parquet files (`step.parquet`, `episode.parquet`, `media.parquet`)
      with packed `state`/`action` columns + schema group-offset metadata.
    * Atomic snapshot commits: writes all 3 tables first (via temp files + `os.replace`) and writes
      `commit_manifest.json` LAST for all-or-nothing snapshot visibility.
    * Real disk reload (`load_snapshot`) and range-selected row-group reads with `pre_buffer=False`
      (explicitly avoiding OS/reader readahead amplification).
- OfflineWindowQCView:
    * Computes per-embodiment normalization stats (`mean, std, min, max, p01, p99`) STRICTLY over
      QC-valid frames (`quality_mask == True`), keyed by `(snapshot_id, embodiment, action_horizon,
      relative_action_mask)`.
    * Enforces fixed window length (`short_episode_policy="skip"` or `"pad"` so DataLoader collation
      never breaks on ragged short episodes).
    * Handles video FPS vs control Hz resampling cleanly.
    * Compresses eligible step indices into consecutive runs (`eligible_runs`) with a content-addressed
      `view_id` hash invariant to cosmetic filter formatting edits.
- DeterministicShardMixer:
    * Per-rank, per-step deterministic seeding with checkpoint `state_dict`/`load_state_dict`,
      optional epoch-free sampling without replacement, and composite sample IDs
      `(dataset_id, trajectory_id, frame_index)`.
- VariableLengthSequencePacker:
    * True First-Fit Decreasing (FFD) bin packing into `max_tokens = 32768`-token rows, emitting
      `cu_seqlens`, `sample_ids` (`segment_ids`), `position_ids`, and varlen block-diagonal masks
      (including GR00T 2 asymmetric video/action block-diagonal attention masks).
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import pyarrow as pa  # type: ignore
    import pyarrow.parquet as pq  # type: ignore

    HAS_PYARROW = True
except Exception:
    pa = None
    pq = None
    HAS_PYARROW = False

try:
    import lance  # type: ignore

    HAS_LANCE = True
except Exception:
    lance = None
    HAS_LANCE = False


def _atomic_write_text(path: Path, text: str) -> None:
    """Writes UTF-8 text atomically via sibling `.tmp` + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _tensor_to_bytes(tensor: torch.Tensor) -> Tuple[bytes, List[int], str]:
    """Serializes a tensor losslessly into contiguous raw bytes, shape, and numpy dtype string."""
    t_cpu = tensor.detach().cpu().contiguous()
    if t_cpu.dtype == torch.bfloat16:
        arr = t_cpu.float().numpy()
    else:
        arr = t_cpu.numpy()
    return arr.tobytes(), list(arr.shape), str(arr.dtype)


def _bytes_to_tensor(raw: bytes, shape: Sequence[int], dtype_str: str) -> torch.Tensor:
    """Reconstructs a tensor from raw bytes, shape, and numpy dtype string."""
    arr = np.frombuffer(raw, dtype=np.dtype(dtype_str)).reshape(tuple(int(d) for d in shape)).copy()
    return torch.from_numpy(arr)


def _canonicalize_callable_source(fn: Optional[Callable[..., Any]]) -> str:
    """
    Produces a cosmetic-invariant canonical AST representation of a filter callable so
    comments and blank lines do not invalidate content-addressed QC view caches (App. K.4.3).
    """
    if fn is None:
        return "default_quality_mask_filter"
    try:
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
        return ast.dump(tree, annotate_fields=True, include_attributes=False)
    except Exception:
        return f"{getattr(fn, '__module__', '')}.{getattr(fn, '__qualname__', repr(fn))}"


@dataclass
class DatasetSnapshot:
    """Immutable commit record for a versioned 3-table LanceDS snapshot."""

    snapshot_id: str
    schema_version: str
    num_episodes: int
    embodiments: List[str]
    episode_ids: List[int]
    metadata: Dict[str, Any] = field(default_factory=dict)
    table_paths: Dict[str, str] = field(default_factory=dict)
    table_versions: Dict[str, int] = field(default_factory=dict)
    total_steps: int = 0


@dataclass
class EmbodimentNormalizationStats:
    """
    Per-embodiment pooled normalization statistics (`mean, std, min, max, p01, p99`)
    keyed by `(snapshot_id, embodiment, action_horizon, relative_action_mask)` per App. K.4.3.
    """

    embodiment: str
    state_mean: torch.Tensor
    state_std: torch.Tensor
    state_q01: torch.Tensor
    state_q99: torch.Tensor
    action_mean: torch.Tensor
    action_std: torch.Tensor
    action_q01: torch.Tensor
    action_q99: torch.Tensor
    state_min: Optional[torch.Tensor] = None
    state_max: Optional[torch.Tensor] = None
    action_min: Optional[torch.Tensor] = None
    action_max: Optional[torch.Tensor] = None
    snapshot_id: str = ""
    action_horizon: int = 0
    relative_action_mask: Tuple[bool, ...] = ()
    num_valid_frames: int = 0

    def __post_init__(self) -> None:
        if self.state_min is None:
            self.state_min = self.state_q01.clone()
        if self.state_max is None:
            self.state_max = self.state_q99.clone()
        if self.action_min is None:
            self.action_min = self.action_q01.clone()
        if self.action_max is None:
            self.action_max = self.action_q99.clone()

    @property
    def state_p01(self) -> torch.Tensor:
        return self.state_q01

    @property
    def state_p99(self) -> torch.Tensor:
        return self.state_q99

    @property
    def action_p01(self) -> torch.Tensor:
        return self.action_q01

    @property
    def action_p99(self) -> torch.Tensor:
        return self.action_q99

    @property
    def stats_key(self) -> Tuple[str, str, int, Tuple[bool, ...]]:
        return (
            self.snapshot_id,
            self.embodiment,
            int(self.action_horizon),
            tuple(self.relative_action_mask),
        )

    def normalize_state(self, state: torch.Tensor, mode: str = "zscore") -> torch.Tensor:
        s = state.float()
        if mode == "quantile":
            q01 = self.state_q01.to(s.device)
            q99 = self.state_q99.to(s.device)
            span = torch.clamp(q99 - q01, min=1e-6)
            return 2.0 * (s - q01) / span - 1.0
        if mode == "minmax":
            assert self.state_min is not None and self.state_max is not None
            lo = self.state_min.to(s.device)
            hi = self.state_max.to(s.device)
            span = torch.clamp(hi - lo, min=1e-6)
            return 2.0 * (s - lo) / span - 1.0
        mean = self.state_mean.to(s.device)
        std = torch.clamp(self.state_std.to(s.device), min=1e-6)
        return (s - mean) / std

    def normalize_action(self, action: torch.Tensor, mode: str = "zscore") -> torch.Tensor:
        a = action.float()
        if mode == "quantile":
            q01 = self.action_q01.to(a.device)
            q99 = self.action_q99.to(a.device)
            span = torch.clamp(q99 - q01, min=1e-6)
            return 2.0 * (a - q01) / span - 1.0
        if mode == "minmax":
            assert self.action_min is not None and self.action_max is not None
            lo = self.action_min.to(a.device)
            hi = self.action_max.to(a.device)
            span = torch.clamp(hi - lo, min=1e-6)
            return 2.0 * (a - lo) / span - 1.0
        mean = self.action_mean.to(a.device)
        std = torch.clamp(self.action_std.to(a.device), min=1e-6)
        return (a - mean) / std

    def unnormalize_action(self, norm_action: torch.Tensor, mode: str = "zscore") -> torch.Tensor:
        na = norm_action.float()
        if mode == "quantile":
            q01 = self.action_q01.to(na.device)
            q99 = self.action_q99.to(na.device)
            span = torch.clamp(q99 - q01, min=1e-6)
            return 0.5 * (na + 1.0) * span + q01
        if mode == "minmax":
            assert self.action_min is not None and self.action_max is not None
            lo = self.action_min.to(na.device)
            hi = self.action_max.to(na.device)
            span = torch.clamp(hi - lo, min=1e-6)
            return 0.5 * (na + 1.0) * span + lo
        mean = self.action_mean.to(na.device)
        std = torch.clamp(self.action_std.to(na.device), min=1e-6)
        return na * std + mean

    def to_dict(self) -> Dict[str, Any]:
        return {
            "embodiment": self.embodiment,
            "snapshot_id": self.snapshot_id,
            "action_horizon": self.action_horizon,
            "relative_action_mask": list(self.relative_action_mask),
            "num_valid_frames": self.num_valid_frames,
            "state_mean": self.state_mean.detach().cpu().tolist(),
            "state_std": self.state_std.detach().cpu().tolist(),
            "state_min": self.state_min.detach().cpu().tolist() if self.state_min is not None else [],
            "state_max": self.state_max.detach().cpu().tolist() if self.state_max is not None else [],
            "state_q01": self.state_q01.detach().cpu().tolist(),
            "state_q99": self.state_q99.detach().cpu().tolist(),
            "action_mean": self.action_mean.detach().cpu().tolist(),
            "action_std": self.action_std.detach().cpu().tolist(),
            "action_min": self.action_min.detach().cpu().tolist() if self.action_min is not None else [],
            "action_max": self.action_max.detach().cpu().tolist() if self.action_max is not None else [],
            "action_q01": self.action_q01.detach().cpu().tolist(),
            "action_q99": self.action_q99.detach().cpu().tolist(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EmbodimentNormalizationStats":
        return cls(
            embodiment=str(data["embodiment"]),
            state_mean=torch.tensor(data["state_mean"], dtype=torch.float32),
            state_std=torch.tensor(data["state_std"], dtype=torch.float32),
            state_q01=torch.tensor(data["state_q01"], dtype=torch.float32),
            state_q99=torch.tensor(data["state_q99"], dtype=torch.float32),
            state_min=torch.tensor(data["state_min"], dtype=torch.float32) if data.get("state_min") else None,
            state_max=torch.tensor(data["state_max"], dtype=torch.float32) if data.get("state_max") else None,
            action_mean=torch.tensor(data["action_mean"], dtype=torch.float32),
            action_std=torch.tensor(data["action_std"], dtype=torch.float32),
            action_q01=torch.tensor(data["action_q01"], dtype=torch.float32),
            action_q99=torch.tensor(data["action_q99"], dtype=torch.float32),
            action_min=torch.tensor(data["action_min"], dtype=torch.float32) if data.get("action_min") else None,
            action_max=torch.tensor(data["action_max"], dtype=torch.float32) if data.get("action_max") else None,
            snapshot_id=str(data.get("snapshot_id", "")),
            action_horizon=int(data.get("action_horizon", 0)),
            relative_action_mask=tuple(bool(x) for x in data.get("relative_action_mask", [])),
            num_valid_frames=int(data.get("num_valid_frames", 0)),
        )


class LanceDSColumnarStore(Dataset):
    """
    Disk-Backed 3-Table Columnar Dataset Store (`step`, `episode`, `media`) per App. K.4.3.

    Architecture:
      1. `step` table: Contiguous per-episode step records with packed `state` and `action`
         columns + schema group-offset metadata (`group_name -> [start, end]`) for order-independent
         name lookup, `quality_mask`, and step-level annotations.
      2. `episode` table: Episode-level metadata, embodiment tag, instruction, step row range
         `[step_start_row, step_end_row)`, `video_fps`, `control_hz`, and group offsets.
      3. `media` table: Multi-camera video payloads keyed by `episode_id`.

    Persistence & Atomic Snapshots:
      - Uses native `lance` datasets (`step.lance`, `episode.lance`, `media.lance`) if `lance` is
        installed; otherwise writes real PyArrow Parquet files (`step.parquet`, `episode.parquet`,
        `media.parquet`) with one row-group per episode so reads select exact row groups with
        `pre_buffer=False` (bypassing readahead amplification).
      - Atomic `commit_manifest.json` is written LAST via `.tmp` + `os.replace`.
      - `load_snapshot(root_dir, snapshot_id)` reconstructs a disk-backed store strictly from disk.
    """

    SCHEMA_VERSION: str = "groot2.lanceds.v2.1"

    def __init__(
        self,
        root_dir: Optional[Union[str, Path]] = None,
        schema_version: str = SCHEMA_VERSION,
        dataset_id: str = "default_dataset",
        prefer_lance: bool = True,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self.schema_version = schema_version
        self.dataset_id = str(dataset_id)
        self._prefer_lance = bool(prefer_lance)

        # In-memory staging columns for newly appended episodes (flushed to disk on snapshot)
        self._columns: Dict[str, List[Any]] = {
            "episode_id": [],
            "embodiment": [],
            "instruction": [],
            "video": [],
            "state": [],
            "action": [],
            "quality_mask": [],
            "metadata": [],
            "video_fps": [],
            "control_hz": [],
            "state_groups": [],
            "action_groups": [],
        }
        # Disk-backed episode index loaded via `load_snapshot()` (zero full-dataset RAM copy!)
        self._disk_episodes: List[Dict[str, Any]] = []
        self._disk_table_paths: Dict[str, Path] = {}
        self._disk_table_versions: Dict[str, int] = {}
        self._disk_backend: Optional[str] = None

        self._snapshots: Dict[str, DatasetSnapshot] = {}
        self._latest_snapshot_id: Optional[str] = None
        self._arrow_tables: Dict[str, Any] = {}

    @property
    def backend_name(self) -> str:
        if self._disk_backend is not None:
            return self._disk_backend
        if HAS_LANCE and self._prefer_lance:
            return "lance"
        if HAS_PYARROW:
            return "pyarrow_parquet"
        return "torch_binary"

    def __len__(self) -> int:
        return len(self._disk_episodes) + len(self._columns["episode_id"])

    def add_episode(
        self,
        episode_id: Optional[int] = None,
        embodiment: str = "YAM",
        instruction: str = "Perform manipulation task.",
        video: Optional[torch.Tensor] = None,
        state: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        quality_mask: Optional[torch.Tensor] = None,
        metadata: Optional[Dict[str, Any]] = None,
        video_fps: float = 30.0,
        control_hz: float = 30.0,
        state_groups: Optional[Dict[str, Tuple[int, int]]] = None,
        action_groups: Optional[Dict[str, Tuple[int, int]]] = None,
    ) -> int:
        """
        Appends a multimodal trajectory episode into the store without mutating raw tensors.
        Supports packed `state`/`action` group offset metadata (e.g. `{"left_ee": (0, 10), ...}`).
        Returns the assigned `episode_id`.
        """
        existing_ids = [int(e["episode_id"]) for e in self._disk_episodes] + [
            int(x) for x in self._columns["episode_id"]
        ]
        if episode_id is None:
            assigned_id = (max(existing_ids) + 1) if existing_ids else 0
        else:
            assigned_id = int(episode_id)

        t_len = 64
        if state is not None:
            t_len = int(state.shape[0])
        elif action is not None:
            t_len = int(action.shape[0])
        elif video is not None:
            t_len = int(video.shape[1] if video.dim() == 5 else video.shape[0])

        if state is None:
            state = torch.zeros((t_len, 32), dtype=torch.float32)
        if action is None:
            action = torch.zeros((t_len, 32), dtype=torch.float32)
        if video is None:
            video = torch.zeros((1, t_len, 3, 28, 40), dtype=torch.float32)
        if quality_mask is None:
            quality_mask = torch.ones(t_len, dtype=torch.bool)

        s_dim = int(state.shape[-1])
        a_dim = int(action.shape[-1])
        s_groups = (
            {str(k): [int(v[0]), int(v[1])] for k, v in state_groups.items()}
            if state_groups is not None
            else {"packed_state": [0, s_dim]}
        )
        a_groups = (
            {str(k): [int(v[0]), int(v[1])] for k, v in action_groups.items()}
            if action_groups is not None
            else {"packed_action": [0, a_dim]}
        )

        meta = dict(metadata or {})
        meta.setdefault("video_fps", float(video_fps))
        meta.setdefault("control_hz", float(control_hz))
        meta.setdefault("state_groups", s_groups)
        meta.setdefault("action_groups", a_groups)

        self._columns["episode_id"].append(assigned_id)
        self._columns["embodiment"].append(str(embodiment))
        self._columns["instruction"].append(str(instruction))
        self._columns["video"].append(video.detach().cpu())
        self._columns["state"].append(state.detach().cpu())
        self._columns["action"].append(action.detach().cpu())
        self._columns["quality_mask"].append(quality_mask.detach().cpu().bool())
        self._columns["metadata"].append(meta)
        self._columns["video_fps"].append(float(video_fps))
        self._columns["control_hz"].append(float(control_hz))
        self._columns["state_groups"].append(s_groups)
        self._columns["action_groups"].append(a_groups)
        return assigned_id

    @staticmethod
    def extract_packed_group(
        packed_tensor: torch.Tensor,
        group_offsets: Dict[str, Sequence[int]],
        group_name: str,
    ) -> torch.Tensor:
        """Order-independent lookup of a named state/action group from a packed column."""
        if group_name not in group_offsets:
            raise KeyError(
                f"Group '{group_name}' not found in schema offsets: {list(group_offsets.keys())}"
            )
        start, end = int(group_offsets[group_name][0]), int(group_offsets[group_name][1])
        return packed_tensor[..., start:end]

    def _collect_all_episodes_for_snapshot(
        self,
        allowed_embs: Optional[set[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Collects episode dictionaries (from disk + in-memory staging) matching optional filter."""
        eps: List[Dict[str, Any]] = []
        for idx in range(len(self)):
            ep = self.get_episode(idx)
            if allowed_embs is None or str(ep["embodiment"]).upper() in allowed_embs:
                eps.append(ep)
        return eps

    def _build_3tables_pyarrow(
        self,
        episodes: Sequence[Dict[str, Any]],
    ) -> Tuple[Any, Any, Any, List[int], int]:
        """
        Builds real PyArrow tables for the 3-table LanceDS format (`step`, `episode`, `media`)
        with contiguous per-episode step blocks and schema-level group-offset metadata.
        """
        assert HAS_PYARROW and pa is not None

        ep_rows: Dict[str, List[Any]] = {
            "episode_id": [],
            "embodiment": [],
            "instruction": [],
            "num_steps": [],
            "step_start_row": [],
            "step_end_row": [],
            "row_group_idx": [],
            "video_fps": [],
            "control_hz": [],
            "state_dim": [],
            "action_dim": [],
            "state_groups_json": [],
            "action_groups_json": [],
            "metadata_json": [],
        }
        media_rows: Dict[str, List[Any]] = {
            "episode_id": [],
            "shape_json": [],
            "dtype": [],
            "video_fps": [],
            "video_bytes": [],
        }
        step_ep_ids: List[int] = []
        step_indices: List[int] = []
        step_states: List[List[float]] = []
        step_actions: List[List[float]] = []
        step_qmasks: List[bool] = []
        step_instructions: List[str] = []
        ep_step_counts: List[int] = []

        schema_state_groups: Dict[str, Any] = {}
        schema_action_groups: Dict[str, Any] = {}

        cursor = 0
        for rg_idx, ep in enumerate(episodes):
            ep_id = int(ep["episode_id"])
            emb = str(ep["embodiment"])
            instr = str(ep["instruction"])
            state_t = ep["state"].detach().cpu().float()
            action_t = ep["action"].detach().cpu().float()
            qmask_t = ep["quality_mask"].detach().cpu().bool()
            video_t = ep["video"].detach().cpu()
            meta = dict(ep.get("metadata") or {})
            v_fps = float(ep.get("video_fps", meta.get("video_fps", 30.0)))
            c_hz = float(ep.get("control_hz", meta.get("control_hz", 30.0)))
            s_groups = ep.get("state_groups", meta.get("state_groups", {"packed_state": [0, int(state_t.shape[-1])]}))
            a_groups = ep.get("action_groups", meta.get("action_groups", {"packed_action": [0, int(action_t.shape[-1])]}))
            schema_state_groups[emb] = s_groups
            schema_action_groups[emb] = a_groups

            t_len = int(state_t.shape[0])
            start_row = cursor
            end_row = cursor + t_len
            cursor = end_row
            ep_step_counts.append(t_len)

            ep_rows["episode_id"].append(ep_id)
            ep_rows["embodiment"].append(emb)
            ep_rows["instruction"].append(instr)
            ep_rows["num_steps"].append(t_len)
            ep_rows["step_start_row"].append(start_row)
            ep_rows["step_end_row"].append(end_row)
            ep_rows["row_group_idx"].append(rg_idx)
            ep_rows["video_fps"].append(v_fps)
            ep_rows["control_hz"].append(c_hz)
            ep_rows["state_dim"].append(int(state_t.shape[-1]))
            ep_rows["action_dim"].append(int(action_t.shape[-1]))
            ep_rows["state_groups_json"].append(json.dumps(s_groups, sort_keys=True))
            ep_rows["action_groups_json"].append(json.dumps(a_groups, sort_keys=True))
            ep_rows["metadata_json"].append(json.dumps(meta, default=str, sort_keys=True))

            v_bytes, v_shape, v_dtype = _tensor_to_bytes(video_t)
            media_rows["episode_id"].append(ep_id)
            media_rows["shape_json"].append(json.dumps(v_shape))
            media_rows["dtype"].append(v_dtype)
            media_rows["video_fps"].append(v_fps)
            media_rows["video_bytes"].append(v_bytes)

            state_list = state_t.tolist()
            action_list = action_t.tolist()
            q_list = qmask_t.tolist()
            for t_i in range(t_len):
                step_ep_ids.append(ep_id)
                step_indices.append(t_i)
                step_states.append(state_list[t_i])
                step_actions.append(action_list[t_i])
                step_qmasks.append(bool(q_list[t_i]))
                step_instructions.append(instr)

        step_schema = pa.schema(
            [
                ("episode_id", pa.int64()),
                ("step_idx", pa.int32()),
                ("state", pa.list_(pa.float32())),
                ("action", pa.list_(pa.float32())),
                ("quality_mask", pa.bool_()),
                ("instruction", pa.string()),
            ],
            metadata={
                b"groot2_schema_version": self.schema_version.encode("utf-8"),
                b"state_groups_by_embodiment": json.dumps(schema_state_groups, sort_keys=True).encode("utf-8"),
                b"action_groups_by_embodiment": json.dumps(schema_action_groups, sort_keys=True).encode("utf-8"),
            },
        )
        step_table = pa.Table.from_pydict(
            {
                "episode_id": step_ep_ids,
                "step_idx": step_indices,
                "state": step_states,
                "action": step_actions,
                "quality_mask": step_qmasks,
                "instruction": step_instructions,
            },
            schema=step_schema,
        )
        episode_table = pa.Table.from_pydict(ep_rows)
        media_table = pa.Table.from_pydict(media_rows)
        return step_table, episode_table, media_table, ep_step_counts, cursor

    def _persist_snapshot_tables(
        self,
        snap_dir: Path,
        episodes: Sequence[Dict[str, Any]],
    ) -> Tuple[Dict[str, str], Dict[str, int], str, int]:
        """
        Writes the 3 tables (`step`, `episode`, `media`) atomically to `snap_dir`.
        Uses native `lance` if installed (recording exact pinned `ds.version` per table),
        else real PyArrow Parquet with 1 row group per episode (enabling exact range/row-group
        reads without readahead amplification).
        """
        snap_dir.mkdir(parents=True, exist_ok=True)

        if HAS_PYARROW and pa is not None and pq is not None:
            step_tbl, ep_tbl, media_tbl, ep_step_counts, total_steps = self._build_3tables_pyarrow(
                episodes
            )
            self._arrow_tables = {"step": step_tbl, "episode": ep_tbl, "media": media_tbl}

            if HAS_LANCE and self._prefer_lance and lance is not None:
                step_path = snap_dir / "step.lance"
                ep_path = snap_dir / "episode.lance"
                media_path = snap_dir / "media.lance"
                step_ds = lance.write_dataset(step_tbl, str(step_path), mode="overwrite")
                ep_ds = lance.write_dataset(ep_tbl, str(ep_path), mode="overwrite")
                media_ds = lance.write_dataset(media_tbl, str(media_path), mode="overwrite")
                return (
                    {
                        "step": str(step_path.relative_to(snap_dir)),
                        "episode": str(ep_path.relative_to(snap_dir)),
                        "media": str(media_path.relative_to(snap_dir)),
                    },
                    {
                        "step": int(getattr(step_ds, "version", 1)),
                        "episode": int(getattr(ep_ds, "version", 1)),
                        "media": int(getattr(media_ds, "version", 1)),
                    },
                    "lance",
                    total_steps,
                )

            # Write Parquet with explicit per-episode row groups for step & media tables so reads
            # seek directly to the target episode row group without scanning the whole shard!
            step_path = snap_dir / "step.parquet"
            ep_path = snap_dir / "episode.parquet"
            media_path = snap_dir / "media.parquet"

            step_tmp = snap_dir / f"step.parquet.tmp.{os.getpid()}"
            with pq.ParquetWriter(str(step_tmp), step_tbl.schema, compression="zstd") as writer:
                offset = 0
                for count in ep_step_counts:
                    if count > 0:
                        writer.write_table(step_tbl.slice(offset, count))
                    offset += count
                if total_steps == 0:
                    writer.write_table(step_tbl)
            os.replace(step_tmp, step_path)

            ep_tmp = snap_dir / f"episode.parquet.tmp.{os.getpid()}"
            pq.write_table(ep_tbl, str(ep_tmp), compression="zstd")
            os.replace(ep_tmp, ep_path)

            media_tmp = snap_dir / f"media.parquet.tmp.{os.getpid()}"
            with pq.ParquetWriter(str(media_tmp), media_tbl.schema, compression="none") as m_writer:
                if media_tbl.num_rows == 0:
                    m_writer.write_table(media_tbl)
                else:
                    for row_i in range(media_tbl.num_rows):
                        m_writer.write_table(media_tbl.slice(row_i, 1))
            os.replace(media_tmp, media_path)

            return (
                {
                    "step": str(step_path.relative_to(snap_dir)),
                    "episode": str(ep_path.relative_to(snap_dir)),
                    "media": str(media_path.relative_to(snap_dir)),
                },
                {"step": 1, "episode": 1, "media": 1},
                "pyarrow_parquet",
                total_steps,
            )

        # Fallback only if neither lance nor pyarrow is installed
        total_steps = sum(int(ep["state"].shape[0]) for ep in episodes)
        step_path = snap_dir / "step.pt"
        ep_path = snap_dir / "episode.pt"
        media_path = snap_dir / "media.pt"
        torch.save(
            [
                {
                    "episode_id": ep["episode_id"],
                    "state": ep["state"].cpu(),
                    "action": ep["action"].cpu(),
                    "quality_mask": ep["quality_mask"].cpu(),
                    "instruction": ep["instruction"],
                }
                for ep in episodes
            ],
            step_path,
        )
        torch.save(
            [
                {
                    "episode_id": ep["episode_id"],
                    "embodiment": ep["embodiment"],
                    "instruction": ep["instruction"],
                    "metadata": ep["metadata"],
                }
                for ep in episodes
            ],
            ep_path,
        )
        torch.save(
            [{"episode_id": ep["episode_id"], "video": ep["video"].cpu()} for ep in episodes],
            media_path,
        )
        return (
            {"step": "step.pt", "episode": "episode.pt", "media": "media.pt"},
            {"step": 1, "episode": 1, "media": 1},
            "torch_binary",
            total_steps,
        )

    def create_snapshot(
        self,
        tag: Optional[str] = None,
        filter_embodiments: Optional[Sequence[str]] = None,
        normalization_stats: Optional[Dict[str, EmbodimentNormalizationStats]] = None,
    ) -> DatasetSnapshot:
        """
        Creates an immutable, versioned 3-table dataset snapshot (`snapshot_id`, `schema_version`).
        When `root_dir` is set, writes `step`, `episode`, and `media` tables FIRST and commits
        `commit_manifest.json` LAST via atomic `os.replace` (App. K.4.3).
        """
        allowed_embs = (
            {str(e).upper() for e in filter_embodiments} if filter_embodiments is not None else None
        )
        selected_eps = self._collect_all_episodes_for_snapshot(allowed_embs)
        ep_ids = [int(ep["episode_id"]) for ep in selected_eps]
        embs_present: List[str] = []
        for ep in selected_eps:
            emb = str(ep["embodiment"])
            if emb not in embs_present:
                embs_present.append(emb)

        digest_input = json.dumps(
            {
                "schema_version": self.schema_version,
                "dataset_id": self.dataset_id,
                "episode_ids": ep_ids,
                "embodiments": embs_present,
                "tag": tag or "",
                "count": len(ep_ids),
            },
            sort_keys=True,
        ).encode("utf-8")
        short_hash = hashlib.sha256(digest_input).hexdigest()[:12]
        snap_id = f"{tag}_{short_hash}" if tag else f"snap_{short_hash}"

        table_paths: Dict[str, str] = {}
        table_versions: Dict[str, int] = {}
        used_backend = self.backend_name
        total_steps = sum(int(ep["state"].shape[0]) for ep in selected_eps)

        if self.root_dir is not None:
            snap_dir = self.root_dir / "snapshots" / snap_id
            table_paths, table_versions, used_backend, total_steps = self._persist_snapshot_tables(
                snap_dir, selected_eps
            )
            manifest = {
                "snapshot_id": snap_id,
                "schema_version": self.schema_version,
                "dataset_id": self.dataset_id,
                "backend": used_backend,
                "num_episodes": len(ep_ids),
                "total_steps": total_steps,
                "embodiments": embs_present,
                "episode_ids": ep_ids,
                "tables": table_paths,
                "table_versions": table_versions,
                "normalization_stats": (
                    {k: v.to_dict() for k, v in normalization_stats.items()}
                    if normalization_stats
                    else {}
                ),
                "metadata": {"backend": used_backend, "tag": tag or "default"},
            }
            manifest_json = json.dumps(manifest, indent=2, sort_keys=True)
            # Atomic commit record written LAST!
            _atomic_write_text(snap_dir / "commit_manifest.json", manifest_json)
            _atomic_write_text(self.root_dir / "latest_commit.json", manifest_json)
            _atomic_write_text(self.root_dir / f"{snap_id}.json", manifest_json)
        elif HAS_PYARROW and len(selected_eps) > 0:
            step_tbl, ep_tbl, media_tbl, _, total_steps = self._build_3tables_pyarrow(selected_eps)
            self._arrow_tables = {"step": step_tbl, "episode": ep_tbl, "media": media_tbl}

        snapshot = DatasetSnapshot(
            snapshot_id=snap_id,
            schema_version=self.schema_version,
            num_episodes=len(ep_ids),
            embodiments=embs_present,
            episode_ids=ep_ids,
            metadata={"backend": used_backend, "tag": tag or "default"},
            table_paths=table_paths,
            table_versions=table_versions,
            total_steps=total_steps,
        )
        self._snapshots[snap_id] = snapshot
        self._latest_snapshot_id = snap_id
        return snapshot

    @classmethod
    def load_snapshot(
        cls,
        root_dir: Union[str, Path],
        snapshot_id: Optional[str] = None,
    ) -> "LanceDSColumnarStore":
        """
        Loads an existing disk-backed 3-table LanceDS snapshot strictly from disk by reading
        its atomic `commit_manifest.json` and indexing the `episode`, `step`, and `media` tables.
        """
        root = Path(root_dir)
        if snapshot_id is None:
            latest_file = root / "latest_commit.json"
            if not latest_file.exists():
                raise FileNotFoundError(f"No latest_commit.json found under '{root}'.")
            manifest = json.loads(latest_file.read_text(encoding="utf-8"))
            snapshot_id = str(manifest["snapshot_id"])
            snap_dir = root / "snapshots" / snapshot_id
        else:
            snap_dir = root / "snapshots" / snapshot_id
            manifest_file = snap_dir / "commit_manifest.json"
            if not manifest_file.exists():
                raise FileNotFoundError(f"No commit_manifest.json found at '{manifest_file}'.")
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

        store = cls(
            root_dir=root,
            schema_version=str(manifest.get("schema_version", cls.SCHEMA_VERSION)),
            dataset_id=str(manifest.get("dataset_id", "default_dataset")),
        )
        backend = str(manifest.get("backend", "pyarrow_parquet"))
        tables_rel = dict(manifest.get("tables", {}))
        table_versions = {k: int(v) for k, v in manifest.get("table_versions", {}).items()}
        store._disk_backend = backend
        store._disk_table_paths = {k: snap_dir / v for k, v in tables_rel.items()}
        store._disk_table_versions = table_versions

        ep_path = store._disk_table_paths["episode"]
        if backend == "lance" and HAS_LANCE and lance is not None:
            ep_ver = table_versions.get("episode")
            ep_ds = lance.dataset(str(ep_path), version=ep_ver) if ep_ver else lance.dataset(str(ep_path))
            ep_tbl = ep_ds.to_table()
            ep_dicts = ep_tbl.to_pylist()
        elif backend == "pyarrow_parquet" and HAS_PYARROW and pq is not None:
            # Explicit `pre_buffer=False, memory_map=False` avoids OS readahead amplification!
            pf = pq.ParquetFile(str(ep_path), pre_buffer=False, memory_map=False)
            ep_dicts = pf.read().to_pylist()
        else:
            ep_dicts = torch.load(ep_path, map_location="cpu", weights_only=False)

        for i, row in enumerate(ep_dicts):
            if isinstance(row, dict):
                row_copy = dict(row)
                row_copy.setdefault("row_group_idx", i)
                store._disk_episodes.append(row_copy)

        snap = DatasetSnapshot(
            snapshot_id=str(manifest["snapshot_id"]),
            schema_version=str(manifest["schema_version"]),
            num_episodes=int(manifest["num_episodes"]),
            embodiments=list(manifest["embodiments"]),
            episode_ids=list(manifest["episode_ids"]),
            metadata=dict(manifest.get("metadata", {})),
            table_paths=tables_rel,
            table_versions=table_versions,
            total_steps=int(manifest.get("total_steps", 0)),
        )
        store._snapshots[snap.snapshot_id] = snap
        store._latest_snapshot_id = snap.snapshot_id
        return store

    def _read_disk_episode(
        self,
        disk_idx: int,
        step_range: Optional[Tuple[int, int]] = None,
        include_video: bool = True,
    ) -> Dict[str, Any]:
        """
        Reads a single episode (or exact `[start_step, end_step)` range) directly from disk
        tables (`step`, `episode`, `media`) using row-group / index range reads with
        `pre_buffer=False` (bypassing OS readahead amplification per App. K.4.3).
        """
        ep_meta = self._disk_episodes[disk_idx]
        ep_id = int(ep_meta["episode_id"])
        rg_idx = int(ep_meta.get("row_group_idx", disk_idx))
        step_start = int(ep_meta.get("step_start_row", 0))
        step_end = int(ep_meta.get("step_end_row", 0))
        backend = self._disk_backend

        step_path = self._disk_table_paths["step"]
        media_path = self._disk_table_paths["media"]

        if backend == "lance" and HAS_LANCE and lance is not None:
            step_ver = self._disk_table_versions.get("step")
            step_ds = (
                lance.dataset(str(step_path), version=step_ver)
                if step_ver
                else lance.dataset(str(step_path))
            )
            lo = step_start + (step_range[0] if step_range else 0)
            hi = min(step_end, step_start + step_range[1]) if step_range else step_end
            row_indices = list(range(lo, hi))
            s_tbl = (
                step_ds.take(row_indices, columns=["state", "action", "quality_mask"])
                if row_indices
                else step_ds.to_table(limit=0)
            )
            state_arr = np.asarray(s_tbl["state"].to_pylist(), dtype=np.float32)
            action_arr = np.asarray(s_tbl["action"].to_pylist(), dtype=np.float32)
            q_arr = np.asarray(s_tbl["quality_mask"].to_pylist(), dtype=np.bool_)
            state_t = torch.from_numpy(state_arr.copy())
            action_t = torch.from_numpy(action_arr.copy())
            qmask_t = torch.from_numpy(q_arr.copy())

            if include_video:
                media_ver = self._disk_table_versions.get("media")
                media_ds = (
                    lance.dataset(str(media_path), version=media_ver)
                    if media_ver
                    else lance.dataset(str(media_path))
                )
                m_row = media_ds.take([rg_idx]).to_pylist()[0]
                video_t = _bytes_to_tensor(
                    m_row["video_bytes"], json.loads(m_row["shape_json"]), m_row["dtype"]
                )
            else:
                video_t = None
        elif backend == "pyarrow_parquet" and HAS_PYARROW and pq is not None:
            # Read ONLY this episode's row group with pre_buffer=False (zero full-table scan!)
            step_pf = pq.ParquetFile(str(step_path), pre_buffer=False, memory_map=False)
            s_tbl = step_pf.read_row_group(rg_idx, columns=["state", "action", "quality_mask"])
            if step_range is not None:
                r0 = max(0, int(step_range[0]))
                r1 = min(s_tbl.num_rows, int(step_range[1]))
                s_tbl = s_tbl.slice(r0, max(0, r1 - r0))
            state_arr = np.asarray(s_tbl["state"].to_pylist(), dtype=np.float32)
            action_arr = np.asarray(s_tbl["action"].to_pylist(), dtype=np.float32)
            q_arr = np.asarray(s_tbl["quality_mask"].to_pylist(), dtype=np.bool_)
            state_t = torch.from_numpy(state_arr.copy())
            action_t = torch.from_numpy(action_arr.copy())
            qmask_t = torch.from_numpy(q_arr.copy())

            if include_video:
                media_pf = pq.ParquetFile(str(media_path), pre_buffer=False, memory_map=False)
                m_row = media_pf.read_row_group(rg_idx).to_pylist()[0]
                video_t = _bytes_to_tensor(
                    m_row["video_bytes"], json.loads(m_row["shape_json"]), m_row["dtype"]
                )
            else:
                video_t = None
        else:
            step_all = torch.load(step_path, map_location="cpu", weights_only=False)
            s_rec = step_all[disk_idx]
            sl = slice(step_range[0], step_range[1]) if step_range else slice(None)
            state_t = s_rec["state"][sl]
            action_t = s_rec["action"][sl]
            qmask_t = s_rec["quality_mask"][sl]
            video_t = (
                torch.load(media_path, map_location="cpu", weights_only=False)[disk_idx]["video"]
                if include_video
                else None
            )

        s_groups = (
            json.loads(ep_meta["state_groups_json"])
            if "state_groups_json" in ep_meta
            else {"packed_state": [0, int(state_t.shape[-1]) if state_t.dim() >= 2 else 0]}
        )
        a_groups = (
            json.loads(ep_meta["action_groups_json"])
            if "action_groups_json" in ep_meta
            else {"packed_action": [0, int(action_t.shape[-1]) if action_t.dim() >= 2 else 0]}
        )
        meta = (
            json.loads(ep_meta["metadata_json"])
            if "metadata_json" in ep_meta
            else dict(ep_meta.get("metadata", {}))
        )
        return {
            "episode_id": ep_id,
            "embodiment": str(ep_meta["embodiment"]),
            "instruction": str(ep_meta["instruction"]),
            "video": video_t,
            "state": state_t,
            "action": action_t,
            "quality_mask": qmask_t,
            "metadata": meta,
            "video_fps": float(ep_meta.get("video_fps", meta.get("video_fps", 30.0))),
            "control_hz": float(ep_meta.get("control_hz", meta.get("control_hz", 30.0))),
            "state_groups": s_groups,
            "action_groups": a_groups,
        }

    def read_step_range(
        self,
        index: int,
        start_step: int,
        end_step: int,
        include_video: bool = False,
    ) -> Dict[str, Any]:
        """Fetches only steps `[start_step, end_step)` for episode row `index`."""
        n_disk = len(self._disk_episodes)
        if index < n_disk:
            return self._read_disk_episode(
                index, step_range=(start_step, end_step), include_video=include_video
            )
        ep = self.get_episode(index)
        out = dict(ep)
        out["state"] = ep["state"][start_step:end_step]
        out["action"] = ep["action"][start_step:end_step]
        out["quality_mask"] = ep["quality_mask"][start_step:end_step]
        if not include_video:
            out["video"] = None
        return out

    def get_snapshot(self, snapshot_id: Optional[str] = None) -> DatasetSnapshot:
        sid = snapshot_id or self._latest_snapshot_id
        if sid is None:
            return self.create_snapshot()
        if sid not in self._snapshots:
            raise KeyError(f"Unknown snapshot_id '{sid}'. Available: {list(self._snapshots.keys())}")
        return self._snapshots[sid]

    def get_episode(self, index: int) -> Dict[str, Any]:
        """Returns the columnar episode dictionary at row `index` (from disk or staging)."""
        n_total = len(self)
        if index < 0:
            index += n_total
        if index < 0 or index >= n_total:
            raise IndexError(f"Episode index {index} out of range [0, {n_total}).")
        n_disk = len(self._disk_episodes)
        if index < n_disk:
            return self._read_disk_episode(index, step_range=None, include_video=True)
        mem_i = index - n_disk
        return {col: vals[mem_i] for col, vals in self._columns.items()}

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.get_episode(index)


class OfflineWindowQCView(Dataset):
    """
    Offline Window-Aware Quality Control & Normalization View (App. K.4.3).

    - Evaluates candidate windows (with optional custom Python `window_filter_fn`) and stores
      eligible start indices compressed as consecutive runs `eligible_runs`.
    - Content-addressed `view_id` hash over `(snapshot_id, canonical_filter_ast, filter_args,
      window_length, stride, min_valid_fraction, short_episode_policy, action_horizon,
      relative_action_mask)`.
    - Computes per-embodiment normalization stats (`mean, std, min, max, p01, p99`) STRICTLY over
      QC-valid frames (`quality_mask == True`), keyed by `(snapshot_id, embodiment, action_horizon,
      relative_action_mask)`.
    - Enforces fixed window length (`short_episode_policy="skip"` or `"pad"`) so DataLoader
      collation never breaks on short episodes.
    - Resamples video cleanly when `video_fps != control_hz` or `T_video != T_control`.
    """

    def __init__(
        self,
        store: LanceDSColumnarStore,
        window_length: int = 16,
        stride: int = 4,
        min_valid_fraction: float = 1.0,
        snapshot_id: Optional[str] = None,
        normalization_mode: str = "zscore",
        short_episode_policy: Literal["skip", "pad"] = "skip",
        action_horizon: Optional[int] = None,
        relative_action_mask: Optional[Sequence[bool]] = None,
        window_filter_fn: Optional[Callable[[Dict[str, Any], int, int], bool]] = None,
        filter_args: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        if short_episode_policy not in ("skip", "pad"):
            raise ValueError(f"short_episode_policy must be 'skip' or 'pad', got {short_episode_policy}")
        self.store = store
        self.window_length = max(1, int(window_length))
        self.stride = max(1, int(stride))
        self.min_valid_fraction = float(min_valid_fraction)
        self.snapshot = store.get_snapshot(snapshot_id)
        self.normalization_mode = normalization_mode
        self.short_episode_policy: Literal["skip", "pad"] = short_episode_policy
        self.action_horizon = int(action_horizon if action_horizon is not None else self.window_length)
        self.relative_action_mask: Tuple[bool, ...] = tuple(
            bool(x) for x in (relative_action_mask or ())
        )
        self.window_filter_fn = window_filter_fn
        self.filter_args = dict(filter_args or {})

        # Content-addressed view ID (invariant to cosmetic whitespace/comment edits in filter code)
        self.view_id: str = self._compute_view_id()

        # Precomputed valid windows & compressed consecutive runs:
        # valid_windows: List[(row_idx, episode_id, start_idx, end_idx)]
        # eligible_runs: List[(row_idx, episode_id, run_start_step, run_count, stride)]
        self.valid_windows: List[Tuple[int, int, int, int]] = []
        self.eligible_runs: List[Tuple[int, int, int, int, int]] = []
        self.normalization_stats: Dict[str, EmbodimentNormalizationStats] = {}
        self.keyed_normalization_stats: Dict[
            Tuple[str, str, int, Tuple[bool, ...]], EmbodimentNormalizationStats
        ] = {}

        self._precompute_windows_and_stats()

    def _compute_view_id(self) -> str:
        payload = {
            "dataset_id": self.store.dataset_id,
            "snapshot_id": self.snapshot.snapshot_id,
            "filter_ast": _canonicalize_callable_source(self.window_filter_fn),
            "filter_args": self.filter_args,
            "window_length": self.window_length,
            "stride": self.stride,
            "min_valid_fraction": round(self.min_valid_fraction, 6),
            "short_episode_policy": self.short_episode_policy,
            "action_horizon": self.action_horizon,
            "relative_action_mask": list(self.relative_action_mask),
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
        return f"qcview_{digest}"

    @staticmethod
    def _compress_to_runs(
        row_idx: int,
        ep_id: int,
        starts: Sequence[int],
        stride: int,
    ) -> List[Tuple[int, int, int, int, int]]:
        """Compresses sorted eligible start indices into consecutive runs `(row_idx, ep_id, start, count, stride)`."""
        if not starts:
            return []
        runs: List[Tuple[int, int, int, int, int]] = []
        run_start = int(starts[0])
        run_count = 1
        prev = run_start
        for s in starts[1:]:
            s_i = int(s)
            if s_i == prev + stride:
                run_count += 1
            else:
                runs.append((row_idx, ep_id, run_start, run_count, stride))
                run_start = s_i
                run_count = 1
            prev = s_i
        runs.append((row_idx, ep_id, run_start, run_count, stride))
        return runs

    def _precompute_windows_and_stats(self) -> None:
        allowed_ep_set = set(self.snapshot.episode_ids)
        valid_states_by_emb: Dict[str, List[torch.Tensor]] = {}
        valid_actions_by_emb: Dict[str, List[torch.Tensor]] = {}

        for row_idx in range(len(self.store)):
            ep = self.store.get_episode(row_idx)
            ep_id = int(ep["episode_id"])
            if ep_id not in allowed_ep_set:
                continue

            emb = str(ep["embodiment"])
            state: torch.Tensor = ep["state"].float()
            action: torch.Tensor = ep["action"].float()
            q_mask: torch.Tensor = ep["quality_mask"].bool()
            total_t = int(state.shape[0])

            # STRICTLY pool normalization stats over QC-valid frames (`quality_mask == True`)!
            if bool(q_mask.any().item()):
                valid_states_by_emb.setdefault(emb, []).append(state[q_mask])
                valid_actions_by_emb.setdefault(emb, []).append(action[q_mask])

            # Fixed window length enforcement: skip or pad short episodes
            if total_t < self.window_length:
                if self.short_episode_policy == "skip":
                    continue
                # "pad" policy: single padded window [0, total_t) -> padded to window_length on read
                win_q = float(q_mask.float().mean().item()) if total_t > 0 else 0.0
                if win_q >= self.min_valid_fraction - 1e-6:
                    if self.window_filter_fn is None or bool(self.window_filter_fn(ep, 0, total_t)):
                        self.valid_windows.append((row_idx, ep_id, 0, total_t))
                        self.eligible_runs.append((row_idx, ep_id, 0, 1, self.stride))
                continue

            ep_starts: List[int] = []
            for start_idx in range(0, total_t - self.window_length + 1, self.stride):
                end_idx = start_idx + self.window_length
                win_q = float(q_mask[start_idx:end_idx].float().mean().item())
                if win_q >= self.min_valid_fraction - 1e-6:
                    if self.window_filter_fn is None or bool(
                        self.window_filter_fn(ep, start_idx, end_idx)
                    ):
                        self.valid_windows.append((row_idx, ep_id, start_idx, end_idx))
                        ep_starts.append(start_idx)

            self.eligible_runs.extend(self._compress_to_runs(row_idx, ep_id, ep_starts, self.stride))

        for emb, s_list in valid_states_by_emb.items():
            all_s = torch.cat(s_list, dim=0)
            all_a = torch.cat(valid_actions_by_emb[emb], dim=0)
            stats = EmbodimentNormalizationStats(
                embodiment=emb,
                state_mean=all_s.mean(dim=0),
                state_std=torch.clamp(all_s.std(dim=0, unbiased=False), min=1e-5),
                state_min=all_s.amin(dim=0),
                state_max=all_s.amax(dim=0),
                state_q01=torch.quantile(all_s, 0.01, dim=0),
                state_q99=torch.quantile(all_s, 0.99, dim=0),
                action_mean=all_a.mean(dim=0),
                action_std=torch.clamp(all_a.std(dim=0, unbiased=False), min=1e-5),
                action_min=all_a.amin(dim=0),
                action_max=all_a.amax(dim=0),
                action_q01=torch.quantile(all_a, 0.01, dim=0),
                action_q99=torch.quantile(all_a, 0.99, dim=0),
                snapshot_id=self.snapshot.snapshot_id,
                action_horizon=self.action_horizon,
                relative_action_mask=self.relative_action_mask,
                num_valid_frames=int(all_s.shape[0]),
            )
            self.normalization_stats[emb] = stats
            self.keyed_normalization_stats[stats.stats_key] = stats

    def get_normalization_stats(
        self,
        embodiment: str,
        action_horizon: Optional[int] = None,
        relative_action_mask: Optional[Sequence[bool]] = None,
    ) -> EmbodimentNormalizationStats:
        """Looks up normalization stats by `(snapshot_id, embodiment, action_horizon, relative_action_mask)`."""
        key = (
            self.snapshot.snapshot_id,
            str(embodiment),
            int(self.action_horizon if action_horizon is None else action_horizon),
            tuple(
                self.relative_action_mask
                if relative_action_mask is None
                else (bool(x) for x in relative_action_mask)
            ),
        )
        if key in self.keyed_normalization_stats:
            return self.keyed_normalization_stats[key]
        return self.normalization_stats[str(embodiment)]

    def get_window_ranges(self) -> List[Tuple[int, int, int]]:
        """Returns precomputed `[episode_id, start_idx, end_idx]` tuples."""
        return [(ep_id, s_idx, e_idx) for (_, ep_id, s_idx, e_idx) in self.valid_windows]

    @staticmethod
    def _resample_video_window(
        video: torch.Tensor,
        s_idx: int,
        e_idx: int,
        target_len: int,
        video_fps: float,
        control_hz: float,
        total_control_steps: int,
    ) -> torch.Tensor:
        """
        Slices video aligned to control window `[s_idx, e_idx)` accounting for `video_fps` vs
        `control_hz`, and edge-pads to `target_len` when `short_episode_policy == 'pad'`.
        """
        is_5d = video.dim() == 5
        vid_t = int(video.shape[1] if is_5d else video.shape[0])
        if vid_t == 0:
            return video

        same_rate = (
            abs(float(video_fps) - float(control_hz)) < 1e-4 and vid_t == total_control_steps
        )
        if same_rate and (e_idx - s_idx) == target_len:
            return video[:, s_idx:e_idx] if is_5d else video[s_idx:e_idx]

        step_indices = torch.arange(s_idx, e_idx, dtype=torch.float32, device=video.device)
        if step_indices.numel() < target_len:
            pad_n = target_len - int(step_indices.numel())
            pad_tail = step_indices[-1:].repeat(pad_n)
            step_indices = torch.cat([step_indices, pad_tail], dim=0)

        t_sec = step_indices / max(float(control_hz), 1e-6)
        vid_indices = torch.clamp(torch.round(t_sec * float(video_fps)).long(), 0, vid_t - 1)
        return video.index_select(dim=1 if is_5d else 0, index=vid_indices)

    def __len__(self) -> int:
        return len(self.valid_windows)

    def __getitem__(self, window_idx: int) -> Dict[str, Any]:
        row_idx, ep_id, s_idx, e_idx = self.valid_windows[window_idx]
        ep = self.store.get_episode(row_idx)
        emb = str(ep["embodiment"])
        stats = self.normalization_stats[emb]
        total_t = int(ep["state"].shape[0])

        raw_state_slice = ep["state"][s_idx:e_idx]
        raw_action_slice = ep["action"][s_idx:e_idx]
        actual_len = int(raw_state_slice.shape[0])
        pad_mask = torch.ones(self.window_length, dtype=torch.bool)

        if actual_len < self.window_length:
            pad_n = self.window_length - actual_len
            raw_state_slice = torch.cat(
                [raw_state_slice, raw_state_slice[-1:].repeat(pad_n, 1)], dim=0
            )
            raw_action_slice = torch.cat(
                [raw_action_slice, raw_action_slice[-1:].repeat(pad_n, 1)], dim=0
            )
            pad_mask[actual_len:] = False

        norm_state = stats.normalize_state(raw_state_slice, mode=self.normalization_mode)
        norm_action = stats.normalize_action(raw_action_slice, mode=self.normalization_mode)

        meta = ep.get("metadata") or {}
        v_fps = float(ep.get("video_fps", meta.get("video_fps", 30.0)))
        c_hz = float(ep.get("control_hz", meta.get("control_hz", 30.0)))
        vid_slice = self._resample_video_window(
            video=ep["video"],
            s_idx=s_idx,
            e_idx=e_idx,
            target_len=self.window_length,
            video_fps=v_fps,
            control_hz=c_hz,
            total_control_steps=total_t,
        )

        return {
            "sample_id": (self.store.dataset_id, ep_id, s_idx),
            "view_id": self.view_id,
            "episode_id": ep_id,
            "start_idx": s_idx,
            "end_idx": s_idx + self.window_length,
            "pad_mask": pad_mask,
            "embodiment": emb,
            "instruction": ep["instruction"],
            "video": vid_slice,
            "state_t0": norm_state[0],
            "state": norm_state,
            "action": norm_action,
            "raw_state": raw_state_slice,
            "raw_action": raw_action_slice,
        }


class DeterministicShardMixer:
    """
    Deterministic Multi-Source Shard Mixer (App. K.4.3).
    Mixes arbitrary dataset sources with per-rank, per-step RNG seeding for exact mid-epoch
    checkpoint resumption, optional sampling without replacement across unequal dataset lengths,
    and composite lineage sample IDs `(dataset_id, trajectory_id, frame_index)`.
    """

    STAGE_DEFAULT_WEIGHTS: Dict[str, Dict[str, float]] = {
        "stage1": {"human_1m": 0.50, "ego4d": 0.30, "panda_70m": 0.20},
        "stage2": {"human_1m": 0.40, "robot_multiview": 0.60},
        "stage3": {"robot_multiview": 0.70, "x_adapt": 0.30},
        "umi_yam_cotrain": {"umi": 0.60, "yam": 0.40},
        # Whitepaper Tab. 11 robot teleoperation sampling shares
        "teleop_tab11": {
            "yam": 0.512,
            "abc_130k": 0.104,
            "sharpa": 0.206,
            "wuji": 0.140,
            "droid": 0.025,
            "g1": 0.013,
        },
    }

    def __init__(
        self,
        sources: Dict[str, Union[Dataset, Sequence[Any]]],
        weights: Optional[Dict[str, float]] = None,
        base_seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        without_replacement: bool = False,
    ) -> None:
        if not sources:
            raise ValueError("`sources` must contain at least one dataset source.")
        self.sources = dict(sources)
        self.source_names = sorted(self.sources.keys())

        if weights is None:
            raw_w = [1.0 for _ in self.source_names]
        else:
            raw_w = [float(weights.get(name, 0.0)) for name in self.source_names]
        total_w = sum(raw_w)
        if total_w <= 0.0:
            raise ValueError(f"Sum of mixing weights must be positive, got {weights}")

        self.probs = torch.tensor([w / total_w for w in raw_w], dtype=torch.float64)
        self.base_seed = int(base_seed)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.without_replacement = bool(without_replacement)
        self._current_step = 0
        self._source_draw_counts: Dict[str, int] = {name: 0 for name in self.source_names}

    @staticmethod
    def compute_step_seed(base_seed: int, rank: int, step: int) -> int:
        """Computes a collision-free deterministic 63-bit seed from `(base_seed, rank, step)`."""
        return int((base_seed + rank * 1_000_003 + step * 9_999_991) & 0x7FFFFFFFFFFFFFFF)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "base_seed": self.base_seed,
            "rank": self.rank,
            "world_size": self.world_size,
            "current_step": self._current_step,
            "source_names": self.source_names,
            "probs": self.probs.tolist(),
            "without_replacement": self.without_replacement,
            "source_draw_counts": dict(self._source_draw_counts),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.base_seed = int(state.get("base_seed", self.base_seed))
        self.rank = int(state.get("rank", self.rank))
        self.world_size = int(state.get("world_size", self.world_size))
        self._current_step = int(state.get("current_step", 0))
        self.without_replacement = bool(state.get("without_replacement", self.without_replacement))
        counts = state.get("source_draw_counts")
        if isinstance(counts, dict):
            self._source_draw_counts = {name: int(counts.get(name, 0)) for name in self.source_names}

    def _draw_index_without_replacement(self, src_name: str, draw_idx: int, n_items: int) -> int:
        """Deterministic epoch-free permutation index for sampling without replacement."""
        epoch = draw_idx // n_items
        pos = draw_idx % n_items
        src_salt = int(hashlib.sha256(src_name.encode("utf-8")).hexdigest()[:8], 16)
        seed = self.compute_step_seed(self.base_seed ^ src_salt, self.rank, epoch)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        perm = torch.randperm(n_items, generator=gen)
        return int(perm[pos].item())

    def sample_at_step(self, step: int) -> Tuple[str, int, Any]:
        """
        Deterministically samples `(source_name, item_idx, item)` for `(self.rank, step)`.
        """
        seed = self.compute_step_seed(self.base_seed, self.rank, step)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)

        src_idx = int(torch.multinomial(self.probs, num_samples=1, replacement=True, generator=gen).item())
        src_name = self.source_names[src_idx]
        dataset = self.sources[src_name]
        n_items = len(dataset)
        if n_items == 0:
            raise ValueError(f"Source dataset '{src_name}' is empty.")

        if self.without_replacement:
            draw_idx = self._source_draw_counts[src_name]
            self._source_draw_counts[src_name] = draw_idx + 1
            item_idx = self._draw_index_without_replacement(src_name, draw_idx, n_items)
        else:
            item_idx = int(torch.randint(low=0, high=n_items, size=(1,), generator=gen).item())
        return src_name, item_idx, dataset[item_idx]

    def sample_batch(self, batch_size: int, step: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Deterministically samples a batch of `batch_size` items at `step` (or advances internal step counter).
        """
        use_step = self._current_step if step is None else int(step)
        batch: List[Dict[str, Any]] = []
        for b_i in range(batch_size):
            sub_step = use_step * batch_size + b_i
            src_name, item_idx, item = self.sample_at_step(sub_step)
            if isinstance(item, dict):
                enriched = dict(item)
                enriched["source_name"] = src_name
                enriched["source_item_idx"] = item_idx
                enriched.setdefault(
                    "sample_id",
                    (src_name, int(enriched.get("episode_id", item_idx)), int(enriched.get("start_idx", 0))),
                )
                batch.append(enriched)
            else:
                batch.append(
                    {
                        "data": item,
                        "source_name": src_name,
                        "source_item_idx": item_idx,
                        "sample_id": (src_name, item_idx, 0),
                    }
                )

        if step is None:
            self._current_step += 1
        else:
            self._current_step = int(step) + 1
        return batch


@dataclass
class PackedSequenceBatch:
    """
    Packed variable-length multimodal token batch up to `max_tokens = 32768` (App. K.4.3).
    Directly exposes `cu_seqlens`, `sample_ids` (`segment_ids`), `position_ids`, `max_seqlen`,
    and optional `is_action_mask` for `GR00T2DiTBackbone` varlen block-diagonal attention!
    """

    packed_tokens: torch.Tensor  # [1, N_packed, D] or [N_packed]
    segment_ids: torch.Tensor  # [N_packed] sample IDs (0..M-1, -1 for optional pad)
    position_ids: torch.Tensor  # [N_packed] intra-sequence local position indices
    cu_seqlens: torch.Tensor  # [M + 1] int32 cumulative sequence lengths (FlashAttn / DiT varlen)
    sequence_lengths: List[int]
    num_packed_tokens: int
    max_tokens: int
    original_indices: List[int] = field(default_factory=list)
    is_action_mask: Optional[torch.Tensor] = None  # [N_packed] bool (True for action tokens, False for video/state)

    @property
    def sample_ids(self) -> torch.Tensor:
        """Alias of `segment_ids` matching `GR00T2DiTBackbone` varlen attention naming."""
        return self.segment_ids

    @property
    def max_seqlen(self) -> int:
        return max(self.sequence_lengths) if self.sequence_lengths else 0

    @property
    def occupancy(self) -> float:
        return float(self.num_packed_tokens) / float(max(self.max_tokens, 1))

    def to_dit_varlen_kwargs(self, device: Optional[torch.device] = None) -> Dict[str, Any]:
        """Returns metadata dictionary directly consumable by `GR00T2DiTBackbone` varlen attention."""
        dev = device or self.packed_tokens.device
        return {
            "cu_seqlens": self.cu_seqlens.to(device=dev),
            "sample_ids": self.segment_ids.to(device=dev),
            "position_ids": self.position_ids.to(device=dev),
            "max_seqlen": self.max_seqlen,
            "attention_mask": self.build_block_diagonal_mask(device=dev),
        }

    def build_block_diagonal_mask(
        self,
        device: Optional[torch.device] = None,
        asymmetric_video_action: bool = False,
    ) -> torch.Tensor:
        """
        Materializes the `[N_packed, N_packed]` boolean block-diagonal attention mask where
        token `i` attends to token `j` iff both belong to the same packed sample
        (`sample_ids[i] == sample_ids[j] >= 0`).

        When `asymmetric_video_action=True` and `self.is_action_mask` is set, also enforces
        GR00T 2's Sec. 2 asymmetric rule within each packed sample: video+state queries do NOT
        attend to noisy action keys, while action queries attend to all video+state+action keys
        of their own sample.
        """
        seg = self.segment_ids.to(device=device) if device is not None else self.segment_ids
        valid = seg >= 0
        same_seq = seg.unsqueeze(1) == seg.unsqueeze(0)
        mask = same_seq & valid.unsqueeze(1) & valid.unsqueeze(0)

        if asymmetric_video_action and self.is_action_mask is not None:
            act = self.is_action_mask.to(device=mask.device).bool()
            # Query i is video/state (~act[i]) AND key j is action (act[j]) -> forbidden!
            forbidden = (~act).unsqueeze(1) & act.unsqueeze(0)
            mask = mask & (~forbidden)
        return mask


class VariableLengthSequencePacker:
    """
    True First-Fit Decreasing (FFD) Variable-Length Sequence Packer (App. K.4.3).

    Sorts input sequences by length descending to achieve true First-Fit Decreasing bin
    assignment into `max_tokens = 32768`-token rows (eliminating wasted bins and maximizing
    token occupancy), and emits `cu_seqlens`, `sample_ids`, `position_ids`, and block-diagonal
    attention masks directly consumable by `GR00T2DiTBackbone`.
    """

    def __init__(
        self,
        max_tokens: int = 32768,
        sort_descending: bool = True,
        preserve_intra_bin_order: bool = True,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        self.max_tokens = int(max_tokens)
        self.sort_descending = bool(sort_descending)
        self.preserve_intra_bin_order = bool(preserve_intra_bin_order)

    def pack_sequences(
        self,
        sequences: Sequence[torch.Tensor],
        pad_to_max_tokens: bool = False,
        action_masks: Optional[Sequence[torch.Tensor]] = None,
    ) -> List[PackedSequenceBatch]:
        """
        Packs variable-length token tensors (`[L_i, D]` or `[L_i]`) via First-Fit Decreasing
        into `PackedSequenceBatch` rows, each containing at most `self.max_tokens` tokens.
        """
        if not sequences:
            return []

        items: List[Tuple[int, torch.Tensor, Optional[torch.Tensor]]] = []
        for idx, seq in enumerate(sequences):
            if seq.dim() == 3 and seq.shape[0] == 1:
                seq = seq.squeeze(0)
            seq_len = int(seq.shape[0])
            if seq_len == 0:
                continue
            a_mask = action_masks[idx] if action_masks is not None else None
            if seq_len > self.max_tokens:
                seq = seq[: self.max_tokens]
                if a_mask is not None:
                    a_mask = a_mask[: self.max_tokens]
            items.append((idx, seq, a_mask))

        if not items:
            return []

        # True First-Fit Decreasing: assign longest sequences first!
        ordered_for_ffd = (
            sorted(items, key=lambda x: (-int(x[1].shape[0]), x[0]))
            if self.sort_descending
            else items
        )

        bins: List[List[Tuple[int, torch.Tensor, Optional[torch.Tensor]]]] = []
        bin_counts: List[int] = []

        for orig_idx, seq, a_mask in ordered_for_ffd:
            seq_len = int(seq.shape[0])
            placed = False
            for b_idx, cur_count in enumerate(bin_counts):
                if cur_count + seq_len <= self.max_tokens:
                    bins[b_idx].append((orig_idx, seq, a_mask))
                    bin_counts[b_idx] += seq_len
                    placed = True
                    break
            if not placed:
                bins.append([(orig_idx, seq, a_mask)])
                bin_counts.append(seq_len)

        packed_batches: List[PackedSequenceBatch] = []
        for bin_items in bins:
            # FFD bin membership is fixed; optionally restore relative input order inside each bin
            if self.preserve_intra_bin_order:
                bin_items = sorted(bin_items, key=lambda x: x[0])

            orig_indices = [x[0] for x in bin_items]
            bin_seqs = [x[1] for x in bin_items]
            bin_amasks = [x[2] for x in bin_items]
            device = bin_seqs[0].device
            lengths = [int(s.shape[0]) for s in bin_seqs]
            total_tok = sum(lengths)

            cat_tokens = torch.cat(bin_seqs, dim=0)
            seg_ids_list: List[torch.Tensor] = []
            pos_ids_list: List[torch.Tensor] = []
            cu = [0]

            for s_i, l_i in enumerate(lengths):
                seg_ids_list.append(torch.full((l_i,), s_i, dtype=torch.long, device=device))
                pos_ids_list.append(torch.arange(l_i, dtype=torch.long, device=device))
                cu.append(cu[-1] + l_i)

            segment_ids = torch.cat(seg_ids_list, dim=0)
            position_ids = torch.cat(pos_ids_list, dim=0)
            cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)

            packed_amask: Optional[torch.Tensor] = None
            if all(m is not None for m in bin_amasks):
                packed_amask = torch.cat(
                    [m.to(device=device).bool().flatten() for m in bin_amasks if m is not None],
                    dim=0,
                )

            if pad_to_max_tokens and total_tok < self.max_tokens:
                pad_len = self.max_tokens - total_tok
                if cat_tokens.dim() == 2:
                    pad_tok = torch.zeros(
                        (pad_len, cat_tokens.shape[1]), dtype=cat_tokens.dtype, device=device
                    )
                else:
                    pad_tok = torch.zeros((pad_len,), dtype=cat_tokens.dtype, device=device)
                cat_tokens = torch.cat([cat_tokens, pad_tok], dim=0)
                segment_ids = torch.cat(
                    [segment_ids, torch.full((pad_len,), -1, dtype=torch.long, device=device)], dim=0
                )
                position_ids = torch.cat(
                    [position_ids, torch.zeros((pad_len,), dtype=torch.long, device=device)], dim=0
                )
                if packed_amask is not None:
                    packed_amask = torch.cat(
                        [packed_amask, torch.zeros((pad_len,), dtype=torch.bool, device=device)],
                        dim=0,
                    )

            if cat_tokens.dim() == 2:
                cat_tokens = cat_tokens.unsqueeze(0)  # [1, N_packed, D]

            packed_batches.append(
                PackedSequenceBatch(
                    packed_tokens=cat_tokens,
                    segment_ids=segment_ids,
                    position_ids=position_ids,
                    cu_seqlens=cu_seqlens,
                    sequence_lengths=lengths,
                    num_packed_tokens=total_tok,
                    max_tokens=self.max_tokens,
                    original_indices=orig_indices,
                    is_action_mask=packed_amask,
                )
            )

        return packed_batches
