"""Distributed Online RL Infrastructure, Lance Experience Store & Stateful Recovery (App. F.3, Fig. 48, Tab. 18).

Implements:
- `SharedExperienceBuffer`:
    * Thread-safe prioritized & context-group-indexed experience buffer with monotonic unique
      `record_id` per entry, `O(1)` `OrderedDict` storage/eviction/group buckets (zero `list.remove`),
      and corruption-proof `update_priorities(record_ids, new_priorities)` under concurrent mutations.
    * Native **Lance (`lance>=15.0.0`)** disk persistence (`flush_to_lance`, `load_from_lance`),
      selective columnar reads (`read_columns_from_lance`), and immutable version pinning
      (`pin_version`) per App. F.3 (Fig. 48A).
- `DeltaWeightSync`:
    * Transfers ONLY tuned / changed weights (cutting policy download `30 min -> ~1 min`, Tab. 18).
- `DynamicGPUPoolAllocator`:
    * Dynamic GPU pool allocation alternating `rollout` & `training` on a shared pool while
      overlapping `evaluation` on a dedicated pool (Fig. 48B: `120 -> 80 GPUs`, `~1.6x` throughput).
- `StatefulRLRecoveryManager`:
    * Atomic `os.replace` snapshotting & restoration of learner model weights, optimizer state,
      `SharedExperienceBuffer`, persistent context memory table `m_g`, BOTH CPU and CUDA RNG
      states (`torch.cuda.get_rng_state_all()`), pinned Lance version, AND Fig. 48D 3-way
      record classification on recovery (`reflected`, `discarded`, `eligible`).
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Hashable, Iterable, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn

from groot2.rl.grpo_cps import GRPORolloutTrajectory, PersistentContextMemoryTable

try:
    import lance
    import pyarrow as pa

    _HAS_LANCE = True
except ImportError:  # pragma: no cover
    lance = None  # type: ignore[assignment]
    pa = None  # type: ignore[assignment]
    _HAS_LANCE = False


# =============================================================================
# Helpers for Trajectory & Group Key Serialization (Lance Disk Persistence)
# =============================================================================


def _encode_group_key(group_key: Hashable) -> str:
    if isinstance(group_key, tuple):
        return json.dumps({"__tuple__": list(group_key)})
    return json.dumps(group_key)


def _decode_group_key(raw: str) -> Hashable:
    obj = json.loads(raw)
    if isinstance(obj, dict) and "__tuple__" in obj:
        return tuple(obj["__tuple__"])
    return obj


def _serialize_trajectory_bytes(traj: GRPORolloutTrajectory) -> bytes:
    buf = io.BytesIO()
    torch.save(traj, buf)
    return buf.getvalue()


def _deserialize_trajectory_bytes(raw: bytes) -> GRPORolloutTrajectory:
    buf = io.BytesIO(raw)
    return torch.load(buf, map_location="cpu", weights_only=False)


# =============================================================================
# SharedExperienceBuffer (Monotonic record_id, O(1) Buckets, Native Lance)
# =============================================================================


@dataclass
class PrioritizedTrajectoryEntry:
    """Wrapper around a rollout trajectory with immutable `record_id`, priority, and provenance."""

    trajectory: GRPORolloutTrajectory
    group_key: Hashable
    priority: float = 1.0
    policy_version: int = 0
    record_id: int = 0
    timestamp: float = field(default_factory=time.time)
    consumed_at_step: Optional[int] = None
    status: str = "eligible"  # "eligible" | "reflected" | "discarded"


class SharedExperienceBuffer:
    """Thread-safe Prioritized & Context-Group-Indexed Experience Buffer with Native Lance Backing.

    Fixes & features (App. F.3 Fig. 48A):
      - Assigns an immutable monotonic `record_id` to every pushed trajectory.
      - Uses `OrderedDict[int, PrioritizedTrajectoryEntry]` for O(1) FIFO eviction, O(1)
        group bucket tracking, and O(1) `update_priorities(record_ids, new_priorities)` that
        NEVER corrupts under concurrent push/pull/eviction!
      - Supports native `lance` disk persistence (`flush_to_lance`, `load_from_lance`),
        selective column reads (`read_columns_from_lance`), and immutable dataset version
        pinning (`pin_version`).
    """

    def __init__(
        self,
        max_trajectories: int = 2048,
        min_group_size: int = 2,
        priority_alpha: float = 0.6,
        priority_eps: float = 1e-4,
        lance_uri: Optional[Union[str, Path]] = None,
        auto_flush_lance: bool = False,
    ) -> None:
        self.max_trajectories = max(1, int(max_trajectories))
        self.min_group_size = max(1, int(min_group_size))
        self.priority_alpha = float(priority_alpha)
        self.priority_eps = float(priority_eps)
        self.lance_uri: Optional[Path] = Path(lance_uri) if lance_uri is not None else None
        self.auto_flush_lance = bool(auto_flush_lance)

        self._lock = threading.RLock()
        self._entries_by_id: "OrderedDict[int, PrioritizedTrajectoryEntry]" = OrderedDict()
        self._group_buckets: Dict[Hashable, "OrderedDict[int, PrioritizedTrajectoryEntry]"] = {}
        # Lightweight provenance catalog across all records (active + consumed/evicted) for Fig. 48D recovery
        self._record_provenance: Dict[int, Dict[str, Any]] = {}
        self._flushed_record_ids: Set[int] = set()
        self._pinned_version: Optional[int] = None
        self._next_record_id: int = 1
        self._total_pushed: int = 0
        self._total_pulled: int = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries_by_id)

    @property
    def pinned_version(self) -> Optional[int]:
        with self._lock:
            return self._pinned_version

    @property
    def num_ready_groups(self) -> int:
        with self._lock:
            return sum(
                1 for bucket in self._group_buckets.values() if len(bucket) >= self.min_group_size
            )

    def _evict_oldest_locked(self) -> Optional[PrioritizedTrajectoryEntry]:
        if not self._entries_by_id:
            return None
        rid, evicted = self._entries_by_id.popitem(last=False)
        bucket = self._group_buckets.get(evicted.group_key)
        if bucket is not None:
            bucket.pop(rid, None)
            if not bucket:
                del self._group_buckets[evicted.group_key]
        return evicted

    def get_entry(self, record_id: int) -> Optional[PrioritizedTrajectoryEntry]:
        """Look up an active buffer entry by its immutable `record_id` in O(1)."""
        with self._lock:
            return self._entries_by_id.get(int(record_id))

    def push_trajectory(
        self,
        trajectory: GRPORolloutTrajectory,
        priority: Optional[float] = None,
        policy_version: int = 0,
        record_id: Optional[int] = None,
    ) -> int:
        """Push a rollout trajectory into the buffer and return its unique monotonic `record_id`."""
        with self._lock:
            while len(self._entries_by_id) >= self.max_trajectories:
                self._evict_oldest_locked()

            if record_id is not None:
                rid = int(record_id)
                self._next_record_id = max(self._next_record_id, rid + 1)
            else:
                rid = self._next_record_id
                self._next_record_id += 1

            prio = (
                float(priority)
                if priority is not None
                else (1.0 + abs(float(trajectory.episode_return)))
            )
            entry = PrioritizedTrajectoryEntry(
                trajectory=trajectory,
                group_key=trajectory.group_key,
                priority=max(prio, self.priority_eps),
                policy_version=int(policy_version),
                record_id=rid,
            )
            self._entries_by_id[rid] = entry
            bucket = self._group_buckets.setdefault(trajectory.group_key, OrderedDict())
            bucket[rid] = entry
            self._record_provenance[rid] = {
                "record_id": rid,
                "group_key": trajectory.group_key,
                "policy_version": int(policy_version),
                "consumed_at_step": None,
                "status": "eligible",
            }
            self._total_pushed += 1

        if self.auto_flush_lance and self.lance_uri is not None:
            self.flush_to_lance()
        return rid

    def push_batch(
        self,
        trajectories: Sequence[GRPORolloutTrajectory],
        priorities: Optional[Sequence[float]] = None,
        policy_version: int = 0,
    ) -> List[int]:
        """Push multiple trajectories atomically and return their assigned monotonic `record_id`s."""
        rids: List[int] = []
        with self._lock:
            prev_auto = self.auto_flush_lance
            self.auto_flush_lance = False
            try:
                for i, traj in enumerate(trajectories):
                    p = priorities[i] if priorities is not None else None
                    rids.append(self.push_trajectory(traj, priority=p, policy_version=policy_version))
            finally:
                self.auto_flush_lance = prev_auto
        if self.auto_flush_lance and self.lance_uri is not None:
            self.flush_to_lance()
        return rids

    def pull_ready_groups(
        self,
        min_group_size: Optional[int] = None,
        max_groups: Optional[int] = None,
        consume: bool = True,
        training_step: Optional[int] = None,
        return_record_ids: bool = False,
    ) -> Union[List[GRPORolloutTrajectory], Tuple[List[GRPORolloutTrajectory], List[int]]]:
        """Pull complete context groups `g` with `>= min_group_size` rollouts in O(K)."""
        req_size = self.min_group_size if min_group_size is None else max(1, int(min_group_size))
        pulled: List[GRPORolloutTrajectory] = []
        pulled_ids: List[int] = []

        with self._lock:
            ready_keys = [
                g for g, bucket in self._group_buckets.items() if len(bucket) >= req_size
            ]
            if max_groups is not None:
                ready_keys = ready_keys[: int(max_groups)]

            for g in ready_keys:
                bucket = self._group_buckets[g]
                for rid, entry in list(bucket.items()):
                    pulled.append(entry.trajectory)
                    pulled_ids.append(rid)
                    if consume:
                        self._entries_by_id.pop(rid, None)
                        if training_step is not None:
                            entry.consumed_at_step = int(training_step)
                            if rid in self._record_provenance:
                                self._record_provenance[rid]["consumed_at_step"] = int(training_step)
                if consume:
                    self._total_pulled += len(bucket)
                    del self._group_buckets[g]

        if return_record_ids:
            return pulled, pulled_ids
        return pulled

    def mark_records_consumed(self, record_ids: Sequence[int], step: int) -> None:
        """Record which training step consumed a set of `record_id`s (for Fig. 48D recovery)."""
        with self._lock:
            for rid in record_ids:
                rid_int = int(rid)
                entry = self._entries_by_id.get(rid_int)
                if entry is not None:
                    entry.consumed_at_step = int(step)
                if rid_int in self._record_provenance:
                    self._record_provenance[rid_int]["consumed_at_step"] = int(step)

    def sample_prioritized(
        self,
        batch_size: int,
        beta: float = 0.4,
    ) -> Tuple[List[GRPORolloutTrajectory], torch.Tensor, List[int]]:
        """Sample trajectories with `P(i) ~ p_i^alpha` and return `(trajs, is_weights, record_ids)`."""
        with self._lock:
            entries = list(self._entries_by_id.values())
            N = len(entries)
            if N == 0:
                raise RuntimeError("Cannot sample from empty SharedExperienceBuffer")

            prios = torch.tensor([e.priority for e in entries], dtype=torch.float32).pow(
                self.priority_alpha
            )
            probs = prios / prios.sum().clamp_min(1e-12)

            k = min(int(batch_size), N)
            sampled_pos = torch.multinomial(
                probs, num_samples=k, replacement=(batch_size > N)
            ).tolist()

            sampled_probs = probs[sampled_pos]
            weights = (float(N) * sampled_probs).pow(-float(beta))
            weights = weights / weights.max().clamp(min=1e-8)

            trajs = [entries[pos].trajectory for pos in sampled_pos]
            record_ids = [entries[pos].record_id for pos in sampled_pos]
            return trajs, weights, record_ids

    def update_priorities(
        self,
        record_ids: Sequence[int],
        new_priorities: Sequence[float],
    ) -> int:
        """Safely update priorities strictly by immutable `record_id` (corruption-proof under eviction!).

        Returns the number of still-active records whose priority was updated.
        """
        updated = 0
        with self._lock:
            for rid, p in zip(record_ids, new_priorities):
                entry = self._entries_by_id.get(int(rid))
                if entry is not None:
                    entry.priority = max(float(p), self.priority_eps)
                    updated += 1
        return updated

    # --- Native Lance Disk Persistence & Immutable Version Pinning (App. F.3 Fig. 48A) ---

    def _require_lance(self, lance_uri: Optional[Union[str, Path]]) -> Path:
        if not _HAS_LANCE:
            raise ImportError("Native Lance persistence requires `pylance` (`lance`) and `pyarrow`.")
        uri = Path(lance_uri) if lance_uri is not None else self.lance_uri
        if uri is None:
            raise ValueError("Specify `lance_uri` at construction or as a method argument.")
        return uri

    def flush_to_lance(
        self,
        lance_uri: Optional[Union[str, Path]] = None,
        force_all: bool = False,
    ) -> Optional[int]:
        """Persist unflushed experience records to a native Lance dataset on disk.

        Returns the new immutable Lance dataset version number (or current version if nothing new).
        """
        uri = self._require_lance(lance_uri)
        with self._lock:
            to_write = [
                e
                for rid, e in self._entries_by_id.items()
                if force_all or (rid not in self._flushed_record_ids)
            ]
            if not to_write:
                if uri.exists():
                    return int(lance.dataset(str(uri)).version)
                return None

            table = pa.table(
                {
                    "record_id": pa.array([e.record_id for e in to_write], type=pa.int64()),
                    "group_key": pa.array([_encode_group_key(e.group_key) for e in to_write], type=pa.string()),
                    "task_id": pa.array([str(e.trajectory.task_id) for e in to_write], type=pa.string()),
                    "scene_id": pa.array([str(e.trajectory.scene_id) for e in to_write], type=pa.string()),
                    "seed": pa.array([int(e.trajectory.seed) for e in to_write], type=pa.int64()),
                    "priority": pa.array([float(e.priority) for e in to_write], type=pa.float64()),
                    "policy_version": pa.array([int(e.policy_version) for e in to_write], type=pa.int64()),
                    "episode_return": pa.array([float(e.trajectory.episode_return) for e in to_write], type=pa.float64()),
                    "success": pa.array([bool(e.trajectory.success) for e in to_write], type=pa.bool_()),
                    "length": pa.array([int(e.trajectory.length) for e in to_write], type=pa.int64()),
                    "timestamp": pa.array([float(e.timestamp) for e in to_write], type=pa.float64()),
                    "consumed_at_step": pa.array(
                        [-1 if e.consumed_at_step is None else int(e.consumed_at_step) for e in to_write],
                        type=pa.int64(),
                    ),
                    "status": pa.array([str(e.status) for e in to_write], type=pa.string()),
                    "payload_bytes": pa.array(
                        [_serialize_trajectory_bytes(e.trajectory) for e in to_write],
                        type=pa.large_binary(),
                    ),
                }
            )
            uri.parent.mkdir(parents=True, exist_ok=True)
            mode = "overwrite" if (force_all or not uri.exists()) else "append"
            ds = lance.write_dataset(table, str(uri), mode=mode)
            for e in to_write:
                self._flushed_record_ids.add(e.record_id)
            return int(ds.version)

    def pin_version(
        self,
        version: Optional[int] = None,
        lance_uri: Optional[Union[str, Path]] = None,
    ) -> int:
        """Pin an immutable Lance table version for deterministic training reads (App. F.3)."""
        uri = self._require_lance(lance_uri)
        ds = lance.dataset(str(uri), version=version) if version is not None else lance.dataset(str(uri))
        with self._lock:
            self._pinned_version = int(ds.version)
            return self._pinned_version

    def read_columns_from_lance(
        self,
        columns: Sequence[str],
        version: Optional[int] = None,
        lance_uri: Optional[Union[str, Path]] = None,
    ) -> Any:
        """Selectively read only required columns from a pinned (or latest) Lance dataset version."""
        uri = self._require_lance(lance_uri)
        eff_ver = self._pinned_version if version is None else int(version)
        ds = lance.dataset(str(uri), version=eff_ver) if eff_ver is not None else lance.dataset(str(uri))
        return ds.to_table(columns=list(columns))

    def load_from_lance(
        self,
        lance_uri: Optional[Union[str, Path]] = None,
        version: Optional[int] = None,
        replace: bool = False,
    ) -> int:
        """Reload trajectories from a pinned (or latest) Lance dataset version back into memory."""
        uri = self._require_lance(lance_uri)
        eff_ver = self._pinned_version if version is None else int(version)
        ds = lance.dataset(str(uri), version=eff_ver) if eff_ver is not None else lance.dataset(str(uri))
        tbl = ds.to_table()
        rows = tbl.to_pydict()
        n_rows = len(rows.get("record_id", []))

        with self._lock:
            if replace:
                self._entries_by_id.clear()
                self._group_buckets.clear()
                self._flushed_record_ids.clear()

            loaded = 0
            for i in range(n_rows):
                rid = int(rows["record_id"][i])
                traj = _deserialize_trajectory_bytes(rows["payload_bytes"][i])
                g_key = _decode_group_key(rows["group_key"][i])
                prio = float(rows["priority"][i])
                p_ver = int(rows["policy_version"][i])
                ts = float(rows["timestamp"][i])
                c_step_raw = int(rows["consumed_at_step"][i])
                c_step = None if c_step_raw < 0 else c_step_raw
                status = str(rows["status"][i])

                while len(self._entries_by_id) >= self.max_trajectories and rid not in self._entries_by_id:
                    self._evict_oldest_locked()

                entry = PrioritizedTrajectoryEntry(
                    trajectory=traj,
                    group_key=g_key,
                    priority=max(prio, self.priority_eps),
                    policy_version=p_ver,
                    record_id=rid,
                    timestamp=ts,
                    consumed_at_step=c_step,
                    status=status,
                )
                self._entries_by_id[rid] = entry
                self._group_buckets.setdefault(g_key, OrderedDict())[rid] = entry
                self._record_provenance[rid] = {
                    "record_id": rid,
                    "group_key": g_key,
                    "policy_version": p_ver,
                    "consumed_at_step": c_step,
                    "status": status,
                }
                self._flushed_record_ids.add(rid)
                self._next_record_id = max(self._next_record_id, rid + 1)
                loaded += 1
        return loaded

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "size": len(self._entries_by_id),
                "num_groups": len(self._group_buckets),
                "num_ready_groups": self.num_ready_groups,
                "total_pushed": self._total_pushed,
                "total_pulled": self._total_pulled,
                "next_record_id": self._next_record_id,
                "pinned_lance_version": self._pinned_version,
                "lance_enabled": self.lance_uri is not None and _HAS_LANCE,
            }

    def state_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "max_trajectories": self.max_trajectories,
                "min_group_size": self.min_group_size,
                "priority_alpha": self.priority_alpha,
                "priority_eps": self.priority_eps,
                "entries": list(self._entries_by_id.values()),
                "record_provenance": dict(self._record_provenance),
                "next_record_id": self._next_record_id,
                "total_pushed": self._total_pushed,
                "total_pulled": self._total_pulled,
                "pinned_version": self._pinned_version,
                "lance_uri": str(self.lance_uri) if self.lance_uri is not None else None,
            }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        with self._lock:
            self.max_trajectories = int(state.get("max_trajectories", self.max_trajectories))
            self.min_group_size = int(state.get("min_group_size", self.min_group_size))
            self.priority_alpha = float(state.get("priority_alpha", self.priority_alpha))
            self.priority_eps = float(state.get("priority_eps", self.priority_eps))
            self._total_pushed = int(state.get("total_pushed", 0))
            self._total_pulled = int(state.get("total_pulled", 0))
            self._pinned_version = state.get("pinned_version", self._pinned_version)

            self._entries_by_id.clear()
            self._group_buckets.clear()
            raw_entries: List[PrioritizedTrajectoryEntry] = list(state.get("entries", []))
            next_id = int(state.get("next_record_id", 1))
            for idx, entry in enumerate(raw_entries):
                rid = int(entry.record_id) if getattr(entry, "record_id", 0) > 0 else (idx + 1)
                entry.record_id = rid
                self._entries_by_id[rid] = entry
                self._group_buckets.setdefault(entry.group_key, OrderedDict())[rid] = entry
                next_id = max(next_id, rid + 1)
            self._next_record_id = next_id

            saved_prov = state.get("record_provenance", None)
            if isinstance(saved_prov, dict):
                self._record_provenance = {int(k): dict(v) for k, v in saved_prov.items()}
            else:
                self._record_provenance = {
                    rid: {
                        "record_id": rid,
                        "group_key": e.group_key,
                        "policy_version": e.policy_version,
                        "consumed_at_step": e.consumed_at_step,
                        "status": e.status,
                    }
                    for rid, e in self._entries_by_id.items()
                }


# =============================================================================
# Delta-Weight Synchronization Helper (App. F.3 Fig. 48C & Tab. 18)
# =============================================================================


class DeltaWeightSync:
    """Transfers ONLY tuned/changed weights between learner and rollout workers (App. F.3 Tab. 18).

    Reduces single-robot policy download overhead from `~30 min` (full checkpoint) to `~1 min`
    by sending only trainable / modified parameter tensors (e.g., LoRA adapters or active layers)
    or sparse parameter deltas `W_new - W_ref`.
    """

    @staticmethod
    def extract_delta(
        model: nn.Module,
        reference_state: Optional[Dict[str, torch.Tensor]] = None,
        only_trainable: bool = True,
        atol: float = 0.0,
        policy_version: int = 0,
        as_additive_delta: bool = False,
    ) -> Dict[str, Any]:
        """Extract only tuned or changed parameter tensors onto CPU for fast sync."""
        delta_tensors: Dict[str, torch.Tensor] = {}
        total_params = 0
        transferred_params = 0
        bytes_transferred = 0

        for name, param in model.named_parameters():
            numel = int(param.numel())
            total_params += numel
            if only_trainable and not param.requires_grad:
                continue

            val_cpu = param.detach().cpu()
            if reference_state is not None and name in reference_state:
                ref_cpu = reference_state[name].detach().cpu().to(dtype=val_cpu.dtype)
                diff = val_cpu - ref_cpu
                if atol > 0.0 and float(diff.abs().max().item()) <= atol:
                    continue
                tensor_out = diff if as_additive_delta else val_cpu.clone()
            else:
                tensor_out = val_cpu.clone()

            delta_tensors[name] = tensor_out
            transferred_params += numel
            bytes_transferred += numel * tensor_out.element_size()

        ratio = float(transferred_params) / float(max(total_params, 1))
        return {
            "policy_version": int(policy_version),
            "as_additive_delta": bool(as_additive_delta),
            "tensors": delta_tensors,
            "num_tensors": len(delta_tensors),
            "num_params_transferred": transferred_params,
            "total_params": total_params,
            "transfer_fraction": ratio,
            "bytes_transferred": bytes_transferred,
        }

    @staticmethod
    @torch.no_grad()
    def apply_delta(
        model: nn.Module,
        delta_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Apply a delta-weight payload in-place to a rollout/eval worker model."""
        tensors: Dict[str, torch.Tensor] = delta_payload.get("tensors", {})
        is_additive = bool(delta_payload.get("as_additive_delta", False))
        named_params = dict(model.named_parameters())

        applied = 0
        missing: List[str] = []
        for name, tensor in tensors.items():
            if name not in named_params:
                missing.append(name)
                continue
            p = named_params[name]
            src = tensor.to(device=p.device, dtype=p.dtype)
            if is_additive:
                p.data.add_(src)
            else:
                p.data.copy_(src)
            applied += 1

        return {
            "policy_version": int(delta_payload.get("policy_version", 0)),
            "applied_tensors": applied,
            "missing_keys": missing,
        }

    @staticmethod
    def serialize_delta(delta_payload: Dict[str, Any]) -> bytes:
        buf = io.BytesIO()
        torch.save(delta_payload, buf)
        return buf.getvalue()

    @staticmethod
    def deserialize_delta(raw_bytes: bytes) -> Dict[str, Any]:
        buf = io.BytesIO(raw_bytes)
        return torch.load(buf, map_location="cpu", weights_only=False)


# =============================================================================
# Dynamic GPU Pool Allocator (App. F.3 Fig. 48B)
# =============================================================================


class DynamicGPUPoolAllocator:
    """Dynamic GPU pool manager alternating rollout/training while overlapping eval (App. F.3 Fig. 48B).

    Default configuration mirrors RoboCasa365 GRPO in Fig. 48B:
      - `shared_pool_size = 40` GPUs alternating between `rollout` and `training`
      - `eval_pool_size = 40` GPUs dedicated to `evaluation` overlapping training
      - Total = `80` GPUs (vs `120` static GPUs), cutting 8 rounds + 9 evals from 14.1h -> 8.8h (~1.6x).
    """

    def __init__(
        self,
        total_gpus: int = 80,
        shared_pool_size: int = 40,
        eval_pool_size: int = 40,
    ) -> None:
        if shared_pool_size + eval_pool_size > total_gpus:
            raise ValueError(
                f"shared_pool_size ({shared_pool_size}) + eval_pool_size ({eval_pool_size}) "
                f"exceeds total_gpus ({total_gpus})"
            )
        self._lock = threading.RLock()
        self.total_gpus = int(total_gpus)
        all_ids = list(range(self.total_gpus))
        self._shared_ids: List[int] = all_ids[:shared_pool_size]
        self._eval_ids: List[int] = all_ids[shared_pool_size : shared_pool_size + eval_pool_size]
        self._idle_ids: List[int] = all_ids[shared_pool_size + eval_pool_size :]
        self._active_phase: str = "idle"
        self._assignments: Dict[str, List[int]] = {
            "rollout": [],
            "training": [],
            "evaluation": list(self._eval_ids),
            "idle": list(self._shared_ids) + list(self._idle_ids),
        }

    def allocate_phase(self, phase: str) -> Dict[str, List[int]]:
        """Switch cluster phase dynamically (`rollout_and_eval`, `train_and_eval`, `rollout`, `training`, `eval_only`)."""
        norm = str(phase).strip().lower()
        with self._lock:
            self._active_phase = norm
            if norm == "rollout_and_eval":
                self._assignments = {
                    "rollout": list(self._shared_ids),
                    "training": [],
                    "evaluation": list(self._eval_ids),
                    "idle": list(self._idle_ids),
                }
            elif norm == "train_and_eval":
                self._assignments = {
                    "rollout": [],
                    "training": list(self._shared_ids),
                    "evaluation": list(self._eval_ids),
                    "idle": list(self._idle_ids),
                }
            elif norm == "rollout":
                self._assignments = {
                    "rollout": list(self._shared_ids) + list(self._eval_ids),
                    "training": [],
                    "evaluation": [],
                    "idle": list(self._idle_ids),
                }
            elif norm == "training":
                self._assignments = {
                    "rollout": [],
                    "training": list(self._shared_ids),
                    "evaluation": [],
                    "idle": list(self._eval_ids) + list(self._idle_ids),
                }
            elif norm == "eval_only":
                self._assignments = {
                    "rollout": [],
                    "training": [],
                    "evaluation": list(self._eval_ids),
                    "idle": list(self._shared_ids) + list(self._idle_ids),
                }
            else:
                raise ValueError(f"Unknown cluster phase {phase!r}")
            return {k: list(v) for k, v in self._assignments.items()}

    def reallocate(self, from_role: str, to_role: str, num_gpus: int) -> Dict[str, List[int]]:
        """Dynamically shift `num_gpus` from `from_role` to `to_role` at runtime."""
        n = int(num_gpus)
        with self._lock:
            if from_role not in self._assignments or to_role not in self._assignments:
                raise ValueError(f"Unknown role in reallocate({from_role!r} -> {to_role!r})")
            if n < 0 or n > len(self._assignments[from_role]):
                raise ValueError(
                    f"Cannot move {n} GPUs from {from_role!r} (only {len(self._assignments[from_role])} available)"
                )
            moved = self._assignments[from_role][-n:] if n > 0 else []
            if n > 0:
                del self._assignments[from_role][-n:]
                self._assignments[to_role].extend(moved)
            return {k: list(v) for k, v in self._assignments.items()}

    def pool_summary(self) -> Dict[str, Any]:
        with self._lock:
            active = sum(len(self._assignments[r]) for r in ("rollout", "training", "evaluation"))
            return {
                "phase": self._active_phase,
                "total_gpus": self.total_gpus,
                "active_gpus": active,
                "utilization": float(active) / float(max(self.total_gpus, 1)),
                "counts": {k: len(v) for k, v in self._assignments.items()},
            }


# =============================================================================
# StatefulRLRecoveryManager (CPU + CUDA RNG + Fig. 48D 3-Way Record Classification)
# =============================================================================


@dataclass
class RecordRecoveryClassification:
    """Fig. 48D 3-way record classification on stateful recovery."""

    reflected: List[int] = field(default_factory=list)  # Already reflected in restored checkpoint
    discarded: List[int] = field(default_factory=list)  # Tied to discarded/uncommitted updates
    eligible: List[int] = field(default_factory=list)  # Unused eligible records ready for reuse


class StatefulRLRecoveryManager:
    """Fault-Tolerant Checkpointing & Recovery Manager for Online RL (App. F.3, Fig. 48D).

    Atomically snapshots (`os.replace`) and restores:
      1. Learner policy weights (`model.state_dict()`)
      2. Optimizer state (`optimizer.state_dict()`)
      3. `SharedExperienceBuffer` state + optional pinned Lance version
      4. Persistent context memory table `m_g`
      5. BOTH CPU (`torch.get_rng_state()`) AND CUDA (`torch.cuda.get_rng_state_all()`) RNG states
      6. Fig. 48D 3-way record classification (`reflected`, `discarded`, `eligible`) on recovery
    """

    def __init__(
        self,
        checkpoint_dir: Union[str, Path],
        max_to_keep: int = 3,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.max_to_keep = max(1, int(max_to_keep))

    def _checkpoint_path(self, step: int) -> Path:
        return self.checkpoint_dir / f"rl_state_step_{int(step):08d}.pt"

    def list_checkpoints(self) -> List[Path]:
        return sorted(self.checkpoint_dir.glob("rl_state_step_*.pt"))

    def latest_checkpoint(self) -> Optional[Path]:
        ckpts = self.list_checkpoints()
        return ckpts[-1] if ckpts else None

    @staticmethod
    def classify_records_on_recovery(
        experience_buffer: SharedExperienceBuffer,
        restored_step: int,
        restored_policy_version: Optional[int] = None,
        reflected_record_ids: Optional[Iterable[int]] = None,
        discarded_record_ids: Optional[Iterable[int]] = None,
    ) -> RecordRecoveryClassification:
        """App. F.3 Fig. 48D: 3-way classification of all known records into reflected / discarded / eligible."""
        reflected_set: Set[int] = {int(r) for r in (reflected_record_ids or ())}
        discarded_set: Set[int] = {int(r) for r in (discarded_record_ids or ())}
        result = RecordRecoveryClassification()

        with experience_buffer._lock:
            all_ids = sorted(
                set(experience_buffer._record_provenance.keys())
                | set(experience_buffer._entries_by_id.keys())
            )
            for rid in all_ids:
                prov = experience_buffer._record_provenance.get(rid, {})
                entry = experience_buffer._entries_by_id.get(rid)
                consumed_step = (
                    entry.consumed_at_step
                    if (entry is not None and entry.consumed_at_step is not None)
                    else prov.get("consumed_at_step", None)
                )
                p_ver = (
                    entry.policy_version
                    if entry is not None
                    else int(prov.get("policy_version", 0))
                )

                if rid in reflected_set or (
                    consumed_step is not None and int(consumed_step) <= int(restored_step)
                ):
                    result.reflected.append(rid)
                    status = "reflected"
                elif (
                    rid in discarded_set
                    or (consumed_step is not None and int(consumed_step) > int(restored_step))
                    or (
                        restored_policy_version is not None
                        and p_ver > int(restored_policy_version)
                    )
                ):
                    result.discarded.append(rid)
                    status = "discarded"
                else:
                    result.eligible.append(rid)
                    status = "eligible"

                if entry is not None:
                    entry.status = status
                if rid in experience_buffer._record_provenance:
                    experience_buffer._record_provenance[rid]["status"] = status

        return result

    def save_snapshot(
        self,
        step: int,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        experience_buffer: Optional[SharedExperienceBuffer] = None,
        context_memory: Optional[PersistentContextMemoryTable] = None,
        policy_version: int = 0,
        reflected_record_ids: Optional[Sequence[int]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Atomically save a complete RL training state snapshot (incl. CPU & CUDA RNG states)."""
        target_path = self._checkpoint_path(step)
        tmp_path = target_path.with_suffix(".tmp")

        lance_version: Optional[int] = None
        if experience_buffer is not None and experience_buffer.lance_uri is not None and _HAS_LANCE:
            lance_version = experience_buffer.flush_to_lance()

        cuda_rng_all: Optional[List[torch.Tensor]] = None
        if torch.cuda.is_available():
            cuda_rng_all = [t.detach().cpu() for t in torch.cuda.get_rng_state_all()]

        payload: Dict[str, Any] = {
            "step": int(step),
            "policy_version": int(policy_version),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "experience_buffer_state": (
                experience_buffer.state_dict() if experience_buffer is not None else None
            ),
            "context_memory_state": (
                context_memory.state_dict() if context_memory is not None else None
            ),
            "reflected_record_ids": [int(r) for r in (reflected_record_ids or ())],
            "lance_version": lance_version,
            "torch_rng_state": torch.get_rng_state().cpu(),
            "cuda_rng_state_all": cuda_rng_all,
            "extra_metadata": extra_metadata or {},
        }

        torch.save(payload, tmp_path)
        os.replace(tmp_path, target_path)

        ckpts = self.list_checkpoints()
        while len(ckpts) > self.max_to_keep:
            oldest = ckpts.pop(0)
            if oldest.exists():
                oldest.unlink()

        return target_path

    def restore_snapshot(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        experience_buffer: Optional[SharedExperienceBuffer] = None,
        context_memory: Optional[PersistentContextMemoryTable] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        map_location: Union[str, torch.device] = "cpu",
        discarded_record_ids: Optional[Sequence[int]] = None,
        preserve_live_buffer: bool = False,
    ) -> Dict[str, Any]:
        """Restore learner weights, optimizer, buffer, context memory, CPU+CUDA RNG & 3-way record status."""
        path = Path(checkpoint_path) if checkpoint_path is not None else self.latest_checkpoint()
        if path is None or not path.exists():
            raise FileNotFoundError(f"No RL recovery checkpoint found in {self.checkpoint_dir}")

        payload = torch.load(path, map_location=map_location, weights_only=False)
        model.load_state_dict(payload["model_state_dict"])

        if optimizer is not None and payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])

        if (
            experience_buffer is not None
            and (not preserve_live_buffer)
            and payload.get("experience_buffer_state") is not None
        ):
            experience_buffer.load_state_dict(payload["experience_buffer_state"])

        if context_memory is not None and payload.get("context_memory_state") is not None:
            context_memory.load_state_dict(payload["context_memory_state"])

        # Restore CPU RNG state
        if "torch_rng_state" in payload and payload["torch_rng_state"] is not None:
            rng_state = payload["torch_rng_state"]
            if isinstance(rng_state, torch.Tensor):
                torch.set_rng_state(rng_state.cpu().to(dtype=torch.uint8))

        # Restore CUDA RNG states across all available GPUs
        cuda_restored = False
        cuda_states = payload.get("cuda_rng_state_all", None)
        if cuda_states is not None and torch.cuda.is_available():
            n_avail = torch.cuda.device_count()
            if isinstance(cuda_states, list) and len(cuda_states) >= n_avail:
                torch.cuda.set_rng_state_all(
                    [s.cpu().to(dtype=torch.uint8) for s in cuda_states[:n_avail]]
                )
                cuda_restored = True

        restored_step = int(payload.get("step", 0))
        restored_policy_version = int(payload.get("policy_version", 0))
        classification: Optional[RecordRecoveryClassification] = None
        if experience_buffer is not None:
            classification = self.classify_records_on_recovery(
                experience_buffer=experience_buffer,
                restored_step=restored_step,
                restored_policy_version=restored_policy_version,
                reflected_record_ids=payload.get("reflected_record_ids", ()),
                discarded_record_ids=discarded_record_ids,
            )

        return {
            "step": restored_step,
            "policy_version": restored_policy_version,
            "checkpoint_path": str(path),
            "lance_version": payload.get("lance_version", None),
            "cuda_rng_restored": cuda_restored,
            "record_classification": classification,
            "extra_metadata": payload.get("extra_metadata", {}),
        }
