"""Distributed Online RL Infrastructure (Appendix K.3).

Implements:
- `SharedExperienceBuffer`:
    Thread/process-safe prioritized and context-group-indexed experience buffer supporting
    asynchronous rollout actors pushing trajectories and learner workers pulling complete
    context groups g (for Context-Memory GRPO) or prioritized batches (for Residual SAC).
- `StatefulRLRecoveryManager`:
    Fault-tolerant checkpointing and recovery manager that atomically snapshots and restores
    learner model weights, optimizer states, `SharedExperienceBuffer`, and the persistent
    context memory table m_g.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from groot2.rl.grpo_cps import GRPORolloutTrajectory, PersistentContextMemoryTable


@dataclass
class PrioritizedTrajectoryEntry:
    """Wrapper around a rollout trajectory with priority metadata and arrival timestamp."""

    trajectory: GRPORolloutTrajectory
    group_key: Hashable
    priority: float = 1.0
    policy_version: int = 0
    timestamp: float = field(default_factory=time.time)


class SharedExperienceBuffer:
    """Thread-safe Prioritized & Context-Group-Indexed Experience Buffer (Sec. K.3).

    Supports two concurrent access patterns required by GR00T 2 Online RL:
    1. Group-indexed pulling (`pull_ready_groups`) for GRPO-CPS: waits until a context
       group `g = (task_id, scene_id, seed_bucket)` accumulates at least `min_group_size`
       rollouts (`N_g`), then pops the complete group for leave-one-out advantage calculation.
    2. Priority-weighted sampling (`sample_prioritized`) for asynchronous replay / self-imitation.
    """

    def __init__(
        self,
        max_trajectories: int = 2048,
        min_group_size: int = 2,
        priority_alpha: float = 0.6,
        priority_eps: float = 1e-4,
    ) -> None:
        self.max_trajectories = int(max_trajectories)
        self.min_group_size = max(1, int(min_group_size))
        self.priority_alpha = float(priority_alpha)
        self.priority_eps = float(priority_eps)

        self._lock = threading.RLock()
        self._entries: List[PrioritizedTrajectoryEntry] = []
        self._group_buckets: Dict[Hashable, List[PrioritizedTrajectoryEntry]] = {}
        self._total_pushed: int = 0
        self._total_pulled: int = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def num_ready_groups(self) -> int:
        with self._lock:
            return sum(
                1 for bucket in self._group_buckets.values() if len(bucket) >= self.min_group_size
            )

    def push_trajectory(
        self,
        trajectory: GRPORolloutTrajectory,
        priority: Optional[float] = None,
        policy_version: int = 0,
    ) -> int:
        """Push a completed rollout trajectory into both the priority store and group bucket."""
        with self._lock:
            if len(self._entries) >= self.max_trajectories:
                evicted = self._entries.pop(0)
                bucket = self._group_buckets.get(evicted.group_key)
                if bucket and evicted in bucket:
                    bucket.remove(evicted)
                    if not bucket:
                        del self._group_buckets[evicted.group_key]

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
            )
            self._entries.append(entry)
            self._group_buckets.setdefault(trajectory.group_key, []).append(entry)
            self._total_pushed += 1
            return len(self._entries)

    def push_batch(
        self,
        trajectories: Sequence[GRPORolloutTrajectory],
        priorities: Optional[Sequence[float]] = None,
        policy_version: int = 0,
    ) -> int:
        """Push multiple trajectories atomically."""
        with self._lock:
            for i, traj in enumerate(trajectories):
                p = priorities[i] if priorities is not None else None
                self.push_trajectory(traj, priority=p, policy_version=policy_version)
            return len(self._entries)

    def pull_ready_groups(
        self,
        min_group_size: Optional[int] = None,
        max_groups: Optional[int] = None,
        consume: bool = True,
    ) -> List[GRPORolloutTrajectory]:
        """Pull all (or up to `max_groups`) context groups g that have >= `min_group_size` rollouts."""
        req_size = self.min_group_size if min_group_size is None else max(1, int(min_group_size))
        pulled: List[GRPORolloutTrajectory] = []

        with self._lock:
            ready_keys = [
                g for g, bucket in self._group_buckets.items() if len(bucket) >= req_size
            ]
            if max_groups is not None:
                ready_keys = ready_keys[: int(max_groups)]

            for g in ready_keys:
                bucket = self._group_buckets[g]
                for entry in bucket:
                    pulled.append(entry.trajectory)
                    if consume and entry in self._entries:
                        self._entries.remove(entry)
                if consume:
                    self._total_pulled += len(bucket)
                    del self._group_buckets[g]

        return pulled

    def sample_prioritized(
        self,
        batch_size: int,
        beta: float = 0.4,
    ) -> Tuple[List[GRPORolloutTrajectory], torch.Tensor, List[int]]:
        """Sample trajectories with probability P(i) ~ p_i^alpha and compute IS weights."""
        with self._lock:
            N = len(self._entries)
            if N == 0:
                raise RuntimeError("Cannot sample from empty SharedExperienceBuffer")

            prios = torch.tensor(
                [e.priority for e in self._entries], dtype=torch.float32
            ).pow(self.priority_alpha)
            probs = prios / prios.sum()

            k = min(int(batch_size), N)
            indices = torch.multinomial(probs, num_samples=k, replacement=(batch_size > N)).tolist()

            sampled_probs = probs[indices]
            weights = (float(N) * sampled_probs).pow(-float(beta))
            weights = weights / weights.max().clamp(min=1e-8)

            trajs = [self._entries[idx].trajectory for idx in indices]
            return trajs, weights, indices

    def update_priorities(
        self,
        indices: Sequence[int],
        new_priorities: Sequence[float],
    ) -> None:
        """Update priorities of sampled entries by index."""
        with self._lock:
            for idx, p in zip(indices, new_priorities):
                if 0 <= idx < len(self._entries):
                    self._entries[idx].priority = max(float(p), self.priority_eps)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "size": len(self._entries),
                "num_groups": len(self._group_buckets),
                "num_ready_groups": self.num_ready_groups,
                "total_pushed": self._total_pushed,
                "total_pulled": self._total_pulled,
            }

    def state_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "max_trajectories": self.max_trajectories,
                "min_group_size": self.min_group_size,
                "priority_alpha": self.priority_alpha,
                "priority_eps": self.priority_eps,
                "entries": list(self._entries),
                "total_pushed": self._total_pushed,
                "total_pulled": self._total_pulled,
            }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        with self._lock:
            self.max_trajectories = int(state.get("max_trajectories", self.max_trajectories))
            self.min_group_size = int(state.get("min_group_size", self.min_group_size))
            self.priority_alpha = float(state.get("priority_alpha", self.priority_alpha))
            self.priority_eps = float(state.get("priority_eps", self.priority_eps))
            self._entries = list(state.get("entries", []))
            self._total_pushed = int(state.get("total_pushed", len(self._entries)))
            self._total_pulled = int(state.get("total_pulled", 0))

            self._group_buckets.clear()
            for entry in self._entries:
                self._group_buckets.setdefault(entry.group_key, []).append(entry)


class StatefulRLRecoveryManager:
    """Fault-Tolerant Checkpointing & Recovery Manager for Online RL (Sec. K.3).

    Atomically snapshots and restores:
    1. Learner policy weights (`model.state_dict()`)
    2. Optimizer state (`optimizer.state_dict()`)
    3. `SharedExperienceBuffer` state (`buffer.state_dict()`)
    4. Persistent context memory table `m_g` (`context_memory.state_dict()`)
    5. Global step counter & RNG state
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
        ckpts = sorted(self.checkpoint_dir.glob("rl_state_step_*.pt"))
        return ckpts

    def latest_checkpoint(self) -> Optional[Path]:
        ckpts = self.list_checkpoints()
        return ckpts[-1] if ckpts else None

    def save_snapshot(
        self,
        step: int,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        experience_buffer: Optional[SharedExperienceBuffer] = None,
        context_memory: Optional[PersistentContextMemoryTable] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Atomically save a complete RL training state snapshot and prune old checkpoints."""
        target_path = self._checkpoint_path(step)
        tmp_path = target_path.with_suffix(".tmp")

        payload: Dict[str, Any] = {
            "step": int(step),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "experience_buffer_state": (
                experience_buffer.state_dict() if experience_buffer is not None else None
            ),
            "context_memory_state": (
                context_memory.state_dict() if context_memory is not None else None
            ),
            "torch_rng_state": torch.get_rng_state(),
            "extra_metadata": extra_metadata or {},
        }

        torch.save(payload, tmp_path)
        os.replace(tmp_path, target_path)

        # Prune older snapshots beyond max_to_keep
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
    ) -> Dict[str, Any]:
        """Restore learner weights, optimizer, experience buffer, and context memory table m_g."""
        path = Path(checkpoint_path) if checkpoint_path is not None else self.latest_checkpoint()
        if path is None or not path.exists():
            raise FileNotFoundError(f"No RL recovery checkpoint found in {self.checkpoint_dir}")

        payload = torch.load(path, map_location=map_location, weights_only=False)
        model.load_state_dict(payload["model_state_dict"])

        if optimizer is not None and payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])

        if experience_buffer is not None and payload.get("experience_buffer_state") is not None:
            experience_buffer.load_state_dict(payload["experience_buffer_state"])

        if context_memory is not None and payload.get("context_memory_state") is not None:
            context_memory.load_state_dict(payload["context_memory_state"])

        if "torch_rng_state" in payload and payload["torch_rng_state"] is not None:
            rng_state = payload["torch_rng_state"]
            if isinstance(rng_state, torch.Tensor):
                torch.set_rng_state(rng_state.cpu().to(dtype=torch.uint8))

        return {
            "step": int(payload.get("step", 0)),
            "checkpoint_path": str(path),
            "extra_metadata": payload.get("extra_metadata", {}),
        }
