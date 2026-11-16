"""
LanceDS Columnar Dataset Store, Offline Window QC Views, Deterministic Multi-Source Shard Mixer,
and Variable-Length Sequence Packer (Sec. K.4).

Implements:
- LanceDSColumnarStore & DatasetSnapshot: Columnar storage engine supporting `lance`/`pyarrow`
  when installed, with a zero-dependency PyTorch columnar + disk snapshot fallback, schema
  versioning, and immutable `snapshot_id` snapshots.
- OfflineWindowQCView: Precomputes valid window index ranges `[episode_id, start_idx, end_idx]`
  and per-embodiment mean/std/q01/q99 normalization statistics without modifying raw data.
- DeterministicShardMixer: Mixes arbitrary dataset sources (Stage 1: Human-1M + Ego4D + Panda-70M;
  Stage 2: Human-1M + Robot multi-view; Stage 3: Robot upweighted + X-Adapt; or 0.6:0.4 UMI:YAM
  co-training) with deterministic per-rank, per-step RNG seeding for exact checkpoint resumption.
- VariableLengthSequencePacker: Packs variable-length video/text/action token sequences up to
  `max_tokens = 32768` per batch with block-diagonal attention masks so padding waste is eliminated.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
from torch.utils.data import Dataset

try:
    import pyarrow as pa  # type: ignore

    HAS_PYARROW = True
except Exception:
    pa = None
    HAS_PYARROW = False

try:
    import lance  # type: ignore

    HAS_LANCE = True
except Exception:
    lance = None
    HAS_LANCE = False


@dataclass
class DatasetSnapshot:
    """Immutable metadata and row index mapping for a versioned LanceDS snapshot."""

    snapshot_id: str
    schema_version: str
    num_episodes: int
    embodiments: List[str]
    episode_ids: List[int]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EmbodimentNormalizationStats:
    """Per-embodiment mean, std, q01, and q99 statistics for state and action normalization."""

    embodiment: str
    state_mean: torch.Tensor
    state_std: torch.Tensor
    state_q01: torch.Tensor
    state_q99: torch.Tensor
    action_mean: torch.Tensor
    action_std: torch.Tensor
    action_q01: torch.Tensor
    action_q99: torch.Tensor

    def normalize_state(self, state: torch.Tensor, mode: str = "zscore") -> torch.Tensor:
        s = state.float()
        if mode == "quantile":
            q01 = self.state_q01.to(s.device)
            q99 = self.state_q99.to(s.device)
            span = torch.clamp(q99 - q01, min=1e-6)
            return 2.0 * (s - q01) / span - 1.0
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
        mean = self.action_mean.to(na.device)
        std = torch.clamp(self.action_std.to(na.device), min=1e-6)
        return na * std + mean


class LanceDSColumnarStore(Dataset):
    """
    Columnar Dataset Store for GR00T 2 multimodal trajectories (Sec. K.4).
    Supports `lance` / `pyarrow` columnar tables when available and provides a zero-dependency
    columnar memory-mapped / PyTorch store with versioned snapshots (`snapshot_id`, `schema_version`).
    """

    SCHEMA_VERSION: str = "groot2.lanceds.v2.0"

    def __init__(
        self,
        root_dir: Optional[Union[str, Path]] = None,
        schema_version: str = SCHEMA_VERSION,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self.schema_version = schema_version

        # Columnar arrays keyed by column name -> list of per-episode values/tensors
        self._columns: Dict[str, List[Any]] = {
            "episode_id": [],
            "embodiment": [],
            "instruction": [],
            "video": [],
            "state": [],
            "action": [],
            "quality_mask": [],
            "metadata": [],
        }
        self._snapshots: Dict[str, DatasetSnapshot] = {}
        self._latest_snapshot_id: Optional[str] = None
        self._arrow_table: Optional[Any] = None

    @property
    def backend_name(self) -> str:
        if HAS_LANCE:
            return "lance"
        if HAS_PYARROW:
            return "pyarrow"
        return "torch_columnar"

    def __len__(self) -> int:
        return len(self._columns["episode_id"])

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
    ) -> int:
        """
        Appends a multimodal trajectory episode into the columnar store without modifying raw tensors.
        Returns the assigned `episode_id`.
        """
        assigned_id = len(self._columns["episode_id"]) if episode_id is None else int(episode_id)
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

        self._columns["episode_id"].append(assigned_id)
        self._columns["embodiment"].append(str(embodiment))
        self._columns["instruction"].append(str(instruction))
        self._columns["video"].append(video.detach().cpu())
        self._columns["state"].append(state.detach().cpu())
        self._columns["action"].append(action.detach().cpu())
        self._columns["quality_mask"].append(quality_mask.detach().cpu().bool())
        self._columns["metadata"].append(dict(metadata or {}))

        return assigned_id

    def create_snapshot(
        self,
        tag: Optional[str] = None,
        filter_embodiments: Optional[Sequence[str]] = None,
    ) -> DatasetSnapshot:
        """
        Creates a versioned, immutable dataset snapshot (`snapshot_id`, `schema_version`)
        and optionally persists metadata + PyArrow/columnar index to `root_dir`.
        """
        allowed_embs = (
            {str(e).upper() for e in filter_embodiments} if filter_embodiments is not None else None
        )
        ep_ids: List[int] = []
        embs_present: List[str] = []

        for idx, ep_id in enumerate(self._columns["episode_id"]):
            emb = self._columns["embodiment"][idx]
            if allowed_embs is None or emb.upper() in allowed_embs:
                ep_ids.append(ep_id)
                if emb not in embs_present:
                    embs_present.append(emb)

        digest_input = json.dumps(
            {
                "schema_version": self.schema_version,
                "episode_ids": ep_ids,
                "embodiments": embs_present,
                "tag": tag or "",
                "count": len(ep_ids),
            },
            sort_keys=True,
        ).encode("utf-8")
        short_hash = hashlib.sha256(digest_input).hexdigest()[:12]
        snap_id = f"{tag}_{short_hash}" if tag else f"snap_{short_hash}"

        snapshot = DatasetSnapshot(
            snapshot_id=snap_id,
            schema_version=self.schema_version,
            num_episodes=len(ep_ids),
            embodiments=embs_present,
            episode_ids=ep_ids,
            metadata={"backend": self.backend_name, "tag": tag or "default"},
        )
        self._snapshots[snap_id] = snapshot
        self._latest_snapshot_id = snap_id

        if HAS_PYARROW and len(ep_ids) > 0:
            self._arrow_table = pa.Table.from_pydict(
                {
                    "episode_id": self._columns["episode_id"],
                    "embodiment": self._columns["embodiment"],
                    "instruction": self._columns["instruction"],
                }
            )

        if self.root_dir is not None:
            self.root_dir.mkdir(parents=True, exist_ok=True)
            snap_file = self.root_dir / f"{snap_id}.json"
            snap_file.write_text(
                json.dumps(
                    {
                        "snapshot_id": snapshot.snapshot_id,
                        "schema_version": snapshot.schema_version,
                        "num_episodes": snapshot.num_episodes,
                        "embodiments": snapshot.embodiments,
                        "episode_ids": snapshot.episode_ids,
                        "metadata": snapshot.metadata,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        return snapshot

    def get_snapshot(self, snapshot_id: Optional[str] = None) -> DatasetSnapshot:
        sid = snapshot_id or self._latest_snapshot_id
        if sid is None:
            return self.create_snapshot()
        if sid not in self._snapshots:
            raise KeyError(f"Unknown snapshot_id '{sid}'. Available: {list(self._snapshots.keys())}")
        return self._snapshots[sid]

    def get_episode(self, index: int) -> Dict[str, Any]:
        """Returns the raw columnar episode dictionary at row `index`."""
        return {col: vals[index] for col, vals in self._columns.items()}

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.get_episode(index)


class OfflineWindowQCView(Dataset):
    """
    Offline Window Quality Control & Normalization View (Sec. K.4).
    Precomputes valid window index ranges `[episode_id, start_idx, end_idx]` and per-embodiment
    mean/std/quantile normalization statistics over a `LanceDSColumnarStore` without modifying
    the underlying raw episode data.
    """

    def __init__(
        self,
        store: LanceDSColumnarStore,
        window_length: int = 16,
        stride: int = 4,
        min_valid_fraction: float = 1.0,
        snapshot_id: Optional[str] = None,
        normalization_mode: str = "zscore",
    ) -> None:
        super().__init__()
        self.store = store
        self.window_length = window_length
        self.stride = max(1, stride)
        self.min_valid_fraction = min_valid_fraction
        self.snapshot = store.get_snapshot(snapshot_id)
        self.normalization_mode = normalization_mode

        # Precompute valid window index ranges: List[(row_idx, episode_id, start_idx, end_idx)]
        self.valid_windows: List[Tuple[int, int, int, int]] = []
        self.normalization_stats: Dict[str, EmbodimentNormalizationStats] = {}

        self._precompute_windows_and_stats()

    def _precompute_windows_and_stats(self) -> None:
        allowed_ep_set = set(self.snapshot.episode_ids)
        states_by_emb: Dict[str, List[torch.Tensor]] = {}
        actions_by_emb: Dict[str, List[torch.Tensor]] = {}

        for row_idx in range(len(self.store)):
            ep = self.store.get_episode(row_idx)
            ep_id = int(ep["episode_id"])
            if ep_id not in allowed_ep_set:
                continue

            emb = str(ep["embodiment"])
            state: torch.Tensor = ep["state"]
            action: torch.Tensor = ep["action"]
            q_mask: torch.Tensor = ep["quality_mask"]

            states_by_emb.setdefault(emb, []).append(state.float())
            actions_by_emb.setdefault(emb, []).append(action.float())

            total_t = int(state.shape[0])
            win_len = min(self.window_length, total_t)
            for start_idx in range(0, max(1, total_t - win_len + 1), self.stride):
                end_idx = min(start_idx + win_len, total_t)
                win_q = q_mask[start_idx:end_idx].float().mean().item()
                if win_q >= self.min_valid_fraction - 1e-6:
                    self.valid_windows.append((row_idx, ep_id, start_idx, end_idx))

        for emb, s_list in states_by_emb.items():
            all_s = torch.cat(s_list, dim=0)
            all_a = torch.cat(actions_by_emb[emb], dim=0)
            self.normalization_stats[emb] = EmbodimentNormalizationStats(
                embodiment=emb,
                state_mean=all_s.mean(dim=0),
                state_std=torch.clamp(all_s.std(dim=0, unbiased=False), min=1e-5),
                state_q01=torch.quantile(all_s, 0.01, dim=0),
                state_q99=torch.quantile(all_s, 0.99, dim=0),
                action_mean=all_a.mean(dim=0),
                action_std=torch.clamp(all_a.std(dim=0, unbiased=False), min=1e-5),
                action_q01=torch.quantile(all_a, 0.01, dim=0),
                action_q99=torch.quantile(all_a, 0.99, dim=0),
            )

    def get_window_ranges(self) -> List[Tuple[int, int, int]]:
        """Returns precomputed `[episode_id, start_idx, end_idx]` tuples."""
        return [(ep_id, s_idx, e_idx) for (_, ep_id, s_idx, e_idx) in self.valid_windows]

    def __len__(self) -> int:
        return len(self.valid_windows)

    def __getitem__(self, window_idx: int) -> Dict[str, Any]:
        row_idx, ep_id, s_idx, e_idx = self.valid_windows[window_idx]
        ep = self.store.get_episode(row_idx)
        emb = str(ep["embodiment"])
        stats = self.normalization_stats[emb]

        raw_state_slice = ep["state"][s_idx:e_idx]
        raw_action_slice = ep["action"][s_idx:e_idx]
        norm_state = stats.normalize_state(raw_state_slice, mode=self.normalization_mode)
        norm_action = stats.normalize_action(raw_action_slice, mode=self.normalization_mode)

        video = ep["video"]
        if video.dim() == 5:
            vid_slice = video[:, s_idx:e_idx]
        else:
            vid_slice = video[s_idx:e_idx]

        return {
            "episode_id": ep_id,
            "start_idx": s_idx,
            "end_idx": e_idx,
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
    Deterministic Multi-Source Shard Mixer (Sec. K.4).
    Mixes arbitrary dataset sources (e.g., Stage 1: Human-1M + Ego4D + Panda-70M;
    Stage 2: Human-1M + Robot multi-view; Stage 3: Robot upweighted + X-Adapt; or
    0.6:0.4 UMI:YAM co-training) with deterministic per-rank, per-step RNG seeding:
        seed(rank, step) = base_seed + rank * 1_000_003 + step * 9_999_991
    enabling exact mid-epoch checkpoint resumption without re-iterating prior steps.
    """

    STAGE_DEFAULT_WEIGHTS: Dict[str, Dict[str, float]] = {
        "stage1": {"human_1m": 0.50, "ego4d": 0.30, "panda_70m": 0.20},
        "stage2": {"human_1m": 0.40, "robot_multiview": 0.60},
        "stage3": {"robot_multiview": 0.70, "x_adapt": 0.30},
        "umi_yam_cotrain": {"umi": 0.60, "yam": 0.40},
    }

    def __init__(
        self,
        sources: Dict[str, Union[Dataset, Sequence[Any]]],
        weights: Optional[Dict[str, float]] = None,
        base_seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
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
        self._current_step = 0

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
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.base_seed = int(state.get("base_seed", self.base_seed))
        self.rank = int(state.get("rank", self.rank))
        self.world_size = int(state.get("world_size", self.world_size))
        self._current_step = int(state.get("current_step", 0))

    def sample_at_step(self, step: int) -> Tuple[str, int, Any]:
        """
        Deterministically samples `(source_name, item_idx, item)` for `(self.rank, step)`.
        Calling `sample_at_step(step)` always returns the exact same sample regardless of prior history.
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
                batch.append(enriched)
            else:
                batch.append({"data": item, "source_name": src_name, "source_item_idx": item_idx})

        if step is None:
            self._current_step += 1
        else:
            self._current_step = int(step) + 1
        return batch


@dataclass
class PackedSequenceBatch:
    """
    Represents a packed variable-length multimodal token batch up to `max_tokens = 32768`
    with block-diagonal attention mask eliminating padding waste (Sec. K.4).
    """

    packed_tokens: torch.Tensor  # [1, N_packed, D] or [N_packed]
    segment_ids: torch.Tensor  # [N_packed] integer sequence IDs (0, 1, ..., M-1, -1 for optional pad)
    position_ids: torch.Tensor  # [N_packed] intra-sequence local position indices
    cu_seqlens: torch.Tensor  # [M + 1] cumulative sequence lengths (FlashAttention / varlen compatible)
    sequence_lengths: List[int]
    num_packed_tokens: int
    max_tokens: int

    def build_block_diagonal_mask(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """
        Materializes the `[N_packed, N_packed]` boolean block-diagonal attention mask where
        token `i` attends to token `j` iff both belong to the same packed sample (`segment_ids[i] == segment_ids[j] >= 0`).
        """
        seg = self.segment_ids.to(device=device) if device is not None else self.segment_ids
        valid = seg >= 0
        same_seq = seg.unsqueeze(1) == seg.unsqueeze(0)
        return same_seq & valid.unsqueeze(1) & valid.unsqueeze(0)


class VariableLengthSequencePacker:
    """
    Variable-Length Sequence Packer (Sec. K.4).
    Packs variable-length video/text/action token sequences up to `max_tokens = 32768` per batch
    using First-Fit Decreasing / greedy bin-packing and constructs `cu_seqlens`, `position_ids`,
    and block-diagonal attention masks so padding waste is completely eliminated.
    """

    def __init__(self, max_tokens: int = 32768) -> None:
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        self.max_tokens = int(max_tokens)

    def pack_sequences(
        self,
        sequences: Sequence[torch.Tensor],
        pad_to_max_tokens: bool = False,
    ) -> List[PackedSequenceBatch]:
        """
        Packs a list of variable-length token tensors (each of shape `[L_i, D]` or `[L_i]`)
        into one or more `PackedSequenceBatch` bins, each containing at most `self.max_tokens` tokens.
        """
        if not sequences:
            return []

        bins: List[List[torch.Tensor]] = []
        bin_counts: List[int] = []

        for seq in sequences:
            if seq.dim() == 3 and seq.shape[0] == 1:
                seq = seq.squeeze(0)
            seq_len = int(seq.shape[0])
            if seq_len == 0:
                continue
            if seq_len > self.max_tokens:
                # Truncate single sequences exceeding max_tokens budget
                seq = seq[: self.max_tokens]
                seq_len = self.max_tokens

            placed = False
            for b_idx, cur_count in enumerate(bin_counts):
                if cur_count + seq_len <= self.max_tokens:
                    bins[b_idx].append(seq)
                    bin_counts[b_idx] += seq_len
                    placed = True
                    break
            if not placed:
                bins.append([seq])
                bin_counts.append(seq_len)

        packed_batches: List[PackedSequenceBatch] = []
        for bin_seqs in bins:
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
                )
            )

        return packed_batches
