"""BridgeV2 (LeRobot v3.0 WidowX-250) Normalizer and Cached-Latent Dataset."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset


DEFAULT_BRIDGE_DATA_ROOT = Path(r"C:\Users\pc\Desktop\future\flowwam\data\raw\bridge_v2_640x480")


class BridgeV2Normalizer:
    """Quantile normalizer for 7-DoF WidowX state and action vectors (`meta/stats.json`).

    For dimensions `0..5` (`ee_pos` + `ee_rot`), applies GR00T 2 quantile normalization mapping
    `[q01, q99] -> [-1, 1]` clipped to `[-1.5, 1.5]`.
    For dimension `6` (`gripper`), maps `[0, 1] -> [-1, 1]` clipped to `[-1.0, 1.0]`.
    """

    def __init__(self, stats_path: Union[str, Path] = DEFAULT_BRIDGE_DATA_ROOT / "meta" / "stats.json") -> None:
        self.stats_path = Path(stats_path)
        raw = json.loads(self.stats_path.read_text(encoding="utf-8"))

        self.state_q01 = torch.tensor(raw["observation.state"]["q01"], dtype=torch.float32)
        self.state_q99 = torch.tensor(raw["observation.state"]["q99"], dtype=torch.float32)
        self.action_q01 = torch.tensor(raw["action"]["q01"], dtype=torch.float32)
        self.action_q99 = torch.tensor(raw["action"]["q99"], dtype=torch.float32)

        self.state_span = (self.state_q99 - self.state_q01).clamp_min(1e-6)
        self.action_span = (self.action_q99 - self.action_q01).clamp_min(1e-6)

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        """Normalize `[..., 7]` state to quantile `[-1, 1]` range (gripper `[0, 1] -> [-1, 1]`)."""
        x = state.float()
        q01 = self.state_q01.to(device=x.device, dtype=torch.float32)
        span = self.state_span.to(device=x.device, dtype=torch.float32)
        norm = 2.0 * (x - q01) / span - 1.0
        norm_pose = norm[..., :6].clamp(-1.5, 1.5)
        norm_grip = (2.0 * x[..., 6:7] - 1.0).clamp(-1.0, 1.0)
        return torch.cat([norm_pose, norm_grip], dim=-1).to(dtype=state.dtype)

    def denormalize_state(self, norm_state: torch.Tensor) -> torch.Tensor:
        x = norm_state.float()
        q01 = self.state_q01.to(device=x.device, dtype=torch.float32)
        span = self.state_span.to(device=x.device, dtype=torch.float32)
        pose = (x[..., :6] + 1.0) * 0.5 * span[..., :6] + q01[..., :6]
        grip = (x[..., 6:7] + 1.0) * 0.5
        return torch.cat([pose, grip], dim=-1).to(dtype=norm_state.dtype)

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        """Normalize `[..., 7]` delta action to quantile `[-1, 1]` range (gripper `[0, 1] -> [-1, 1]`)."""
        x = action.float()
        q01 = self.action_q01.to(device=x.device, dtype=torch.float32)
        span = self.action_span.to(device=x.device, dtype=torch.float32)
        norm = 2.0 * (x - q01) / span - 1.0
        norm_pose = norm[..., :6].clamp(-1.5, 1.5)
        norm_grip = (2.0 * x[..., 6:7] - 1.0).clamp(-1.0, 1.0)
        return torch.cat([norm_pose, norm_grip], dim=-1).to(dtype=action.dtype)

    def denormalize_action(self, norm_action: torch.Tensor) -> torch.Tensor:
        x = norm_action.float()
        q01 = self.action_q01.to(device=x.device, dtype=torch.float32)
        span = self.action_span.to(device=x.device, dtype=torch.float32)
        pose = (x[..., :6] + 1.0) * 0.5 * span[..., :6] + q01[..., :6]
        grip = (x[..., 6:7] + 1.0) * 0.5
        return torch.cat([pose, grip], dim=-1).to(dtype=norm_action.dtype)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state_q01": self.state_q01.tolist(),
            "state_q99": self.state_q99.tolist(),
            "action_q01": self.action_q01.tolist(),
            "action_q99": self.action_q99.tolist(),
        }


class BridgeV2LatentDataset(Dataset):
    """Dataset of pre-encoded Wan 2.1 video latents, pre-projected Cosmos-Reason1 embeddings, and 7-D actions.

    Each cached shard file `shard_XXX.pt` stores a list of episode dicts:
      - `episode_index`: int
      - `shard_id`: int
      - `latents`: `[T_lat, 16, 28, 40]` BF16 tensor
      - `states`: `[T_pix, 7]` float32 tensor
      - `actions`: `[T_pix, 7]` float32 tensor
      - `instruction`: str
      - `num_pix_frames`: int

    Causal 17-frame window geometry (5 Hz BridgeV2 + 4x temporal Wan 2.1 VAE):
      - Starting at latent frame index `s` (`0 <= s <= T_lat - 5`):
        * `z_hist = latents[s : s + 2]` -> `[1, 2, 16, 28, 40]` (5 pixel frames `4*s .. 4*s+4`)
        * `z_fut  = latents[s + 2 : s + 5]` -> `[1, 3, 16, 28, 40]` (12 pixel frames `4*(s+1)+1 .. 4*(s+1)+12`)
        * Boundary frame `t_0 = 4 * (s + 1)`:
          - `state = norm_state(states[t_0])` -> `[7]`
          - `actions = norm_action(actions[t_0 : t_0 + 12])` -> `[12, 7]`
    """

    def __init__(
        self,
        cache_dir: Union[str, Path],
        shard_ids: Sequence[int],
        normalizer: Optional[BridgeV2Normalizer] = None,
        mode: str = "train",
        cfg_drop_prob: float = 0.10,
        epoch_window_repeat: int = 1,
        max_samples: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.cache_dir = Path(cache_dir)
        self.shard_ids = list(shard_ids)
        self.mode = mode.strip().lower()
        if self.mode not in ("train", "val"):
            raise ValueError(f"mode must be 'train' or 'val', got {mode!r}")
        self.normalizer = normalizer or BridgeV2Normalizer()
        self.cfg_drop_prob = float(cfg_drop_prob) if self.mode == "train" else 0.0
        self.epoch_window_repeat = max(1, int(epoch_window_repeat))
        self.rng = random.Random(seed)

        # Load pre-projected Cosmos-Reason1 text embeddings (`[N_inst, L_max, 1024]` + `[N_inst, L_max]`)
        text_pack = torch.load(self.cache_dir / "text_embeddings.pt", map_location="cpu", weights_only=False)
        self.text_embs: torch.Tensor = text_pack["embeddings"]  # [N, L, 1024] bf16
        self.text_masks: torch.Tensor = text_pack["masks"]  # [N, L] bool
        self.text_to_idx: Dict[str, int] = dict(text_pack["text_to_idx"])
        self.empty_text_idx: int = int(self.text_to_idx.get("", 0))

        self.episodes: List[Dict[str, Any]] = []
        self.windows: List[Tuple[int, int]] = []  # (ep_list_idx, start_latent_s)

        for sid in self.shard_ids:
            shard_file = self.cache_dir / f"shard_{sid:03d}.pt"
            if not shard_file.exists():
                raise FileNotFoundError(f"Missing cached shard file: {shard_file}")
            shard_eps = torch.load(shard_file, map_location="cpu", weights_only=False)
            for ep in shard_eps:
                t_lat = int(ep["latents"].shape[0])
                t_pix = int(ep["states"].shape[0])
                max_s = min(t_lat - 5, (t_pix - 13) // 4)
                if max_s < 0:
                    continue
                ep_local_idx = len(self.episodes)
                inst = str(ep.get("instruction", "")).strip()
                text_idx = self.text_to_idx.get(inst, self.empty_text_idx)
                self.episodes.append(
                    {
                        "episode_index": int(ep["episode_index"]),
                        "shard_id": int(ep.get("shard_id", sid)),
                        "latents": ep["latents"],  # [T_lat, 16, 28, 40] bf16
                        "states_norm": self.normalizer.normalize_state(ep["states"]),  # [T_pix, 7]
                        "actions_norm": self.normalizer.normalize_action(ep["actions"]),  # [T_pix, 7]
                        "states_raw": ep["states"],
                        "actions_raw": ep["actions"],
                        "instruction": inst,
                        "text_idx": text_idx,
                        "max_s": max_s,
                    }
                )
                if self.mode == "val":
                    # Deterministic window per unseen val episode (s=min(1, max_s) avoids static frame-0 pauses)
                    s_val = min(1, max_s)
                    self.windows.append((ep_local_idx, s_val))
                else:
                    for s in range(0, max_s + 1):
                        self.windows.append((ep_local_idx, s))

        if max_samples is not None and len(self.windows) > max_samples:
            if self.mode == "val":
                step = max(1, len(self.windows) // max_samples)
                self.windows = self.windows[::step][:max_samples]
            else:
                self.windows = self.windows[:max_samples]

    def __len__(self) -> int:
        if self.mode == "train":
            return len(self.windows) * self.epoch_window_repeat
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        win_idx = idx % len(self.windows)
        ep_idx, s = self.windows[win_idx]
        ep = self.episodes[ep_idx]

        latents = ep["latents"]  # [T_lat, 16, 28, 40]
        z_hist = latents[s : s + 2].unsqueeze(0)  # [1, 2, 16, 28, 40]
        z_fut = latents[s + 2 : s + 5].unsqueeze(0)  # [1, 3, 16, 28, 40]

        t0 = 4 * (s + 1)
        state = ep["states_norm"][t0]  # [7]
        actions = ep["actions_norm"][t0 : t0 + 12]  # [12, 7]

        text_idx = ep["text_idx"]
        if self.cfg_drop_prob > 0.0 and self.rng.random() < self.cfg_drop_prob:
            text_idx = self.empty_text_idx

        h_text = self.text_embs[text_idx]  # [L, 1024] bf16
        text_mask = self.text_masks[text_idx]  # [L] bool

        out: Dict[str, Any] = {
            "z_hist": z_hist,
            "z_fut": z_fut,
            "state": state,
            "actions": actions,
            "h_text": h_text,
            "text_mask": text_mask,
        }
        if self.mode == "val":
            out["episode_index"] = ep["episode_index"]
            out["shard_id"] = ep["shard_id"]
            out["s"] = s
            out["t0"] = t0
            out["instruction"] = ep["instruction"]
            out["raw_state"] = ep["states_raw"][t0]
            out["raw_actions"] = ep["actions_raw"][t0 : t0 + 12]
        return out


def collate_bridge_v2_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate cached BridgeV2 samples into batched tensors."""
    out: Dict[str, Any] = {
        "z_hist": torch.stack([b["z_hist"] for b in batch], dim=0),  # [B, 1, 2, 16, 28, 40]
        "z_fut": torch.stack([b["z_fut"] for b in batch], dim=0),  # [B, 1, 3, 16, 28, 40]
        "state": torch.stack([b["state"] for b in batch], dim=0),  # [B, 7]
        "actions": torch.stack([b["actions"] for b in batch], dim=0),  # [B, 12, 7]
        "h_text": torch.stack([b["h_text"] for b in batch], dim=0),  # [B, L, 1024]
        "text_mask": torch.stack([b["text_mask"] for b in batch], dim=0),  # [B, L]
    }
    if "episode_index" in batch[0]:
        out["episode_index"] = [int(b["episode_index"]) for b in batch]
        out["shard_id"] = [int(b["shard_id"]) for b in batch]
        out["s"] = [int(b["s"]) for b in batch]
        out["t0"] = [int(b["t0"]) for b in batch]
        out["instruction"] = [str(b["instruction"]) for b in batch]
        out["raw_state"] = torch.stack([b["raw_state"] for b in batch], dim=0)
        out["raw_actions"] = torch.stack([b["raw_actions"] for b in batch], dim=0)
    return out
