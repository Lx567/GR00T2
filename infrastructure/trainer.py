"""
GR00T 2 3-Stage Pretraining & Post-Training Infrastructure (Sec. 4.1, 4.7.1, App. A.3, B.5, G.2, I.2, K.4).

Implements:
- Stage 1: Single-view video generation pretraining (`lambda_v=1.0, lambda_a=0.0`, `video_only=True`,
  embodiment router frozen).
- Stage 2: Multi-view video-action pretraining across Human-1M (with 3D hand-pose supervision via
  `action_valid_mask`) + robot datasets (`lambda_v=1.0, lambda_a=1.0`).
- Stage 3: Robot-upweighted action refinement + SINGLE-SOURCE Noisy-Prefix RTC (`sigma=0.1` injected
  once via `NoisyPrefixRTCInjector`, `prefix_already_noised=True`, explicit `action_loss_mask[:, :d] = 0`).
- Post-Training Recipes:
    * `"sft"` / `"full_sft"`: Full-parameter SFT (e.g. DexUMI 60k steps `lr=3e-5`).
    * `"lora"` / `"sft_lora"`: Dexter-50 Rank-32 LoRA on DiT linear layers (base DiT, VAE, text encoder,
      camera view embeddings, and state/action heads frozen) + Loss-Proportional Window Sampling.
    * `"h2s"` / `"human_to_sim"`: App. B.5 Human-to-Sim-to-Real SFT — updates DiT only while freezing
      `router.action_decoders` and `dit.final_layer` (video output projection).
    * `"visual_steering"`: App. G.2 mid-training (`20,000` steps, `AdamW`, `lr=5e-5`, WSD schedule).
- Systems Infrastructure:
    * Real `torch.amp.autocast(dtype=torch.bfloat16)` mixed precision & gradient accumulation.
    * Cosine and WSD (Warmup-Stable-Decay) LR schedules.
    * Real PyTorch DDP & DeepSpeed ZeRO-2 integration hooks aligned with NVIDIA `Isaac-GR00T`
      `configs/deepspeed/zero2_config.json` & App. K.4.1.
    * `LossProportionalWindowSampler`: evaluates all `N=100` evenly spaced windows using real
      history+future windows over a deterministic fixed multi-`tau` grid (`tau in {0.25, 0.5, 0.75}`),
      wired directly into `GR00T2ThreeStageTrainer`.
    * `VariableLengthSequencePacker` integration (`cu_seqlens`, `sample_ids`, `is_action_mask`).
    * Atomic checkpoint save/load (`os.replace`) restoring `TrainerConfig`, weights, optimizer,
      EMA, RNG state, and `DeterministicShardMixer` state.
"""

from __future__ import annotations

import math
import os
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from groot2.data.preprocessing import NoisyPrefixRTCInjector
from groot2.infrastructure.lanceds_loader import (
    DeterministicShardMixer,
    PackedSequenceBatch,
    VariableLengthSequencePacker,
)
from groot2.models.wam import (
    GR00T2WorldActionModel,
    apply_lora_to_dit,
    merge_lora_weights,
)

try:
    import deepspeed  # type: ignore

    HAS_DEEPSPEED = True
except Exception:
    deepspeed = None
    HAS_DEEPSPEED = False


@dataclass
class TrainerConfig:
    """Configuration for GR00T 2 3-stage pretraining and SFT/LoRA/H2S/Visual-Steering post-training."""

    stage: str = "stage2"  # "stage1", "stage2", "stage3", "sft", "lora", "h2s", "visual_steering"
    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-6
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_steps: int = 10000
    lr_schedule: Literal["cosine", "wsd"] = "cosine"
    wsd_decay_steps: int = 2000
    max_grad_norm: float = 1.0
    ema_decay: float = 0.999

    # Mixed precision & gradient accumulation
    use_amp: bool = False
    amp_dtype: Literal["bfloat16", "float16"] = "bfloat16"
    grad_accum_steps: int = 1
    enable_gradient_checkpointing: bool = False

    # Stage loss weights
    lambda_video: float = 1.0
    lambda_action: float = 1.0

    # Stage 3 / Post-training Noisy-Prefix RTC (Sec. 4.6.2 & App. I.2)
    enable_noisy_prefix_rtc: bool = False
    rtc_anneal_steps: int = 5000
    rtc_prefix_len: int = 4
    rtc_noise_std: float = 0.1
    rtc_enable_annealing: bool = False
    rtc_anneal_mode: Literal["noise_std", "probability", "both"] = "noise_std"

    # Post-training LoRA settings (App. A.3)
    use_lora: bool = False
    lora_rank: int = 32
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    lora_target_mode: Literal["all_linear", "cosmos_default"] = "all_linear"

    # Loss-proportional window sampling settings (App. A.3)
    use_loss_proportional_sampling: bool = False
    num_windows_per_episode: int = 100
    uniform_floor: float = 0.10
    window_eval_tau_grid: Tuple[float, ...] = (0.25, 0.5, 0.75)
    window_eval_t_hist: int = 5
    window_eval_t_future: int = 4

    # Variable-length 32k sequence packing (App. K.4.3)
    use_sequence_packing: bool = False
    pack_max_tokens: int = 32768

    # Distributed training backend
    distributed_backend: Literal["none", "ddp", "deepspeed_zero2"] = "none"

    @classmethod
    def for_stage(cls, stage: str, **overrides: Any) -> "TrainerConfig":
        st = stage.strip().lower()
        if st == "stage1":
            cfg = cls(
                stage="stage1",
                lambda_video=1.0,
                lambda_action=0.0,
                enable_noisy_prefix_rtc=False,
            )
        elif st == "stage2":
            cfg = cls(
                stage="stage2",
                lambda_video=1.0,
                lambda_action=1.0,
                enable_noisy_prefix_rtc=False,
            )
        elif st == "stage3":
            cfg = cls(
                stage="stage3",
                lambda_video=0.5,
                lambda_action=1.0,
                enable_noisy_prefix_rtc=True,
                rtc_anneal_steps=5000,
                rtc_prefix_len=4,
                rtc_noise_std=0.1,
            )
        elif st in ("lora", "sft_lora"):
            cfg = cls(
                stage="lora",
                lambda_video=0.25,
                lambda_action=1.0,
                enable_noisy_prefix_rtc=True,
                rtc_anneal_steps=5000,
                rtc_prefix_len=4,
                rtc_noise_std=0.1,
                use_lora=True,
                lora_rank=32,
                lora_alpha=32.0,
                lora_target_mode="all_linear",
                use_loss_proportional_sampling=True,
            )
        elif st in ("sft", "full_sft", "dexumi"):
            cfg = cls(
                stage="sft",
                learning_rate=3e-5 if st == "dexumi" else 1e-4,
                max_steps=60000 if st == "dexumi" else 10000,
                lambda_video=0.25,
                lambda_action=1.0,
                enable_noisy_prefix_rtc=True,
                rtc_anneal_steps=5000,
                rtc_prefix_len=4,
                rtc_noise_std=0.1,
                use_lora=False,
            )
        elif st in ("h2s", "human_to_sim"):
            # App. B.5: DiT-only SFT with frozen action decoder & video output projection + RTC
            cfg = cls(
                stage="h2s",
                learning_rate=5e-5,
                lambda_video=0.25,
                lambda_action=1.0,
                enable_noisy_prefix_rtc=True,
                rtc_anneal_steps=5000,
                rtc_prefix_len=4,
                rtc_noise_std=0.1,
                use_lora=False,
            )
        elif st in ("visual_steering", "steering"):
            # App. G.2: 20k steps, AdamW, lr=5e-5, warmup-stable-decay (WSD)
            cfg = cls(
                stage="visual_steering",
                learning_rate=5e-5,
                min_learning_rate=1e-6,
                warmup_steps=500,
                max_steps=20000,
                lr_schedule="wsd",
                wsd_decay_steps=2000,
                lambda_video=0.5,
                lambda_action=1.0,
                enable_noisy_prefix_rtc=False,
                use_lora=False,
            )
        else:
            raise ValueError(
                f"Unsupported stage '{stage}'. Expected one of "
                "'stage1', 'stage2', 'stage3', 'sft', 'lora', 'h2s', 'visual_steering'."
            )

        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if isinstance(d.get("window_eval_tau_grid"), tuple):
            d["window_eval_tau_grid"] = list(d["window_eval_tau_grid"])
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainerConfig":
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if "window_eval_tau_grid" in filtered and isinstance(
            filtered["window_eval_tau_grid"], list
        ):
            filtered["window_eval_tau_grid"] = tuple(float(x) for x in filtered["window_eval_tau_grid"])
        return cls(**filtered)


def build_deepspeed_zero2_config(
    train_micro_batch_size_per_gpu: int = 16,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """
    Generates a production DeepSpeed ZeRO-2 configuration dictionary aligned with
    GR00T 2 App. K.4.1 (per-device batch 16, BF16 overlapped gradient sync) and
    NVIDIA `Isaac-GR00T/gr00t/configs/deepspeed/zero2_config.json`.
    """
    return {
        "checkpoint": {"load_universal": False},
        "train_micro_batch_size_per_gpu": int(train_micro_batch_size_per_gpu),
        "gradient_accumulation_steps": int(gradient_accumulation_steps),
        "gradient_clipping": float(max_grad_norm),
        "zero_allow_untested_optimizer": True,
        "bf16": {"enabled": bool(use_bf16)},
        "fp16": {
            "enabled": not bool(use_bf16),
            "loss_scale": 0,
            "loss_scale_window": 1000,
            "initial_scale_power": 16,
            "hysteresis": 2,
            "min_loss_scale": 1,
        },
        "communication_data_type": "bf16" if use_bf16 else "fp16",
        "zero_optimization": {
            "stage": 2,
            "allgather_partitions": True,
            "allgather_bucket_size": 100_000_000,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 100_000_000,
            "sub_group_size": 1_000_000_000,
            "contiguous_gradients": True,
        },
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": float(learning_rate),
                "betas": [0.9, 0.95],
                "eps": 1e-8,
                "weight_decay": float(weight_decay),
            },
        },
    }


class EMAModelTracker:
    """
    Exponential Moving Average (EMA) weight tracker for trainable parameters of `GR00T2WorldActionModel`.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow_params: Dict[str, torch.Tensor] = {}
        self.register_from_model(model)

    def register_from_model(self, model: nn.Module) -> None:
        self.shadow_params.clear()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow_params[name] = param.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name not in self.shadow_params or self.shadow_params[name].shape != param.shape:
                self.shadow_params[name] = param.detach().clone()
            else:
                self.shadow_params[name].to(device=param.device)
                if self.shadow_params[name].device != param.device:
                    self.shadow_params[name] = self.shadow_params[name].to(device=param.device)
                self.shadow_params[name].mul_(d).add_(param.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.shadow_params and self.shadow_params[name].shape == param.shape:
                param.copy_(self.shadow_params[name].to(device=param.device, dtype=param.dtype))

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "shadow_params": {k: v.detach().cpu() for k, v in self.shadow_params.items()},
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        loaded = state.get("shadow_params", {})
        self.shadow_params = {k: v.clone() for k, v in loaded.items()}


class LossProportionalWindowSampler:
    """
    Loss-Proportional Window Sampler for Post-Training SFT & LoRA (Sec. 3.1 & App. A.3).

    Splits each demonstration episode into `N = 100` evenly spaced windows, evaluates the
    frozen base model's joint video+action flow-matching loss across a **deterministic fixed
    multi-`tau` grid** (`tau in {0.25, 0.5, 0.75}`) using real `(history_video, future_video)`
    windows (eliminating random-`tau` variance!), and samples windows proportionally to window
    loss plus a uniform floor:
        p_i = (1 - uniform_floor) * (loss_i / sum_j loss_j) + uniform_floor / N_windows.
    """

    def __init__(
        self,
        num_windows_per_episode: int = 100,
        uniform_floor: float = 0.10,
        tau_grid: Sequence[float] = (0.25, 0.5, 0.75),
        t_hist: int = 5,
        t_future: int = 4,
    ) -> None:
        if not (0.0 <= uniform_floor <= 1.0):
            raise ValueError(f"uniform_floor must be in [0.0, 1.0], got {uniform_floor}")
        if not tau_grid:
            raise ValueError("tau_grid must contain at least one noise level in (0, 1).")
        self.num_windows_per_episode = max(1, int(num_windows_per_episode))
        self.uniform_floor = float(uniform_floor)
        self.tau_grid: Tuple[float, ...] = tuple(float(t) for t in tau_grid)
        self.t_hist = max(1, int(t_hist))
        self.t_future = max(1, int(t_future))

    def generate_candidate_window_starts(
        self,
        episode_length: int,
        window_horizon: int,
    ) -> torch.Tensor:
        """Generates `num_windows_per_episode` (default 100) evenly spaced candidate start indices."""
        max_start = max(0, int(episode_length) - max(1, int(window_horizon)))
        if max_start == 0:
            return torch.zeros(self.num_windows_per_episode, dtype=torch.long)
        lin = torch.linspace(0, float(max_start), steps=self.num_windows_per_episode)
        return torch.round(lin).long()

    def compute_sampling_probabilities(self, window_losses: torch.Tensor) -> torch.Tensor:
        """
        Computes normalized sampling probabilities `p` of shape `[N_windows]` from `window_losses`:
            p_i = (1 - alpha) * (L_i / sum(L)) + alpha * (1 / N).
        """
        losses = torch.clamp(window_losses.float().flatten(), min=0.0)
        n = int(losses.numel())
        if n == 0:
            raise ValueError("window_losses cannot be empty.")

        uniform = torch.full_like(losses, 1.0 / float(n))
        total_loss = float(losses.sum().item())
        if total_loss <= 1e-12:
            return uniform

        prop = losses / total_loss
        probs = (1.0 - self.uniform_floor) * prop + self.uniform_floor * uniform
        probs = probs / probs.sum()
        return probs

    @staticmethod
    def _slice_window_tensors(
        episode: Dict[str, Any],
        start_idx: int,
        window_horizon: int,
        t_hist: int,
        t_future: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extracts real `(hist_vid, fut_vid, state_t0, action_chunk)` anchored at `start_idx`."""
        actions_full: torch.Tensor = episode["action"]
        states_full: torch.Tensor = episode["state"]
        video_full: torch.Tensor = episode["video"]
        if video_full.dim() == 4:
            video_full = video_full.unsqueeze(0)  # [1, T, 3, H, W]

        ep_len = int(actions_full.shape[0])
        vid_t = int(video_full.shape[1])
        s = max(0, min(int(start_idx), max(ep_len - 1, 0)))

        state_t0 = states_full[s]
        act_slice = actions_full[s : s + window_horizon]
        if int(act_slice.shape[0]) < window_horizon:
            pad_n = window_horizon - int(act_slice.shape[0])
            act_slice = torch.cat([act_slice, act_slice[-1:].repeat(pad_n, 1)], dim=0)

        # Map control index `s` to video frame index (handles video_fps != control_hz cleanly)
        s_vid = int(round(s * (max(vid_t - 1, 0) / max(ep_len - 1, 1)))) if ep_len > 1 else 0
        hist_idx = torch.clamp(
            torch.arange(s_vid - t_hist + 1, s_vid + 1, dtype=torch.long), 0, max(vid_t - 1, 0)
        )
        fut_idx = torch.clamp(
            torch.arange(s_vid + 1, s_vid + 1 + t_future, dtype=torch.long), 0, max(vid_t - 1, 0)
        )
        hist_vid = video_full.index_select(dim=1, index=hist_idx)
        fut_vid = video_full.index_select(dim=1, index=fut_idx)
        return hist_vid, fut_vid, state_t0, act_slice

    @torch.no_grad()
    def evaluate_episode_windows(
        self,
        model: GR00T2WorldActionModel,
        episode: Dict[str, Any],
        window_horizon: int = 16,
        eval_batch_size: int = 16,
        t_hist: Optional[int] = None,
        t_future: Optional[int] = None,
        tau_grid: Optional[Sequence[float]] = None,
        lambda_video: float = 0.25,
        lambda_action: float = 1.0,
        seed: int = 1234,
    ) -> Dict[str, torch.Tensor]:
        """
        Evaluates flow-matching loss across all `N = 100` evenly spaced candidate windows of
        `episode` using real `(history_video, future_video)` slices over a deterministic fixed
        multi-`tau` grid (`tau in {0.25, 0.5, 0.75}` by default).
        """
        actions_full: torch.Tensor = episode["action"]
        emb_tag = str(episode.get("embodiment", "yam"))
        instruction = str(episode.get("instruction", "Manipulate object."))

        ep_len = int(actions_full.shape[0])
        h = max(1, int(window_horizon))
        eff_t_hist = int(self.t_hist if t_hist is None else t_hist)
        eff_t_fut = int(self.t_future if t_future is None else t_future)
        eff_taus = tuple(float(t) for t in (tau_grid if tau_grid is not None else self.tau_grid))

        starts = self.generate_candidate_window_starts(ep_len, min(h, ep_len))
        was_training = model.training
        model.eval()
        device = next(model.parameters()).device

        # Save RNG state so deterministic fixed-noise evaluation does not perturb training RNG!
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

        all_losses: List[torch.Tensor] = []
        try:
            for chunk_start in range(0, len(starts), max(1, int(eval_batch_size))):
                chunk_indices = starts[chunk_start : chunk_start + eval_batch_size]
                b_chunk = int(chunk_indices.numel())

                hist_list, fut_list, state_list, act_list = [], [], [], []
                for s_t in chunk_indices:
                    hv, fv, st0, ac = self._slice_window_tensors(
                        episode=episode,
                        start_idx=int(s_t.item()),
                        window_horizon=h,
                        t_hist=eff_t_hist,
                        t_future=eff_t_fut,
                    )
                    hist_list.append(hv)
                    fut_list.append(fv)
                    state_list.append(st0)
                    act_list.append(ac)

                hist_batch = torch.stack(hist_list, dim=0).to(device)
                fut_batch = torch.stack(fut_list, dim=0).to(device)
                state_batch = torch.stack(state_list, dim=0).to(device)
                action_batch = torch.stack(act_list, dim=0).to(device)

                accum_chunk_loss = torch.zeros(b_chunk, dtype=torch.float32, device="cpu")
                for tau_i, tau_val in enumerate(eff_taus):
                    # Deterministic fixed noise per (chunk, tau) eliminates stochastic tau variance!
                    torch.manual_seed(int(seed) + chunk_start * 31 + tau_i * 1009)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(int(seed) + chunk_start * 31 + tau_i * 1009)
                    tau_tensor = torch.full((b_chunk,), tau_val, dtype=torch.float32, device=device)
                    out = model(
                        history_video=hist_batch,
                        future_video=fut_batch,
                        instructions=[instruction] * b_chunk,
                        state=state_batch,
                        actions=action_batch,
                        embodiment_tag=emb_tag,
                        lambda_video=float(lambda_video),
                        lambda_action=float(lambda_action),
                        tau_video=tau_tensor,
                        tau_action=tau_tensor,
                    )
                    per_sample = out.get("per_sample_loss")
                    if per_sample is None or per_sample.numel() != b_chunk:
                        per_sample = out["loss"].detach().expand(b_chunk)
                    accum_chunk_loss += per_sample.detach().float().cpu()

                all_losses.append(accum_chunk_loss / float(len(eff_taus)))
        finally:
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            if was_training:
                model.train()

        losses_n = torch.cat(all_losses, dim=0)
        probs_n = self.compute_sampling_probabilities(losses_n)
        return {
            "window_starts": starts,
            "window_losses": losses_n,
            "sampling_probs": probs_n,
            "tau_grid": torch.tensor(eff_taus, dtype=torch.float32),
        }

    def sample_windows(
        self,
        window_losses: torch.Tensor,
        num_samples: int = 8,
        window_starts: Optional[torch.Tensor] = None,
        replacement: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        """Samples `num_samples` windows proportionally to window loss with uniform floor."""
        probs = self.compute_sampling_probabilities(window_losses)
        sampled_bins = torch.multinomial(
            probs, num_samples=int(num_samples), replacement=replacement, generator=generator
        )
        if window_starts is None:
            window_starts = torch.arange(probs.numel(), dtype=torch.long)
        sampled_starts = window_starts.index_select(dim=0, index=sampled_bins)
        return {
            "sampled_bin_indices": sampled_bins,
            "sampled_window_starts": sampled_starts,
            "sampling_probs": probs,
        }


class GR00T2ThreeStageTrainer:
    """
    3-Stage Pretraining & Post-Training Trainer for `GR00T2WorldActionModel`.

    Key guarantees:
      - SINGLE-SOURCE RTC prefix noise (`sigma=0.1` via `NoisyPrefixRTCInjector` with
        `prefix_already_noised=True` & explicit `action_loss_mask[:, :d] = 0`).
      - Clean stage transitions across ALL recipes (`stage1`, `stage2`, `stage3`, `sft`,
        `lora`, `h2s`, `visual_steering`), including `"lora" -> "sft"` merge/unwrap + unfreeze!
      - Real `torch.amp.autocast(dtype=bfloat16)`, gradient accumulation, WSD & cosine LR,
        PyTorch DDP / DeepSpeed ZeRO-2 hooks, `LossProportionalWindowSampler` integration,
        `VariableLengthSequencePacker` integration, and atomic checkpoint save/load (`os.replace`).
    """

    def __init__(
        self,
        model: GR00T2WorldActionModel,
        config: Optional[TrainerConfig] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.model: nn.Module = model
        self.config = config or TrainerConfig()
        if device is not None:
            self.device = torch.device(device)
            self.model.to(self.device)
        else:
            self.device = next(self.model.parameters()).device

        self._deepspeed_engine: Any = None
        self._is_ddp: bool = False
        self._grad_accum_counter: int = 0
        self._scaler: Optional[torch.amp.GradScaler] = None

        self.rtc_injector = NoisyPrefixRTCInjector(
            default_prefix_len=self.config.rtc_prefix_len,
            noise_std=self.config.rtc_noise_std,
            anneal_steps=self.config.rtc_anneal_steps,
            enable_annealing=self.config.rtc_enable_annealing,
            anneal_mode=self.config.rtc_anneal_mode,
        )
        self.window_sampler = LossProportionalWindowSampler(
            num_windows_per_episode=self.config.num_windows_per_episode,
            uniform_floor=self.config.uniform_floor,
            tau_grid=self.config.window_eval_tau_grid,
            t_hist=self.config.window_eval_t_hist,
            t_future=self.config.window_eval_t_future,
        )
        self.sequence_packer = VariableLengthSequencePacker(max_tokens=self.config.pack_max_tokens)
        self._episode_window_cache: Dict[int, Dict[str, torch.Tensor]] = {}

        self._apply_stage_trainability(self.config.stage)
        self._init_amp_scaler()
        self.optimizer = self._build_optimizer()
        self.ema = EMAModelTracker(self.raw_model, decay=self.config.ema_decay)
        self.global_step: int = 0

    @property
    def raw_model(self) -> GR00T2WorldActionModel:
        """Returns the unwrapped `GR00T2WorldActionModel` (strips DDP/DeepSpeed `.module`)."""
        m = self._deepspeed_engine.module if self._deepspeed_engine is not None else self.model
        while hasattr(m, "module") and isinstance(getattr(m, "module"), nn.Module):
            m = getattr(m, "module")
        return m  # type: ignore[return-value]

    def _init_amp_scaler(self) -> None:
        if (
            self.config.use_amp
            and self.config.amp_dtype == "float16"
            and self.device.type == "cuda"
        ):
            self._scaler = torch.amp.GradScaler("cuda")
        else:
            self._scaler = None

    @staticmethod
    def _set_requires_grad(module: Optional[nn.Module], flag: bool) -> None:
        if module is None:
            return
        for p in module.parameters():
            p.requires_grad = flag

    def _apply_stage_trainability(self, stage: str) -> None:
        """
        Configures exact parameter freeze/unfreeze and LoRA adapter state for `stage`:
          - Always freezes `vae` and `text_encoder`.
          - Transitions OUT of LoRA cleanly merge & unwrap all `LoRALinear` layers first!
          - `stage1`: DiT + camera_view_embedding trainable; router frozen (video-only).
          - `stage2`, `stage3`, `sft`, `visual_steering`: DiT + camera_view_embedding + router trainable.
          - `lora`: ONLY Rank-32 LoRA adapters in DiT trainable (everything else frozen).
          - `h2s` (App. B.5): DiT trainable EXCEPT `dit.final_layer` (video output proj) frozen,
            `router.action_decoders` frozen, `camera_view_embedding` frozen.
        """
        base = self.raw_model
        st = stage.strip().lower()

        if self.config.use_lora or st == "lora":
            apply_lora_to_dit(
                base,
                rank=self.config.lora_rank,
                alpha=self.config.lora_alpha,
                dropout=self.config.lora_dropout,
                target_mode=self.config.lora_target_mode,
            )
        else:
            # Leaving LoRA stage -> merge & unwrap adapters cleanly before unfreezing base params!
            if getattr(base, "lora_applied", False):
                merge_lora_weights(base, unwrap_linear=True)

            # Start by freezing everything, then selectively unfreeze per stage recipe
            self._set_requires_grad(base, False)
            self._set_requires_grad(getattr(base, "dit", None), True)

            if st == "stage1":
                self._set_requires_grad(getattr(base, "camera_view_embedding", None), True)
                self._set_requires_grad(getattr(base, "router", None), False)
            elif st in ("h2s", "human_to_sim"):
                # App. B.5: update DiT only; freeze action decoder & video output projection!
                dit = getattr(base, "dit", None)
                if dit is not None:
                    self._set_requires_grad(getattr(dit, "final_layer", None), False)
                router = getattr(base, "router", None)
                if router is not None:
                    self._set_requires_grad(getattr(router, "state_encoders", None), False)
                    self._set_requires_grad(getattr(router, "action_encoders", None), False)
                    self._set_requires_grad(getattr(router, "action_decoders", None), False)
                self._set_requires_grad(getattr(base, "camera_view_embedding", None), False)
            else:
                # stage2, stage3, sft, visual_steering: full WAM (DiT + camera emb + router)
                self._set_requires_grad(getattr(base, "camera_view_embedding", None), True)
                self._set_requires_grad(getattr(base, "router", None), True)

            # Frozen foundation encoders ALWAYS remain frozen in eval mode
            self._set_requires_grad(getattr(base, "vae", None), False)
            self._set_requires_grad(getattr(base, "text_encoder", None), False)

        dit_mod = getattr(base, "dit", None)
        if dit_mod is not None and hasattr(dit_mod, "enable_gradient_checkpointing"):
            dit_mod.enable_gradient_checkpointing(bool(self.config.enable_gradient_checkpointing))

    def _build_optimizer(self) -> torch.optim.Optimizer:
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError(f"Model has no trainable parameters for stage '{self.config.stage}'.")
        return torch.optim.AdamW(
            trainable_params,
            lr=self.config.learning_rate,
            betas=(0.9, 0.95),
            weight_decay=self.config.weight_decay,
        )

    def wrap_distributed(
        self,
        backend: Optional[Literal["none", "ddp", "deepspeed_zero2"]] = None,
        find_unused_parameters: bool = True,
        micro_batch_size_per_gpu: int = 16,
        allow_fallback: bool = False,
    ) -> str:
        """
        Wraps the trainer with real PyTorch DDP or DeepSpeed ZeRO-2.
        Returns the active backend name (`"none"`, `"ddp"`, or `"deepspeed_zero2"`).
        """
        target = backend or self.config.distributed_backend
        if target == "none":
            return "none"

        if target == "ddp":
            if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
                if allow_fallback:
                    return "none"
                raise RuntimeError(
                    "PyTorch DDP requested, but `torch.distributed` process group is not initialized."
                )
            device_ids = [self.device.index] if self.device.type == "cuda" else None
            self.model = nn.parallel.DistributedDataParallel(
                self.raw_model,
                device_ids=device_ids,
                find_unused_parameters=find_unused_parameters,
            )
            self._is_ddp = True
            self.optimizer = self._build_optimizer()
            return "ddp"

        if target == "deepspeed_zero2":
            if not HAS_DEEPSPEED or deepspeed is None:
                if allow_fallback:
                    return "none"
                raise ImportError(
                    "DeepSpeed ZeRO-2 requested, but `deepspeed` is not installed in this environment."
                )
            ds_cfg = self.get_deepspeed_zero2_config(
                micro_batch_size_per_gpu=micro_batch_size_per_gpu,
                gradient_accumulation_steps=self.config.grad_accum_steps,
            )
            trainable = [p for p in self.raw_model.parameters() if p.requires_grad]
            engine, opt, _, _ = deepspeed.initialize(
                model=self.raw_model,
                model_parameters=trainable,
                config=ds_cfg,
            )
            self._deepspeed_engine = engine
            self.model = engine
            self.optimizer = opt
            return "deepspeed_zero2"

        raise ValueError(f"Unsupported distributed backend '{target}'.")

    def configure_stage(self, stage: str, **overrides: Any) -> TrainerConfig:
        """
        Switches the trainer cleanly between `"stage1"`, `"stage2"`, `"stage3"`, `"sft"`,
        `"lora"`, `"h2s"`, and `"visual_steering"` (properly merging/unwrapping LoRA and
        re-configuring trainable parameters, optimizer, EMA, RTC injector, and window sampler).
        """
        new_cfg = TrainerConfig.for_stage(stage, **overrides)
        self.config = new_cfg

        self._apply_stage_trainability(self.config.stage)
        self._init_amp_scaler()
        self._grad_accum_counter = 0

        self.rtc_injector.default_prefix_len = self.config.rtc_prefix_len
        self.rtc_injector.noise_std = self.config.rtc_noise_std
        self.rtc_injector.anneal_steps = self.config.rtc_anneal_steps
        self.rtc_injector.enable_annealing = self.config.rtc_enable_annealing
        self.rtc_injector.anneal_mode = self.config.rtc_anneal_mode

        self.window_sampler.num_windows_per_episode = self.config.num_windows_per_episode
        self.window_sampler.uniform_floor = self.config.uniform_floor
        self.window_sampler.tau_grid = self.config.window_eval_tau_grid
        self.window_sampler.t_hist = self.config.window_eval_t_hist
        self.window_sampler.t_future = self.config.window_eval_t_future

        self.optimizer = self._build_optimizer()
        self.ema.register_from_model(self.raw_model)
        return self.config

    def merge_lora(self, unwrap_linear: bool = True) -> GR00T2WorldActionModel:
        """Merges Rank-32 LoRA adapters back into base DiT linear weights for zero-overhead inference."""
        return merge_lora_weights(self.raw_model, unwrap_linear=unwrap_linear)

    def compute_lr_at_step(self, step: int) -> float:
        """
        Computes learning rate according to `config.lr_schedule`:
          - `"cosine"`: linear warmup -> cosine decay to `min_learning_rate`.
          - `"wsd"` (Warmup-Stable-Decay, App. G.2): linear warmup -> constant plateau ->
            linear decay over the final `wsd_decay_steps` down to `min_learning_rate`.
        """
        warmup = max(1, int(self.config.warmup_steps))
        max_s = max(warmup + 1, int(self.config.max_steps))
        max_lr = float(self.config.learning_rate)
        min_lr = float(self.config.min_learning_rate)

        if step < warmup:
            return max_lr * float(step + 1) / float(warmup)
        if step >= max_s:
            return min_lr

        if self.config.lr_schedule == "wsd":
            decay_len = min(max(1, int(self.config.wsd_decay_steps)), max_s - warmup)
            decay_start = max_s - decay_len
            if step < decay_start:
                return max_lr
            progress = float(step - decay_start) / float(max(decay_len, 1))
            return max_lr + (min_lr - max_lr) * progress

        progress = float(step - warmup) / float(max_s - warmup)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (max_lr - min_lr) * cosine

    def _update_learning_rate(self, step: int) -> float:
        lr = self.compute_lr_at_step(step)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def compute_rtc_anneal_factor(self, step: Optional[int] = None) -> float:
        """
        Computes the 5k-step Noisy-Prefix RTC schedule factor in `(0.0, 1.0]`.
        When `config.rtc_enable_annealing=True`, this factor directly modulates
        `rtc_injector`'s effective noise std and/or prefix conditioning probability.
        """
        s = self.global_step if step is None else int(step)
        anneal = max(1, int(self.config.rtc_anneal_steps))
        return min(1.0, float(s + 1) / float(anneal))

    def pack_multimodal_sequences(
        self,
        sequences: Sequence[torch.Tensor],
        action_masks: Optional[Sequence[torch.Tensor]] = None,
        pad_to_max_tokens: bool = False,
    ) -> List[PackedSequenceBatch]:
        """Packs heterogeneous-length multimodal token sequences via true FFD up to 32,768 tokens."""
        return self.sequence_packer.pack_sequences(
            sequences=sequences,
            pad_to_max_tokens=pad_to_max_tokens,
            action_masks=action_masks,
        )

    def prepare_loss_proportional_windows(
        self,
        episodes: Sequence[Dict[str, Any]],
        window_horizon: int = 16,
        eval_batch_size: int = 16,
        seed: int = 1234,
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        """
        Precomputes deterministic multi-`tau` loss-proportional sampling tables across
        `N=100` windows per episode (App. A.3) for post-training SFT / Rank-32 LoRA.
        """
        self._episode_window_cache.clear()
        for ep_idx, ep in enumerate(episodes):
            self._episode_window_cache[ep_idx] = self.window_sampler.evaluate_episode_windows(
                model=self.raw_model,
                episode=ep,
                window_horizon=window_horizon,
                eval_batch_size=eval_batch_size,
                lambda_video=self.config.lambda_video,
                lambda_action=self.config.lambda_action,
                seed=seed + ep_idx * 97,
            )
        return self._episode_window_cache

    def sample_loss_proportional_batch(
        self,
        episodes: Sequence[Dict[str, Any]],
        batch_size: int = 4,
        window_horizon: int = 16,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        """
        Samples a training batch using `LossProportionalWindowSampler` over cached episode
        window loss distributions (auto-evaluating episodes on first call if cache is empty).
        """
        if not episodes:
            raise ValueError("`episodes` must be non-empty.")
        if len(self._episode_window_cache) != len(episodes):
            self.prepare_loss_proportional_windows(episodes, window_horizon=window_horizon)

        hist_list, fut_list, state_list, act_list, instr_list = [], [], [], [], []
        emb_tag = str(episodes[0].get("embodiment", "yam"))
        for _ in range(int(batch_size)):
            ep_idx = int(torch.randint(0, len(episodes), (1,), generator=generator).item())
            ep = episodes[ep_idx]
            info = self._episode_window_cache[ep_idx]
            sampled = self.window_sampler.sample_windows(
                window_losses=info["window_losses"],
                num_samples=1,
                window_starts=info["window_starts"],
                generator=generator,
            )
            s_idx = int(sampled["sampled_window_starts"][0].item())
            hv, fv, st0, ac = LossProportionalWindowSampler._slice_window_tensors(
                episode=ep,
                start_idx=s_idx,
                window_horizon=window_horizon,
                t_hist=self.window_sampler.t_hist,
                t_future=self.window_sampler.t_future,
            )
            hist_list.append(hv)
            fut_list.append(fv)
            state_list.append(st0)
            act_list.append(ac)
            instr_list.append(str(ep.get("instruction", "Manipulate object.")))

        return {
            "history_video": torch.stack(hist_list, dim=0),
            "future_video": torch.stack(fut_list, dim=0),
            "instructions": instr_list,
            "state": torch.stack(state_list, dim=0),
            "actions": torch.stack(act_list, dim=0),
            "embodiment_tag": emb_tag,
        }

    def train_lora_on_episodes(
        self,
        episodes: Sequence[Dict[str, Any]],
        num_steps: int = 10,
        batch_size: int = 4,
        window_horizon: int = 16,
        seed: int = 42,
    ) -> List[Dict[str, Any]]:
        """
        End-to-end Dexter-50 Rank-32 LoRA post-training loop combining:
          1. Frozen-model loss evaluation across `N=100` windows/episode over fixed multi-`tau` grid.
          2. Rank-32 LoRA adaptation sampling windows via `LossProportionalWindowSampler`.
        """
        # Evaluate windows on frozen base model BEFORE applying LoRA (exact App. A.3 recipe!)
        self.prepare_loss_proportional_windows(
            episodes=episodes, window_horizon=window_horizon, seed=seed
        )
        if self.config.stage != "lora" or not self.config.use_lora:
            self.configure_stage("lora")

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        history: List[Dict[str, Any]] = []
        for _ in range(int(num_steps)):
            batch = self.sample_loss_proportional_batch(
                episodes=episodes,
                batch_size=batch_size,
                window_horizon=window_horizon,
                generator=gen,
            )
            history.append(self.train_step(batch))
        return history

    def _autocast_context(self) -> Any:
        if not self.config.use_amp:
            return nullcontext()
        dtype = torch.bfloat16 if self.config.amp_dtype == "bfloat16" else torch.float16
        return torch.amp.autocast(device_type=self.device.type, dtype=dtype)

    def _optimizer_step_and_ema(self, lr: float) -> float:
        trainable_with_grad = [
            p for p in self.model.parameters() if p.requires_grad and p.grad is not None
        ]
        if self._deepspeed_engine is not None:
            self._deepspeed_engine.step()
            grad_norm = 0.0
        else:
            if self._scaler is not None:
                self._scaler.unscale_(self.optimizer)
            grad_norm_t = (
                torch.nn.utils.clip_grad_norm_(
                    trainable_with_grad, max_norm=float(self.config.max_grad_norm)
                )
                if trainable_with_grad
                else torch.tensor(0.0)
            )
            grad_norm = float(grad_norm_t.item()) if isinstance(grad_norm_t, torch.Tensor) else float(grad_norm_t)
            if self._scaler is not None:
                self._scaler.step(self.optimizer)
                self._scaler.update()
            else:
                self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        self.ema.update(self.raw_model)
        self.global_step += 1
        return grad_norm

    def flush_grad_accum(self) -> Optional[float]:
        """Flushes any remaining accumulated microbatch gradients."""
        if self._grad_accum_counter == 0:
            return None
        lr = self._update_learning_rate(self.global_step)
        gn = self._optimizer_step_and_ema(lr)
        self._grad_accum_counter = 0
        return gn

    def train_step(
        self,
        batch: Dict[str, Any],
        stage: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes a single training microbatch (and steps optimizer every `grad_accum_steps`).

        CRITICAL FIXES vs prior version:
          - SINGLE-SOURCE RTC noise injection: injects `sigma=0.1` ONCE via `self.rtc_injector`
            and passes `inject_rtc_noise=False, prefix_already_noised=True` to `self.model(...)`.
          - Explicitly zeros `action_loss_mask[:, :d] = 0.0` on committed prefix slots.
          - Supports Stage 1 `video_only`, Stage 2 `action_valid_mask` (Human-1M 3D hand supervision),
            varlen `cu_seqlens`/`sample_ids`/`is_action_mask`, BF16 AMP, and grad accumulation!
        """
        if stage is not None and stage.strip().lower() != self.config.stage:
            self.configure_stage(stage)

        self.model.train()
        # Keep frozen encoders strictly in eval mode
        self.raw_model.vae.eval()
        self.raw_model.text_encoder.eval()

        lr = self._update_learning_rate(self.global_step)
        grad_accum = max(1, int(self.config.grad_accum_steps))
        if self._grad_accum_counter == 0 and self._deepspeed_engine is None:
            self.optimizer.zero_grad(set_to_none=True)

        history_video = batch["history_video"].to(self.device)
        future_video = (
            batch["future_video"].to(self.device)
            if batch.get("future_video") is not None
            else None
        )
        instructions = batch.get("instructions", "Manipulate the object.")
        embodiment_tag = batch.get("embodiment_tag", "yam")
        cu_seqlens = batch["cu_seqlens"].to(self.device) if batch.get("cu_seqlens") is not None else None
        sample_ids = batch["sample_ids"].to(self.device) if batch.get("sample_ids") is not None else None
        is_action_mask = (
            batch["is_action_mask"].to(self.device) if batch.get("is_action_mask") is not None else None
        )
        text_attention_mask = (
            batch["text_attention_mask"].to(self.device)
            if batch.get("text_attention_mask") is not None
            else None
        )

        # Stage 1: Single-view video generation pretraining (lambda_v=1.0, lambda_a=0.0, video_only=True)
        video_only = self.config.stage == "stage1"
        rtc_eff_std = 0.0
        rtc_applied = False
        prefix_already_noised = False

        if video_only:
            if history_video.dim() == 6 and history_video.shape[1] > 1:
                history_video = history_video[:, :1]
            if future_video is not None and future_video.dim() == 6 and future_video.shape[1] > 1:
                future_video = future_video[:, :1]
            state = None
            actions = None
            action_loss_mask = None
            action_valid_mask = None
            committed_prefix = None
            lambda_v = 1.0
            lambda_a = 0.0
        else:
            state = batch["state"].to(self.device) if batch.get("state") is not None else None
            actions = batch["actions"].to(self.device) if batch.get("actions") is not None else None
            action_loss_mask = (
                batch["action_loss_mask"].to(self.device)
                if batch.get("action_loss_mask") is not None
                else None
            )
            action_valid_mask = (
                batch["action_valid_mask"].to(self.device)
                if batch.get("action_valid_mask") is not None
                else None
            )
            lambda_v = float(self.config.lambda_video)
            lambda_a = float(self.config.lambda_action)

            committed_prefix = batch.get("committed_action_prefix")
            if committed_prefix is not None:
                committed_prefix = committed_prefix.to(self.device)
                prefix_already_noised = bool(batch.get("prefix_already_noised", True))
                rtc_applied = True
                if actions is not None:
                    action_loss_mask = NoisyPrefixRTCInjector.build_action_loss_mask(
                        action_shape=tuple(actions.shape),
                        prefix_len=int(committed_prefix.shape[1]),
                        base_mask=action_loss_mask,
                        device=self.device,
                        dtype=actions.dtype,
                    )
            elif self.config.enable_noisy_prefix_rtc and actions is not None:
                if self.rtc_injector.should_apply_prefix(step=self.global_step):
                    self.rtc_injector.train(True)
                    rtc_eff_std = self.rtc_injector.compute_effective_noise_std(step=self.global_step)
                    committed_prefix, _ = self.rtc_injector.extract_committed_prefix(
                        actions,
                        prefix_len=self.config.rtc_prefix_len,
                        inject_noise=True,
                        step=self.global_step,
                    )
                    prefix_already_noised = True
                    rtc_applied = True
                    action_loss_mask = NoisyPrefixRTCInjector.build_action_loss_mask(
                        action_shape=tuple(actions.shape),
                        prefix_len=int(committed_prefix.shape[1]),
                        base_mask=action_loss_mask,
                        device=self.device,
                        dtype=actions.dtype,
                    )

        with self._autocast_context():
            forward_out = self.model(
                history_video=history_video,
                future_video=future_video,
                instructions=instructions,
                state=state,
                actions=actions,
                embodiment_tag=embodiment_tag,
                lambda_video=lambda_v,
                lambda_action=lambda_a,
                action_loss_mask=action_loss_mask,
                action_valid_mask=action_valid_mask,
                video_only=video_only,
                committed_action_prefix=committed_prefix,
                inject_rtc_noise=False,  # SINGLE-SOURCE: noise already injected by rtc_injector!
                prefix_already_noised=prefix_already_noised,
                text_attention_mask=text_attention_mask,
                cu_seqlens=cu_seqlens,
                sample_ids=sample_ids,
                is_action_mask=is_action_mask,
            )
            loss: torch.Tensor = forward_out["loss"]
            scaled_loss = loss / float(grad_accum)

        if self._deepspeed_engine is not None:
            self._deepspeed_engine.backward(scaled_loss)
        elif self._scaler is not None:
            self._scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        self._grad_accum_counter += 1
        stepped = False
        grad_norm = 0.0
        rtc_factor = (
            self.compute_rtc_anneal_factor(self.global_step)
            if self.config.enable_noisy_prefix_rtc
            else 0.0
        )

        if self._grad_accum_counter >= grad_accum:
            grad_norm = self._optimizer_step_and_ema(lr)
            self._grad_accum_counter = 0
            stepped = True

        return {
            "step": self.global_step,
            "stepped": stepped,
            "stage": self.config.stage,
            "loss": float(loss.detach().item()),
            "loss_video": float(forward_out["loss_video"].detach().item()),
            "loss_action": float(forward_out["loss_action"].detach().item()),
            "lr": lr,
            "grad_norm": grad_norm,
            "rtc_anneal_factor": rtc_factor,
            "rtc_effective_noise_std": rtc_eff_std,
            "rtc_applied": rtc_applied,
            "lambda_video": lambda_v,
            "lambda_action": lambda_a,
        }

    def get_deepspeed_zero2_config(
        self,
        micro_batch_size_per_gpu: int = 16,
        gradient_accumulation_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        return build_deepspeed_zero2_config(
            train_micro_batch_size_per_gpu=micro_batch_size_per_gpu,
            gradient_accumulation_steps=(
                self.config.grad_accum_steps
                if gradient_accumulation_steps is None
                else int(gradient_accumulation_steps)
            ),
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            max_grad_norm=self.config.max_grad_norm,
            use_bf16=(self.config.amp_dtype == "bfloat16"),
        )

    def save_checkpoint(
        self,
        checkpoint_path: Union[str, Path],
        shard_mixer: Optional[DeterministicShardMixer] = None,
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Atomically saves a fault-tolerant stateful training checkpoint via sibling `.tmp` +
        `os.replace`, storing `TrainerConfig`, weights, optimizer, EMA, RNG state, and
        `DeterministicShardMixer` state (App. K.4.5).
        """
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rng_state: Dict[str, Any] = {"cpu": torch.get_rng_state()}
        if torch.cuda.is_available():
            rng_state["cuda"] = torch.cuda.get_rng_state_all()

        payload: Dict[str, Any] = {
            "global_step": self.global_step,
            "trainer_config": self.config.to_dict(),
            "model_state_dict": {k: v.detach().cpu() for k, v in self.raw_model.state_dict().items()},
            "optimizer_state_dict": self.optimizer.state_dict(),
            "ema_state_dict": self.ema.state_dict(),
            "shard_mixer_state": shard_mixer.state_dict() if shard_mixer is not None else None,
            "rng_state": rng_state,
            "extra_state": extra_state or {},
        }
        tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
        return path

    def load_checkpoint(
        self,
        checkpoint_path: Union[str, Path],
        shard_mixer: Optional[DeterministicShardMixer] = None,
        strict: bool = True,
        restore_config: bool = True,
        restore_rng: bool = False,
    ) -> Dict[str, Any]:
        """
        Restores `TrainerConfig`, stage/LoRA structure, model weights, optimizer state, EMA,
        step counter, optional RNG state, and `DeterministicShardMixer` state from disk.
        """
        path = Path(checkpoint_path)
        try:
            payload = torch.load(path, map_location=self.device, weights_only=True)
        except Exception:
            # Checkpoints with optimizer/extra Python metadata require `weights_only=False`
            payload = torch.load(path, map_location=self.device, weights_only=False)

        if restore_config and isinstance(payload.get("trainer_config"), dict):
            restored_cfg = TrainerConfig.from_dict(payload["trainer_config"])
            self.config = restored_cfg
            self._apply_stage_trainability(self.config.stage)
            self._init_amp_scaler()
            self.rtc_injector.default_prefix_len = self.config.rtc_prefix_len
            self.rtc_injector.noise_std = self.config.rtc_noise_std
            self.rtc_injector.anneal_steps = self.config.rtc_anneal_steps
            self.rtc_injector.enable_annealing = self.config.rtc_enable_annealing
            self.rtc_injector.anneal_mode = self.config.rtc_anneal_mode
            self.optimizer = self._build_optimizer()
            self.ema.register_from_model(self.raw_model)

        self.global_step = int(payload.get("global_step", 0))
        self.raw_model.load_state_dict(payload["model_state_dict"], strict=strict)
        if "optimizer_state_dict" in payload:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        if "ema_state_dict" in payload:
            self.ema.load_state_dict(payload["ema_state_dict"])
        if shard_mixer is not None and payload.get("shard_mixer_state") is not None:
            shard_mixer.load_state_dict(payload["shard_mixer_state"])
        if restore_rng and isinstance(payload.get("rng_state"), dict):
            cpu_s = payload["rng_state"].get("cpu")
            if isinstance(cpu_s, torch.Tensor):
                torch.set_rng_state(cpu_s.cpu().to(torch.uint8))
            cuda_s = payload["rng_state"].get("cuda")
            if torch.cuda.is_available() and isinstance(cuda_s, list):
                torch.cuda.set_rng_state_all([t.cpu().to(torch.uint8) for t in cuda_s])
        return payload
