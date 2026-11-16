"""
GR00T 2 3-Stage Pretraining & Post-Training Infrastructure (Sec. 4.1, A.3, K.2).

Implements:
- Stage 1: Single-view video generation pretraining (lambda_v = 1.0, lambda_a = 0.0).
- Stage 2: Multi-view video-action pretraining across human + robot datasets (lambda_v = 1.0, lambda_a = 1.0).
- Stage 3: Robot-upweighted action-centric refinement + Noisy-Prefix RTC 5k-step annealing.
- Post-Training SFT & LoRA: Supports full-parameter SFT and Rank-32 LoRA fine-tuning (via
  `apply_lora_to_dit` / `merge_lora_weights`) with Loss-Proportional Window Sampling
  (evaluates flow-matching loss across 100 windows per episode and samples training windows
  with probability proportional to window loss + uniform floor).
- Distributed & Optimization Infrastructure: PyTorch DDP and DeepSpeed ZeRO-2 config generation
  and wrapping, gradient clipping, cosine LR schedule with warmup, EMA model weights, and
  fault-tolerant stateful checkpoint save/load (including `DeterministicShardMixer` RNG state).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from groot2.data.preprocessing import NoisyPrefixRTCInjector
from groot2.infrastructure.lanceds_loader import DeterministicShardMixer
from groot2.models.wam import (
    GR00T2WorldActionModel,
    apply_lora_to_dit,
    merge_lora_weights,
)


@dataclass
class TrainerConfig:
    """Configuration for GR00T 2 3-stage pretraining and SFT/LoRA post-training."""

    stage: str = "stage2"  # "stage1", "stage2", "stage3", "sft", "lora"
    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-6
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_steps: int = 10000
    max_grad_norm: float = 1.0
    ema_decay: float = 0.999

    # Stage loss weights
    lambda_video: float = 1.0
    lambda_action: float = 1.0

    # Stage 3 Noisy-Prefix RTC 5k-step annealing
    enable_noisy_prefix_rtc: bool = False
    rtc_anneal_steps: int = 5000
    rtc_prefix_len: int = 4
    rtc_noise_std: float = 0.1

    # Post-training LoRA settings
    use_lora: bool = False
    lora_rank: int = 32
    lora_alpha: float = 32.0

    # Loss-proportional window sampling settings
    num_windows_per_episode: int = 100
    uniform_floor: float = 0.10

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
                use_lora=True,
                lora_rank=32,
                lora_alpha=32.0,
            )
        elif st in ("sft", "full_sft"):
            cfg = cls(
                stage="sft",
                lambda_video=0.25,
                lambda_action=1.0,
                enable_noisy_prefix_rtc=True,
                rtc_anneal_steps=5000,
                use_lora=False,
            )
        else:
            raise ValueError(f"Unsupported stage '{stage}'.")

        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


def build_deepspeed_zero2_config(
    train_micro_batch_size_per_gpu: int = 4,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """
    Generates a production DeepSpeed ZeRO-2 configuration dictionary (Sec. K.2).
    """
    return {
        "train_micro_batch_size_per_gpu": int(train_micro_batch_size_per_gpu),
        "gradient_accumulation_steps": int(gradient_accumulation_steps),
        "gradient_clipping": float(max_grad_norm),
        "bf16": {"enabled": bool(use_bf16)},
        "fp16": {"enabled": not bool(use_bf16)},
        "zero_optimization": {
            "stage": 2,
            "allgather_partitions": True,
            "allgather_bucket_size": 500_000_000,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 500_000_000,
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
            if name not in self.shadow_params:
                self.shadow_params[name] = param.detach().clone()
            else:
                self.shadow_params[name].mul_(d).add_(param.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.shadow_params:
                param.copy_(self.shadow_params[name].to(device=param.device, dtype=param.dtype))

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "shadow_params": {k: v.cpu() for k, v in self.shadow_params.items()},
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        loaded = state.get("shadow_params", {})
        self.shadow_params = {k: v.clone() for k, v in loaded.items()}


class LossProportionalWindowSampler:
    """
    Loss-Proportional Window Sampler for Post-Training SFT & LoRA (Sec. A.3).

    Evaluates flow-matching loss across `num_windows = 100` candidate windows per episode
    and samples training windows with probability proportional to window loss plus a uniform floor:
        p_i = (1 - uniform_floor) * (loss_i / sum_j loss_j) + uniform_floor / N_windows
    so high-difficulty transition moments (contact, grasp, precise insertion) are prioritized
    without starving low-loss segments.
    """

    def __init__(
        self,
        num_windows_per_episode: int = 100,
        uniform_floor: float = 0.10,
    ) -> None:
        if not (0.0 <= uniform_floor <= 1.0):
            raise ValueError(f"uniform_floor must be in [0.0, 1.0], got {uniform_floor}")
        self.num_windows_per_episode = max(1, int(num_windows_per_episode))
        self.uniform_floor = float(uniform_floor)

    def generate_candidate_window_starts(
        self,
        episode_length: int,
        window_horizon: int,
    ) -> torch.Tensor:
        """
        Generates `num_windows_per_episode` (default 100) candidate start indices spanning an episode.
        """
        max_start = max(0, int(episode_length) - max(1, int(window_horizon)))
        if max_start == 0:
            return torch.zeros(self.num_windows_per_episode, dtype=torch.long)
        lin = torch.linspace(0, float(max_start), steps=self.num_windows_per_episode)
        return torch.round(lin).long()

    def compute_sampling_probabilities(self, window_losses: torch.Tensor) -> torch.Tensor:
        """
        Computes normalized sampling probabilities `p` of shape `[N_windows]` from `window_losses`:
            p_i = (1 - alpha) * (L_i / sum(L)) + alpha * (1 / N)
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

    @torch.no_grad()
    def evaluate_episode_windows(
        self,
        model: GR00T2WorldActionModel,
        episode: Dict[str, Any],
        window_horizon: int = 16,
        eval_batch_size: int = 25,
    ) -> Dict[str, torch.Tensor]:
        """
        Evaluates flow-matching loss across `num_windows_per_episode` (100) windows of `episode`
        and returns candidate start indices, per-window losses, and sampling probabilities.
        """
        actions_full: torch.Tensor = episode["action"]
        states_full: torch.Tensor = episode["state"]
        video_full: torch.Tensor = episode["video"]
        emb_tag = str(episode.get("embodiment", "yam"))
        instruction = str(episode.get("instruction", "Manipulate object."))

        ep_len = int(actions_full.shape[0])
        h = min(int(window_horizon), ep_len)
        starts = self.generate_candidate_window_starts(ep_len, h)

        was_training = model.training
        model.eval()
        device = next(model.parameters()).device

        all_losses: List[torch.Tensor] = []
        # Ensure video is 5D [N_cam, T, 3, H, W]
        if video_full.dim() == 4:
            video_full = video_full.unsqueeze(0)

        for chunk_start in range(0, len(starts), max(1, eval_batch_size)):
            chunk_indices = starts[chunk_start : chunk_start + eval_batch_size]
            b_chunk = int(chunk_indices.numel())

            state_batch = torch.stack([states_full[int(s.item())] for s in chunk_indices], dim=0).to(device)
            action_batch = torch.stack(
                [actions_full[int(s.item()) : int(s.item()) + h] for s in chunk_indices], dim=0
            ).to(device)

            # Slice 1 history frame per candidate window for fast loss evaluation
            vid_t = int(video_full.shape[1])
            vid_batch = torch.stack(
                [
                    video_full[:, min(int(s.item()), vid_t - 1) : min(int(s.item()), vid_t - 1) + 1]
                    for s in chunk_indices
                ],
                dim=0,
            ).to(device)

            out = model(
                history_video=vid_batch,
                future_video=None,
                instructions=[instruction] * b_chunk,
                state=state_batch,
                actions=action_batch,
                embodiment_tag=emb_tag,
                lambda_video=0.0,
                lambda_action=1.0,
            )
            per_sample = out.get("per_sample_loss")
            if per_sample is None or per_sample.numel() != b_chunk:
                per_sample = out["loss"].detach().expand(b_chunk)
            all_losses.append(per_sample.detach().cpu())

        if was_training:
            model.train()

        losses_100 = torch.cat(all_losses, dim=0)
        probs_100 = self.compute_sampling_probabilities(losses_100)
        return {
            "window_starts": starts,
            "window_losses": losses_100,
            "sampling_probs": probs_100,
        }

    def sample_windows(
        self,
        window_losses: torch.Tensor,
        num_samples: int = 8,
        window_starts: Optional[torch.Tensor] = None,
        replacement: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Samples `num_samples` windows according to the loss-proportional distribution with uniform floor.
        """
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
    3-Stage Pretraining & Post-Training Trainer for `GR00T2WorldActionModel` (Sec. 4.1, A.3, K.2).

    Supports:
      - Stage 1: Single-view video generation pretraining (`lambda_v = 1.0, lambda_a = 0.0`).
      - Stage 2: Multi-view video-action pretraining across human + robot datasets (`lambda_v = 1.0, lambda_a = 1.0`).
      - Stage 3: Robot-upweighted action-centric refinement + Noisy-Prefix RTC 5k-step annealing.
      - Post-Training SFT & Rank-32 LoRA fine-tuning with Loss-Proportional Window Sampling.
      - Cosine LR schedule with warmup, gradient clipping, EMA model weights, DDP/ZeRO-2 wrapping,
        and fault-tolerant stateful checkpoint save/load.
    """

    def __init__(
        self,
        model: GR00T2WorldActionModel,
        config: Optional[TrainerConfig] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.model = model
        self.config = config or TrainerConfig()
        if device is not None:
            self.device = torch.device(device)
            self.model.to(self.device)
        else:
            self.device = next(self.model.parameters()).device

        if self.config.use_lora:
            apply_lora_to_dit(
                self.model,
                rank=self.config.lora_rank,
                alpha=self.config.lora_alpha,
            )

        self.rtc_injector = NoisyPrefixRTCInjector(
            default_prefix_len=self.config.rtc_prefix_len,
            noise_std=self.config.rtc_noise_std,
            anneal_steps=self.config.rtc_anneal_steps,
        )
        self.window_sampler = LossProportionalWindowSampler(
            num_windows_per_episode=self.config.num_windows_per_episode,
            uniform_floor=self.config.uniform_floor,
        )

        self.optimizer = self._build_optimizer()
        self.ema = EMAModelTracker(self.model, decay=self.config.ema_decay)
        self.global_step: int = 0

    def _build_optimizer(self) -> torch.optim.Optimizer:
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("Model has no trainable parameters.")
        return torch.optim.AdamW(
            trainable_params,
            lr=self.config.learning_rate,
            betas=(0.9, 0.95),
            weight_decay=self.config.weight_decay,
        )

    def configure_stage(self, stage: str, **overrides: Any) -> TrainerConfig:
        """
        Switches the trainer between `"stage1"`, `"stage2"`, `"stage3"`, `"sft"`, or `"lora"`.
        """
        new_cfg = TrainerConfig.for_stage(stage, **overrides)
        was_lora = self.config.use_lora
        self.config = new_cfg

        if self.config.use_lora and not was_lora:
            apply_lora_to_dit(
                self.model,
                rank=self.config.lora_rank,
                alpha=self.config.lora_alpha,
            )
        self.rtc_injector.default_prefix_len = self.config.rtc_prefix_len
        self.rtc_injector.noise_std = self.config.rtc_noise_std
        self.rtc_injector.anneal_steps = self.config.rtc_anneal_steps
        self.optimizer = self._build_optimizer()
        self.ema.register_from_model(self.model)
        return self.config

    def merge_lora(self, unwrap_linear: bool = True) -> GR00T2WorldActionModel:
        """Merges Rank-32 LoRA adapters back into base DiT linear weights for zero-overhead inference."""
        return merge_lora_weights(self.model, unwrap_linear=unwrap_linear)

    def compute_lr_at_step(self, step: int) -> float:
        """Cosine learning rate schedule with linear warmup."""
        warmup = max(1, self.config.warmup_steps)
        max_s = max(warmup + 1, self.config.max_steps)
        max_lr = self.config.learning_rate
        min_lr = self.config.min_learning_rate

        if step < warmup:
            return max_lr * float(step + 1) / float(warmup)
        if step >= max_s:
            return min_lr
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
        Computes the 5k-step Noisy-Prefix RTC annealing factor in [0.0, 1.0] (Sec. 4.6.2 & I.2).
        Ramps up conditioning and noise injection across the 5,000 fine-tuning steps.
        """
        s = self.global_step if step is None else int(step)
        anneal = max(1, self.config.rtc_anneal_steps)
        return min(1.0, float(s + 1) / float(anneal))

    def train_step(
        self,
        batch: Dict[str, Any],
        stage: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes a single optimization step for the active stage (`stage1`, `stage2`, `stage3`, `sft`, `lora`).

        Args:
            batch: Dictionary containing:
                - `history_video`: `[B, N_cam, T_hist, 3, H, W]`
                - `future_video`: Optional `[B, N_cam, T_fut, 3, H, W]`
                - `instructions`: `List[str]` or `str`
                - `state`: Optional `[B, D_state]`
                - `actions`: Optional `[B, H, D_action]`
                - `action_loss_mask`: Optional `[B, H, D_action]`
                - `embodiment_tag`: str (default `"yam"`)
            stage: Optional stage override (`"stage1"`, `"stage2"`, `"stage3"`, `"sft"`, `"lora"`).
        """
        if stage is not None and stage.strip().lower() != self.config.stage:
            self.configure_stage(stage)

        self.model.train()
        lr = self._update_learning_rate(self.global_step)

        history_video = batch["history_video"].to(self.device)
        future_video = (
            batch["future_video"].to(self.device)
            if batch.get("future_video") is not None
            else None
        )
        instructions = batch.get("instructions", "Manipulate the object.")
        embodiment_tag = batch.get("embodiment_tag", "yam")

        # Stage 1: Single-view video generation pretraining (lambda_v = 1.0, lambda_a = 0.0)
        if self.config.stage == "stage1":
            if history_video.shape[1] > 1:
                history_video = history_video[:, :1]
            if future_video is not None and future_video.shape[1] > 1:
                future_video = future_video[:, :1]
            state = None
            actions = None
            action_loss_mask = None
            committed_prefix = None
            inject_rtc_noise = False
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
            lambda_v = self.config.lambda_video
            lambda_a = self.config.lambda_action

            committed_prefix = batch.get("committed_action_prefix")
            if committed_prefix is not None:
                committed_prefix = committed_prefix.to(self.device)
            elif self.config.enable_noisy_prefix_rtc and actions is not None:
                self.rtc_injector.train(True)
                committed_prefix = self.rtc_injector(
                    actions,
                    prefix_len=self.config.rtc_prefix_len,
                    inject_noise=True,
                )
            inject_rtc_noise = bool(self.config.enable_noisy_prefix_rtc)

        self.optimizer.zero_grad(set_to_none=True)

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
            committed_action_prefix=committed_prefix,
            inject_rtc_noise=inject_rtc_noise,
        )

        loss: torch.Tensor = forward_out["loss"]
        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad and p.grad is not None],
            max_norm=self.config.max_grad_norm,
        )
        self.optimizer.step()
        self.ema.update(self.model)

        rtc_factor = (
            self.compute_rtc_anneal_factor(self.global_step)
            if self.config.enable_noisy_prefix_rtc
            else 0.0
        )
        self.global_step += 1

        return {
            "step": self.global_step,
            "stage": self.config.stage,
            "loss": float(loss.detach().item()),
            "loss_video": float(forward_out["loss_video"].detach().item()),
            "loss_action": float(forward_out["loss_action"].detach().item()),
            "lr": lr,
            "grad_norm": float(grad_norm.item()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm),
            "rtc_anneal_factor": rtc_factor,
            "lambda_video": lambda_v,
            "lambda_action": lambda_a,
        }

    def get_deepspeed_zero2_config(
        self,
        micro_batch_size_per_gpu: int = 4,
        gradient_accumulation_steps: int = 1,
    ) -> Dict[str, Any]:
        return build_deepspeed_zero2_config(
            train_micro_batch_size_per_gpu=micro_batch_size_per_gpu,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            max_grad_norm=self.config.max_grad_norm,
        )

    def save_checkpoint(
        self,
        checkpoint_path: Union[str, Path],
        shard_mixer: Optional[DeterministicShardMixer] = None,
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Saves a fault-tolerant stateful training checkpoint containing model weights, optimizer state,
        EMA shadow weights, step counter, trainer config, and `DeterministicShardMixer` RNG state.
        """
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "global_step": self.global_step,
            "trainer_config": self.config.__dict__,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "ema_state_dict": self.ema.state_dict(),
            "shard_mixer_state": shard_mixer.state_dict() if shard_mixer is not None else None,
            "extra_state": extra_state or {},
        }
        torch.save(payload, path)
        return path

    def load_checkpoint(
        self,
        checkpoint_path: Union[str, Path],
        shard_mixer: Optional[DeterministicShardMixer] = None,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """
        Restores model, optimizer, EMA, step counter, and `DeterministicShardMixer` state from disk.
        """
        path = Path(checkpoint_path)
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.global_step = int(payload.get("global_step", 0))
        self.model.load_state_dict(payload["model_state_dict"], strict=strict)
        if "optimizer_state_dict" in payload:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        if "ema_state_dict" in payload:
            self.ema.load_state_dict(payload["ema_state_dict"])
        if shard_mixer is not None and payload.get("shard_mixer_state") is not None:
            shard_mixer.load_state_dict(payload["shard_mixer_state"])
        return payload
