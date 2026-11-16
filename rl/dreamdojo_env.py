"""DreamDojo Action-Conditioned Neural World Simulator (Sec. 6.3 & F.5, Eqs. 19-20).

Implements:
- `MultiViewCanvasTiler`:
    * `YAM` mode: Tiles 4 camera views into a 2 x 2 canvas at 480 x 640 (240 x 320 per tile).
    * `DROID` mode: Tiles 3 camera views into a 1 x 3 canvas at 180 x 960 (180 x 320 per tile),
      zero-padded along height to 192 x 960 so both spatial dimensions are divisible by 16.
- Eq. (19) — Autoregressive Chunk-Level Latent Rollout (`DreamDojoLatentWorldModel`):
    Generates N_f = 12 future latent frames F_r conditioned on N_c = 2 context latent frames C_r
    and action chunk A_r, then updates context via sliding tail:
        C_{r+1} = Tail_2([C_r, F_r]).
- Eq. (20) — Conditioning Latent Noise Augmentation (`ConditioningLatentNoiseAugmenter`):
    Perturbs context latents C with discrete noise levels:
        C_tilde = (1 - sigma) * C + sigma * eps,   eps ~ N(0, I),
    where sigma in {0.0, 0.0245, 0.0480, 0.0925} is sampled with probabilities {0.2, 0.2, 0.4, 0.2}.
- `VideoMAERewardDetector`:
    Spatiotemporal 3D patch tubelet transformer binary classifier that inspects decoded canvas
    video frames and predicts task success probability p_succ in [0, 1] and episode termination.
- `DreamDojoEnv`:
    Gym-compatible neural world environment (`reset()`, `step(action_chunk)`) enabling direct RL
    (CPS-GRPO, Self-Imitation, and Residual SAC) completely inside the learned world model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Multi-View Tiled Video Canvas (YAM 2x2 @ 480x640, DROID 1x3 @ 180x960 -> 192x960)
# =============================================================================


class MultiViewCanvasTiler:
    """Multi-camera spatial canvas tiler and untiler for DreamDojo (Sec. 6.3 & F.5.1).

    - `YAM`: 4 camera views tiled into a `2 x 2` grid of `240 x 320` tiles -> `480 x 640` canvas.
      (Both 480 and 640 are divisible by 16: 480 = 30 * 16, 640 = 40 * 16).
    - `DROID`: 3 camera views tiled into a `1 x 3` row of `180 x 320` tiles -> `180 x 960`,
      zero-padded along height by 12 pixels to `192 x 960` so both dimensions are divisible by 16
      (192 = 12 * 16, 960 = 60 * 16).
    """

    YAM_TILE_SIZE: Tuple[int, int] = (240, 320)
    YAM_CANVAS_SIZE: Tuple[int, int] = (480, 640)

    DROID_TILE_SIZE: Tuple[int, int] = (180, 320)
    DROID_UNPADDED_SIZE: Tuple[int, int] = (180, 960)
    DROID_CANVAS_SIZE: Tuple[int, int] = (192, 960)

    def __init__(self, mode: str = "YAM") -> None:
        self.mode = mode.upper()
        if self.mode not in ("YAM", "DROID"):
            raise ValueError(f"Unsupported canvas mode '{mode}'. Expected 'YAM' or 'DROID'.")

    @property
    def canvas_hw(self) -> Tuple[int, int]:
        return self.YAM_CANVAS_SIZE if self.mode == "YAM" else self.DROID_CANVAS_SIZE

    @property
    def tile_hw(self) -> Tuple[int, int]:
        return self.YAM_TILE_SIZE if self.mode == "YAM" else self.DROID_TILE_SIZE

    @property
    def num_views(self) -> int:
        return 4 if self.mode == "YAM" else 3

    def _resize_views_if_needed(
        self,
        views: torch.Tensor,
        target_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """Resize [..., N_cam, C, H, W] to target_hw if H, W differ."""
        orig_shape = views.shape
        H, W = orig_shape[-2], orig_shape[-1]
        if (H, W) == target_hw:
            return views
        flat = views.reshape(-1, orig_shape[-3], H, W)
        resized = F.interpolate(flat, size=target_hw, mode="bilinear", align_corners=False)
        return resized.reshape(*orig_shape[:-2], target_hw[0], target_hw[1])

    def tile(self, views: torch.Tensor) -> torch.Tensor:
        """Tile multi-camera tensor [..., N_cam, C, H_tile, W_tile] into canvas [..., C, H_canv, W_canv]."""
        if views.ndim < 4:
            raise ValueError(f"Expected views with at least 4 dims [N_cam, C, H, W], got {views.shape}")

        N_cam = views.shape[-4]
        if self.mode == "YAM":
            if N_cam == 3:
                # Pad 4th quadrant with zeros if 3 cameras provided
                zero_cam = torch.zeros_like(views[..., :1, :, :, :])
                views = torch.cat([views, zero_cam], dim=-4)
            elif N_cam < 4:
                raise ValueError(f"YAM mode requires 3 or 4 camera views, got {N_cam}")
            views_4 = self._resize_views_if_needed(views[..., :4, :, :, :], self.YAM_TILE_SIZE)
            top_row = torch.cat([views_4[..., 0, :, :, :], views_4[..., 1, :, :, :]], dim=-1)
            bot_row = torch.cat([views_4[..., 2, :, :, :], views_4[..., 3, :, :, :]], dim=-1)
            canvas = torch.cat([top_row, bot_row], dim=-2)
            return canvas

        # DROID mode: 1 x 3 row at 180 x 960 -> zero-padded to 192 x 960
        if N_cam < 3:
            raise ValueError(f"DROID mode requires 3 camera views, got {N_cam}")
        views_3 = self._resize_views_if_needed(views[..., :3, :, :, :], self.DROID_TILE_SIZE)
        row_180x960 = torch.cat(
            [views_3[..., 0, :, :, :], views_3[..., 1, :, :, :], views_3[..., 2, :, :, :]],
            dim=-1,
        )
        # Pad height by 12 zeros at bottom (180 -> 192) so 192 % 16 == 0 and 960 % 16 == 0
        pad_h = self.DROID_CANVAS_SIZE[0] - self.DROID_UNPADDED_SIZE[0]  # 12
        canvas_192x960 = F.pad(row_180x960, (0, 0, 0, pad_h), mode="constant", value=0.0)
        return canvas_192x960

    def untile(self, canvas: torch.Tensor) -> torch.Tensor:
        """Inverse of `tile`: splits canvas [..., C, H_canv, W_canv] into [..., N_cam, C, H_tile, W_tile]."""
        if self.mode == "YAM":
            th, tw = self.YAM_TILE_SIZE
            v0 = canvas[..., :th, :tw]
            v1 = canvas[..., :th, tw : 2 * tw]
            v2 = canvas[..., th : 2 * th, :tw]
            v3 = canvas[..., th : 2 * th, tw : 2 * tw]
            return torch.stack([v0, v1, v2, v3], dim=-4)

        th, tw = self.DROID_TILE_SIZE
        unpadded = canvas[..., :th, :]
        v0 = unpadded[..., :, :tw]
        v1 = unpadded[..., :, tw : 2 * tw]
        v2 = unpadded[..., :, 2 * tw : 3 * tw]
        return torch.stack([v0, v1, v2], dim=-4)


# =============================================================================
# Eq. (20): Conditioning Latent Noise Augmentation
# =============================================================================


class ConditioningLatentNoiseAugmenter:
    """Discrete Conditioning Latent Noise Augmentation for DreamDojo Stabilization (Eq. 20).

    Perturbs context latents C via:
        C_tilde = (1 - sigma) * C + sigma * eps,   eps ~ N(0, I)
    where sigma in {0.0, 0.0245, 0.0480, 0.0925} is sampled with probabilities {0.2, 0.2, 0.4, 0.2}.
    """

    SIGMA_LEVELS: Tuple[float, ...] = (0.0, 0.0245, 0.0480, 0.0925)
    SIGMA_PROBS: Tuple[float, ...] = (0.2, 0.2, 0.4, 0.2)

    def __init__(
        self,
        sigma_levels: Sequence[float] = SIGMA_LEVELS,
        sigma_probs: Sequence[float] = SIGMA_PROBS,
    ) -> None:
        if len(sigma_levels) != len(sigma_probs):
            raise ValueError("sigma_levels and sigma_probs must have equal length")
        total_p = sum(sigma_probs)
        if abs(total_p - 1.0) > 1e-5:
            raise ValueError(f"sigma_probs must sum to 1.0, got {total_p}")
        self.sigma_levels = tuple(float(s) for s in sigma_levels)
        self.sigma_probs = tuple(float(p) for p in sigma_probs)

    def sample_sigma(
        self,
        batch_size: int = 1,
        device: Union[str, torch.device] = "cpu",
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Sample discrete noise levels sigma for a batch of size `batch_size`."""
        probs = torch.tensor(self.sigma_probs, dtype=torch.float32, device=device)
        levels = torch.tensor(self.sigma_levels, dtype=torch.float32, device=device)
        indices = torch.multinomial(probs, num_samples=batch_size, replacement=True, generator=generator)
        return levels[indices]

    def augment(
        self,
        context_latents: torch.Tensor,
        sigma_override: Optional[Union[float, torch.Tensor]] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply Eq. (20): C_tilde = (1 - sigma) * C + sigma * eps.

        Returns:
            Tuple of (C_tilde, sampled_sigma).
        """
        B = context_latents.shape[0]
        if sigma_override is None:
            sigma = self.sample_sigma(batch_size=B, device=context_latents.device, generator=generator)
        elif isinstance(sigma_override, (int, float)):
            sigma = torch.full((B,), float(sigma_override), dtype=context_latents.dtype, device=context_latents.device)
        else:
            sigma = sigma_override.to(device=context_latents.device, dtype=context_latents.dtype)

        sigma_b = sigma.view(B, *([1] * (context_latents.ndim - 1))).to(dtype=context_latents.dtype)
        eps = torch.randn(
            context_latents.shape,
            dtype=context_latents.dtype,
            device=context_latents.device,
            generator=generator,
        )
        c_tilde = (1.0 - sigma_b) * context_latents + sigma_b * eps
        return c_tilde, sigma


# =============================================================================
# Eq. (19): Autoregressive Chunk-Level Latent Rollout
# =============================================================================


def update_context_sliding_tail(
    context_latents: torch.Tensor,
    future_latents: torch.Tensor,
    n_context: int = 2,
    time_dim: int = 2,
) -> torch.Tensor:
    """Compute Eq. (19) sliding-tail context update: C_{r+1} = Tail_{N_c}([C_r, F_r]).

    Args:
        context_latents: Current context latents C_r of shape [B, C, N_c, H_lat, W_lat].
        future_latents: Generated future latents F_r of shape [B, C, N_f, H_lat, W_lat].
        n_context: Number of context latent frames N_c (default 2).
        time_dim: Temporal axis index (default 2 for [B, C, T, H, W]).

    Returns:
        Updated context latents C_{r+1} of shape [B, C, N_c, H_lat, W_lat].
    """
    concat = torch.cat([context_latents, future_latents], dim=time_dim)
    indices = torch.arange(
        concat.shape[time_dim] - n_context,
        concat.shape[time_dim],
        device=concat.device,
    )
    return torch.index_select(concat, dim=time_dim, index=indices)


class DreamDojoLatentWorldModel(nn.Module):
    """Action-Conditioned Autoregressive Latent World Model (Sec. 6.3, Eqs. 19-20).

    Takes N_c = 2 context latent frames C_r [B, C_lat, N_c, H_lat, W_lat] and an action chunk
    A_r [B, H_act, D_act], optionally applies Eq. (20) conditioning noise augmentation, and
    predicts N_f = 12 future latent frames F_r [B, C_lat, N_f, H_lat, W_lat], updating context via
    Eq. (19): C_{r+1} = Tail_2([C_r, F_r]).
    """

    def __init__(
        self,
        latent_channels: int = 16,
        n_context: int = 2,
        n_future: int = 12,
        action_dim: int = 8,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.n_context = int(n_context)
        self.n_future = int(n_future)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)

        self.noise_augmenter = ConditioningLatentNoiseAugmenter()

        self.context_conv = nn.Sequential(
            nn.Conv3d(self.latent_channels, hidden_dim, kernel_size=(self.n_context, 3, 3), padding=(0, 1, 1)),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
        )
        self.action_mlp = nn.Sequential(
            nn.Linear(self.action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )
        self.future_head = nn.Conv2d(
            hidden_dim,
            self.latent_channels * self.n_future,
            kernel_size=3,
            padding=1,
        )
        self.canvas_decoder = nn.Sequential(
            nn.Conv2d(self.latent_channels, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 3, kernel_size=1),
            nn.Tanh(),
        )

    def forward_chunk(
        self,
        context_latents: torch.Tensor,
        action_chunk: torch.Tensor,
        apply_noise_aug: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate N_f = 12 future latents F_r and updated context C_{r+1} = Tail_2([C_r, F_r]).

        Args:
            context_latents: C_r of shape [B, C_lat, N_c, H_lat, W_lat].
            action_chunk: A_r of shape [B, H_act, D_act].
            apply_noise_aug: Whether to apply Eq. (20) conditioning latent noise augmentation.

        Returns:
            Tuple of (future_latents F_r, next_context C_{r+1}, sampled_sigma).
        """
        B, C_lat, N_c, H_lat, W_lat = context_latents.shape
        if N_c != self.n_context:
            raise ValueError(f"Expected N_c={self.n_context} context frames, got {N_c}")

        if apply_noise_aug:
            c_in, sampled_sigma = self.noise_augmenter.augment(context_latents)
        else:
            c_in = context_latents
            sampled_sigma = torch.zeros((B,), dtype=context_latents.dtype, device=context_latents.device)

        ctx_feat = self.context_conv(c_in).squeeze(2)  # [B, hidden_dim, H_lat, W_lat]

        # Pool action chunk over horizon and modulate spatial context features via FiLM
        act_pooled = action_chunk.mean(dim=1)  # [B, D_act]
        scale_shift = self.action_mlp(act_pooled)  # [B, 2 * hidden_dim]
        scale, shift = scale_shift.chunk(2, dim=-1)
        modulated = ctx_feat * (1.0 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)
        modulated = F.silu(modulated)

        raw_future = self.future_head(modulated)  # [B, C_lat * N_f, H_lat, W_lat]
        future_delta = raw_future.view(B, self.latent_channels, self.n_future, H_lat, W_lat)

        # Residual anchor on last context frame for smooth temporal evolution
        last_ctx = context_latents[:, :, -1:, :, :].expand(-1, -1, self.n_future, -1, -1)
        future_latents = last_ctx + 0.25 * torch.tanh(future_delta)

        next_context = update_context_sliding_tail(
            context_latents=context_latents,
            future_latents=future_latents,
            n_context=self.n_context,
            time_dim=2,
        )
        return future_latents, next_context, sampled_sigma

    def decode_to_canvas(
        self,
        latents: torch.Tensor,
        canvas_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """Decode latent video [B, C_lat, T, H_lat, W_lat] to pixel canvas [B, 3, T, H_canv, W_canv]."""
        B, C_lat, T, H_lat, W_lat = latents.shape
        flat = latents.permute(0, 2, 1, 3, 4).reshape(B * T, C_lat, H_lat, W_lat)
        rgb_small = self.canvas_decoder(flat)  # [B * T, 3, H_lat, W_lat]
        rgb_canvas = F.interpolate(rgb_small, size=canvas_hw, mode="bilinear", align_corners=False)
        return rgb_canvas.view(B, T, 3, canvas_hw[0], canvas_hw[1]).permute(0, 2, 1, 3, 4)


# =============================================================================
# VideoMAE Binary Success Detector (Sec. 6.3 & F.5.2)
# =============================================================================


class VideoMAERewardDetector(nn.Module):
    """Spatiotemporal 3D Patch Tubelet Transformer Classifier for Task Success Detection.

    Inspects decoded canvas video chunks `[B, 3, T, H, W]` (downsampled to `eval_hw` for
    fast 3D tubelet embedding), runs Transformer self-attention across spatiotemporal
    tubelets, and predicts binary task success probability `p_succ in [0, 1]` and
    termination flag `p_succ >= success_threshold`.
    """

    def __init__(
        self,
        in_channels: int = 3,
        tubelet_size: Tuple[int, int, int] = (2, 16, 16),
        eval_hw: Tuple[int, int] = (64, 64),
        embed_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        success_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.tubelet_size = tuple(int(x) for x in tubelet_size)
        self.eval_hw = tuple(int(x) for x in eval_hw)
        self.embed_dim = int(embed_dim)
        self.success_threshold = float(success_threshold)

        self.tubelet_embed = nn.Conv3d(
            in_channels=self.in_channels,
            out_channels=self.embed_dim,
            kernel_size=self.tubelet_size,
            stride=self.tubelet_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=num_heads,
            dim_feedforward=self.embed_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(self.embed_dim)
        self.head = nn.Linear(self.embed_dim, 1)

    def forward_logits(self, canvas_video: torch.Tensor) -> torch.Tensor:
        """Compute raw binary success logits from canvas video [B, 3, T, H, W]."""
        if canvas_video.ndim == 4:
            # [B, 3, H, W] -> expand temporal dim to tubelet_size[0]
            canvas_video = canvas_video.unsqueeze(2).expand(-1, -1, self.tubelet_size[0], -1, -1)

        B, C, T, H, W = canvas_video.shape
        if (H, W) != self.eval_hw:
            flat = canvas_video.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
            resized = F.interpolate(flat, size=self.eval_hw, mode="bilinear", align_corners=False)
            x = resized.view(B, T, C, self.eval_hw[0], self.eval_hw[1]).permute(0, 2, 1, 3, 4)
        else:
            x = canvas_video

        if T < self.tubelet_size[0]:
            x = F.pad(x, (0, 0, 0, 0, 0, self.tubelet_size[0] - T))

        tokens = self.tubelet_embed(x).flatten(2).transpose(1, 2)  # [B, N_tokens, embed_dim]
        cls = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls, tokens], dim=1)
        encoded = self.norm(self.transformer(seq))
        pooled = encoded[:, 0, :] + encoded[:, 1:, :].mean(dim=1)
        return self.head(pooled).squeeze(-1)

    def predict_success(
        self,
        canvas_video: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict success probability p_succ in [0, 1] and binary success mask."""
        logits = self.forward_logits(canvas_video)
        p_succ = torch.sigmoid(logits)
        is_success = p_succ >= self.success_threshold
        return p_succ, is_success


# =============================================================================
# DreamDojo Gym-Style Neural World Environment
# =============================================================================


class DreamDojoEnv:
    """Gym-style Action-Conditioned Neural World Environment (Sec. 6.3 & F.5, Eqs. 19-20).

    Supports both `YAM` (`480 x 640` 2x2 canvas) and `DROID` (`192 x 960` padded 1x3 canvas)
    embodiments, rolls out `N_f = 12` future latent frames per chunk from `N_c = 2` context
    latent frames via Eq. (19), applies Eq. (20) conditioning noise augmentation, and evaluates
    binary task completion with `VideoMAERewardDetector`.
    """

    def __init__(
        self,
        mode: str = "YAM",
        action_dim: int = 8,
        action_horizon: int = 8,
        state_dim: int = 8,
        latent_channels: int = 16,
        latent_hw: Tuple[int, int] = (6, 8),
        n_context: int = 2,
        n_future: int = 12,
        max_episode_chunks: int = 5,
        decode_canvas: bool = False,
        apply_conditioning_noise: bool = True,
        success_threshold: float = 0.5,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.tiler = MultiViewCanvasTiler(mode=mode)
        self.mode = self.tiler.mode
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.state_dim = int(state_dim)
        self.latent_channels = int(latent_channels)
        self.latent_hw = tuple(int(x) for x in latent_hw)
        self.n_context = int(n_context)
        self.n_future = int(n_future)
        self.max_episode_chunks = int(max_episode_chunks)
        self.decode_canvas = bool(decode_canvas)
        self.apply_conditioning_noise = bool(apply_conditioning_noise)

        self.world_model = DreamDojoLatentWorldModel(
            latent_channels=self.latent_channels,
            n_context=self.n_context,
            n_future=self.n_future,
            action_dim=self.action_dim,
        ).to(self.device)

        self.reward_detector = VideoMAERewardDetector(
            success_threshold=success_threshold,
        ).to(self.device)

        self._context_latents: Optional[torch.Tensor] = None
        self._proprio_state: Optional[torch.Tensor] = None
        self._goal_action: Optional[torch.Tensor] = None
        self._chunk_idx: int = 0
        self._progress: float = 0.0
        self._task_id: str = "default_task"
        self._scene_id: str = "scene_0"
        self._seed: int = 0

    def reset(
        self,
        seed: Optional[int] = None,
        task_id: str = "default_task",
        scene_id: str = "scene_0",
        initial_views: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Reset DreamDojo simulator to an initial context C_0 of N_c = 2 latent frames."""
        if seed is not None:
            self._seed = int(seed)
            gen = torch.Generator(device=self.device).manual_seed(self._seed)
        else:
            gen = None

        self._task_id = str(task_id)
        self._scene_id = str(scene_id)
        self._chunk_idx = 0
        self._progress = 0.0

        H_lat, W_lat = self.latent_hw
        self._context_latents = torch.randn(
            (1, self.latent_channels, self.n_context, H_lat, W_lat),
            dtype=torch.float32,
            device=self.device,
            generator=gen,
        ) * 0.2
        self._proprio_state = torch.zeros((1, self.state_dim), dtype=torch.float32, device=self.device)
        self._goal_action = torch.zeros((1, self.action_dim), dtype=torch.float32, device=self.device) + 0.1

        if initial_views is not None:
            canvas = self.tiler.tile(initial_views.to(self.device))
        elif self.decode_canvas:
            with torch.no_grad():
                canvas = self.world_model.decode_to_canvas(self._context_latents, self.tiler.canvas_hw)
        else:
            canvas = None

        return {
            "context_latents": self._context_latents.detach().clone(),
            "z_hist": self._context_latents.detach().clone(),
            "proprio_state": self._proprio_state.detach().clone(),
            "canvas": canvas,
            "instruction": f"Execute {self._task_id} in {self._scene_id}",
            "task_id": self._task_id,
            "scene_id": self._scene_id,
            "seed": self._seed,
        }

    def step(
        self,
        action_chunk: Union[np.ndarray, torch.Tensor],
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """Step the neural world model by one chunk of actions, generating N_f = 12 future frames."""
        if self._context_latents is None or self._proprio_state is None:
            self.reset()
        assert self._context_latents is not None and self._proprio_state is not None

        if isinstance(action_chunk, np.ndarray):
            act = torch.from_numpy(action_chunk).to(device=self.device, dtype=torch.float32)
        else:
            act = action_chunk.to(device=self.device, dtype=torch.float32)

        if act.ndim == 1:
            act = act.unsqueeze(0).unsqueeze(0)
        elif act.ndim == 2:
            act = act.unsqueeze(0)

        # Pad or slice action dimension if caller passes a different embodiment width
        if act.shape[-1] < self.action_dim:
            act = F.pad(act, (0, self.action_dim - act.shape[-1]))
        elif act.shape[-1] > self.action_dim:
            act = act[..., : self.action_dim]

        self._chunk_idx += 1

        with torch.no_grad():
            future_latents, next_context, sampled_sigma = self.world_model.forward_chunk(
                context_latents=self._context_latents,
                action_chunk=act,
                apply_noise_aug=self.apply_conditioning_noise,
            )
            self._context_latents = next_context

            # Update proprioceptive state smoothly from executed action chunk
            mean_act = act.mean(dim=1)
            if mean_act.shape[-1] == self.state_dim:
                self._proprio_state = 0.8 * self._proprio_state + 0.2 * mean_act

            # Decode future latents to evaluation canvas for VideoMAERewardDetector
            eval_canvas = self.world_model.decode_to_canvas(
                future_latents,
                canvas_hw=self.tiler.canvas_hw if self.decode_canvas else (64, 64),
            )
            p_succ_tensor, is_succ_tensor = self.reward_detector.predict_success(eval_canvas)
            detector_prob = float(p_succ_tensor.mean().item())

            # Combine VideoMAE detector score with bounded action progress signal
            assert self._goal_action is not None
            dist = float(torch.linalg.norm(mean_act - self._goal_action).item())
            step_progress = float(math.exp(-0.5 * dist)) / float(self.max_episode_chunks)
            prev_progress = self._progress
            self._progress = min(1.0, self._progress + step_progress)
            stage_delta = self._progress - prev_progress

            combined_prob = 0.5 * detector_prob + 0.5 * self._progress
            terminated = bool(
                is_succ_tensor.any().item() or combined_prob >= self.reward_detector.success_threshold
            )
            truncated = bool(self._chunk_idx >= self.max_episode_chunks and not terminated)
            reward = 1.0 if terminated else 0.0

        obs = {
            "context_latents": self._context_latents.detach().clone(),
            "z_hist": self._context_latents.detach().clone(),
            "proprio_state": self._proprio_state.detach().clone(),
            "canvas": eval_canvas if self.decode_canvas else None,
            "instruction": f"Execute {self._task_id} in {self._scene_id}",
            "task_id": self._task_id,
            "scene_id": self._scene_id,
            "seed": self._seed,
        }
        info = {
            "p_succ": combined_prob,
            "detector_p_succ": detector_prob,
            "stage_delta": stage_delta,
            "future_latents": future_latents.detach(),
            "context_latents": self._context_latents.detach(),
            "sampled_sigma": float(sampled_sigma.mean().item()),
            "chunk_idx": self._chunk_idx,
        }
        return obs, reward, terminated, truncated, info
