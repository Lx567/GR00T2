"""GR00T 2 World-Action Model (WAM), Decoupled Flow-Matching Sampler, and Rank-32 LoRA."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from groot2.configs.model_config import EmbodimentTag, GR00T2Config
from groot2.models.dit import GR00T2DiTBackbone
from groot2.models.encoders import (
    CosmosReason1TextEncoder,
    EmbodimentRouter,
    SequenceLayout,
    UnifiedSequenceAssembler,
)
from groot2.models.vae import FrozenVideoVAE


class LoRALinear(nn.Module):
    """Low-Rank Adaptation (LoRA) wrapper for nn.Linear layers (Sec. A.3).

    Computes:
        y = W_0 x + (alpha / r) * B (A x)
    Supports zero-overhead weight merging:
        W_merged = W_0 + (alpha / r) * (B @ A)
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 32,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = float(alpha) / float(max(rank, 1))
        self.merged: bool = False

        # Freeze base linear weights
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((rank, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def get_delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    def merge(self) -> nn.Linear:
        """Fold LoRA weights into base_layer.weight in-place and return the merged nn.Linear."""
        if not self.merged:
            with torch.no_grad():
                self.base_layer.weight.data.add_(self.get_delta_weight())
            self.merged = True
        return self.base_layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if self.merged:
            return base_out
        lora_out = (self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return base_out + lora_out


def apply_lora_to_dit(
    model: nn.Module,
    rank: int = 32,
    alpha: float = 32.0,
    dropout: float = 0.0,
) -> nn.Module:
    """Attach rank-32 LoRA adapters to all Linear layers inside the DiT Transformer backbone (Sec. A.3).

    Freezes the text encoder, video VAE, state/action MLPs, and base DiT weights so only
    the LoRA adapter parameters (lora_A, lora_B) are trainable.
    """
    # Freeze all parameters in the entire model first
    for param in model.parameters():
        param.requires_grad = False

    target_root = getattr(model, "dit", model)

    def _replace_linears(module: nn.Module) -> int:
        count = 0
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                child.lora_A.requires_grad = True
                child.lora_B.requires_grad = True
                count += 1
            elif isinstance(child, nn.Linear):
                lora_layer = LoRALinear(
                    base_layer=child, rank=rank, alpha=alpha, dropout=dropout
                )
                setattr(module, name, lora_layer)
                count += 1
            else:
                count += _replace_linears(child)
        return count

    num_replaced = _replace_linears(target_root)
    setattr(model, "lora_applied", True)
    setattr(model, "num_lora_layers", num_replaced)
    return model


def merge_lora_weights(model: nn.Module, unwrap_linear: bool = True) -> nn.Module:
    """Merge all LoRALinear adapters into base weights W_merged = W_0 + (alpha/r) B A for zero-overhead inference."""
    target_root = getattr(model, "dit", model)

    def _merge_recursive(module: nn.Module) -> int:
        count = 0
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                merged_linear = child.merge()
                if unwrap_linear:
                    setattr(module, name, merged_linear)
                count += 1
            else:
                count += _merge_recursive(child)
        return count

    _merge_recursive(target_root)
    setattr(model, "lora_merged", True)
    return model


class GR00T2WorldActionModel(nn.Module):
    """NVIDIA GR00T 2 World-Action Model (WAM).

    Jointly predicts future multi-view video latents/frames and continuous robot action chunks
    using Flow Matching over a unified multimodal Diffusion Transformer (Cosmos-Predict2.5-2B).
    """

    SOLVER_SCHEDULES: Dict[str, List[Tuple[str, float, float]]] = {
        # Each tuple: (mode, dt_video, dt_action)
        "4v4a": [
            ("joint", 0.25, 0.25),
            ("joint", 0.25, 0.25),
            ("joint", 0.25, 0.25),
            ("joint", 0.25, 0.25),
        ],
        "2v4a": [
            ("joint", 0.50, 0.25),
            ("action_only_cached", 0.00, 0.25),
            ("joint", 0.50, 0.25),
            ("action_only_cached", 0.00, 0.25),
        ],
        "1v2a": [
            ("joint", 1.00, 0.50),
            ("action_only_cached", 0.00, 0.50),
        ],
    }

    def __init__(self, config: Optional[GR00T2Config] = None) -> None:
        super().__init__()
        self.config = config or GR00T2Config.tiny()
        self.vae = FrozenVideoVAE(self.config)
        self.text_encoder = CosmosReason1TextEncoder(self.config)
        self.router = EmbodimentRouter(self.config)
        self.assembler = UnifiedSequenceAssembler()
        self.dit = GR00T2DiTBackbone(self.config)
        self.lora_applied: bool = False
        self.lora_merged: bool = False

    def _ensure_video_latents(
        self,
        video_or_latents: torch.Tensor,
        camera_names: Optional[Sequence[str]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Accept either raw RGB frames [B, N_cam, T, 3, H, W] or pre-encoded latents [B, N_cam, T_lat, 16, H_lat, W_lat]."""
        if video_or_latents.dim() == 5:
            video_or_latents = video_or_latents.unsqueeze(1)
        if video_or_latents.shape[3] == self.config.vae_latent_channels:
            z_latents = video_or_latents
            tokens = self.vae.patchify_and_project(z_latents, camera_names=camera_names)
            return z_latents, tokens
        return self.vae.encode_video(video_or_latents, camera_names=camera_names)

    def encode_observation_features(
        self,
        history_video: torch.Tensor,
        state: torch.Tensor,
        instructions: Union[str, Sequence[str], torch.Tensor] = "perform task",
        embodiment_tag: Union[EmbodimentTag, str] = EmbodimentTag.YAM,
        camera_names: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        """Extract compact detached multimodal context embedding [B, D] for Residual RL (Sec. 6.1.2)."""
        with torch.no_grad():
            _, z_hist_tokens = self._ensure_video_latents(history_video, camera_names=camera_names)
            state_tok = self.router.encode_state(state, embodiment_tag)  # [B, 1, D]
            h_text = self.text_encoder(
                instructions,
                batch_size=history_video.shape[0],
                device=history_video.device,
                dtype=history_video.dtype,
            )
            vis_pooled = z_hist_tokens.mean(dim=1)
            txt_pooled = h_text.mean(dim=1)
            state_pooled = state_tok.squeeze(1)
            return (vis_pooled + txt_pooled + state_pooled).detach()

    def predict_velocity(
        self,
        z_hist_tokens: torch.Tensor,
        noisy_future_latents: torch.Tensor,
        h_text: torch.Tensor,
        sigma_video: Union[float, torch.Tensor],
        embodiment_tag: Union[EmbodimentTag, str] = EmbodimentTag.YAM,
        state_tokens: Optional[torch.Tensor] = None,
        noisy_actions: Optional[torch.Tensor] = None,
        sigma_action: Optional[Union[float, torch.Tensor]] = None,
        committed_action_prefix: Optional[torch.Tensor] = None,  
        inject_rtc_noise: bool = False,
        mode: str = "joint",
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        camera_names: Optional[Sequence[str]] = None,
        cached_z_future_tokens: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Single denoising velocity prediction pass (either 'joint' or 'action_only_cached')."""
        bsz, n_cam, t_fut_lat, _, h_lat, w_lat = noisy_future_latents.shape

        if mode == "action_only_cached" and cached_z_future_tokens is not None:
            z_future_tokens = cached_z_future_tokens
        else:
            z_future_tokens = self.vae.patchify_and_project(
                noisy_future_latents, camera_names=camera_names
            )

        action_tokens: Optional[torch.Tensor] = None
        if noisy_actions is not None:
            action_tokens = self.router.encode_action(
                noisy_actions=noisy_actions,
                tag=embodiment_tag,
                committed_prefix=committed_action_prefix,
                inject_rtc_noise=inject_rtc_noise,
            )

        unified_x, layout = self.assembler.assemble(
            z_hist_tokens=z_hist_tokens,
            z_future_tokens=z_future_tokens,
            state_tokens=state_tokens,
            action_tokens=action_tokens,
        )

        out_x, new_kv_cache = self.dit(
            unified_x=unified_x,
            tau=sigma_video,
            tau_action=sigma_action,
            h_text=h_text,
            layout=layout,
            mode=mode,
            kv_cache=kv_cache,
            attention_mask=attention_mask,
        )

        _, out_future_tokens, _, out_action_tokens = self.assembler.split_sequence(out_x, layout)

        if mode == "action_only_cached":
            v_video = torch.zeros_like(noisy_future_latents)
        else:
            v_video = self.vae.unpatchify_tokens(
                out_future_tokens,
                num_cameras=n_cam,
                num_latent_frames=t_fut_lat,
                latent_h=h_lat,
                latent_w=w_lat,
            )

        v_action: Optional[torch.Tensor] = None
        if out_action_tokens is not None:
            v_action = self.router.decode_action(out_action_tokens, embodiment_tag)

        return {
            "v_video": v_video,
            "v_action": v_action,
            "kv_cache": new_kv_cache,
            "z_future_tokens": z_future_tokens,
            "layout": layout,
        }

    def forward(
        self,
        history_video: torch.Tensor,
        future_video: Optional[torch.Tensor] = None,
        instructions: Union[str, Sequence[str], torch.Tensor] = "perform manipulation task",
        state: Optional[torch.Tensor] = None,
        actions: Optional[torch.Tensor] = None,
        embodiment_tag: Union[EmbodimentTag, str] = EmbodimentTag.YAM,
        lambda_video: Optional[float] = None,
        lambda_action: Optional[float] = None,
        action_loss_mask: Optional[torch.Tensor] = None,
        committed_action_prefix: Optional[torch.Tensor] = None,
        inject_rtc_noise: bool = False,
        tau: Optional[torch.Tensor] = None,
        camera_names: Optional[Sequence[str]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Flow Matching joint training forward pass.

        Computes:
            z_future^(tau) = (1 - tau) * z_0 + tau * eps_v,   v_target^video = eps_v - z_0
            a^(tau)        = (1 - tau) * a_0 + tau * eps_a,   v_target^action = eps_a - a_0
            L(theta) = lambda_v * L_video(theta) + lambda_a * L_action(theta)
        When `actions is None` or `lambda_action == 0.0` (e.g., Stage 1 Human-1M video pretraining),
        only L_video is computed and backpropagated.
        """
        resolved_tag = EmbodimentTag.from_any(embodiment_tag)
        spec = self.router.get_spec(resolved_tag)
        cams = camera_names or spec.camera_names

        if future_video is None:
            # Default to last frame(s) of history_video if future_video is not passed separately
            future_video = history_video[:, :, -1:, ...] if history_video.dim() == 6 else history_video[:, -1:, ...]

        z_hist, z_hist_tokens = self._ensure_video_latents(history_video, camera_names=cams)
        z_future_0, _ = self._ensure_video_latents(future_video, camera_names=cams)

        bsz = z_hist.shape[0]
        device = z_hist.device
        dtype = z_hist.dtype

        lam_v = self.config.lambda_video if lambda_video is None else float(lambda_video)
        lam_a = self.config.lambda_action if lambda_action is None else float(lambda_action)
        if actions is None or resolved_tag == EmbodimentTag.HUMAN_1M and actions is None:
            lam_a = 0.0

        if tau is None:
            tau = torch.rand((bsz,), device=device, dtype=dtype)
        else:
            tau = tau.to(device=device, dtype=dtype).view(bsz)

        tau_v_view = tau.view(bsz, 1, 1, 1, 1, 1)
        eps_v = torch.randn_like(z_future_0)
        z_future_noisy = (1.0 - tau_v_view) * z_future_0 + tau_v_view * eps_v
        v_target_video = eps_v - z_future_0

        h_text = self.text_encoder(
            instructions, batch_size=bsz, device=device, dtype=dtype
        )

        state_tokens: Optional[torch.Tensor] = None
        if state is not None:
            state_tokens = self.router.encode_state(state, resolved_tag)
        elif actions is not None:
            zero_state = torch.zeros((bsz, spec.state_dim), device=device, dtype=dtype)
            state_tokens = self.router.encode_state(zero_state, resolved_tag)

        noisy_actions: Optional[torch.Tensor] = None
        v_target_action: Optional[torch.Tensor] = None
        if actions is not None:
            tau_a_view = tau.view(bsz, 1, 1)
            eps_a = torch.randn_like(actions)
            noisy_actions = (1.0 - tau_a_view) * actions + tau_a_view * eps_a
            v_target_action = eps_a - actions

        pred = self.predict_velocity(
            z_hist_tokens=z_hist_tokens,
            noisy_future_latents=z_future_noisy,
            h_text=h_text,
            sigma_video=tau,
            embodiment_tag=resolved_tag,
            state_tokens=state_tokens,
            noisy_actions=noisy_actions,
            sigma_action=tau if actions is not None else None,
            committed_action_prefix=committed_action_prefix,
            inject_rtc_noise=inject_rtc_noise,
            mode="joint",
            camera_names=cams,
            attention_mask=attention_mask,
        )

        v_pred_video = pred["v_video"]
        v_pred_action = pred["v_action"]

        per_sample_video_loss = (
            (v_pred_video - v_target_video).pow(2).flatten(start_dim=1).mean(dim=1)
        )
        loss_video = per_sample_video_loss.mean()

        if v_pred_action is not None and v_target_action is not None and lam_a > 0.0:
            diff_sq = (v_pred_action - v_target_action).pow(2)
            if action_loss_mask is not None:
                mask = action_loss_mask.to(device=device, dtype=dtype)
                while mask.dim() < diff_sq.dim():
                    mask = mask.unsqueeze(1)
                mask = mask.expand_as(diff_sq)
                denom = mask.flatten(start_dim=1).sum(dim=1).clamp_min(1.0)
                per_sample_action_loss = (diff_sq * mask).flatten(start_dim=1).sum(dim=1) / denom
            else:
                per_sample_action_loss = diff_sq.flatten(start_dim=1).mean(dim=1)
            loss_action = per_sample_action_loss.mean()
        else:
            per_sample_action_loss = torch.zeros_like(per_sample_video_loss)
            loss_action = torch.zeros((), device=device, dtype=dtype)

        total_loss = lam_v * loss_video + lam_a * loss_action
        per_sample_loss = lam_v * per_sample_video_loss + lam_a * per_sample_action_loss

        return {
            "loss": total_loss,
            "loss_video": loss_video,
            "loss_action": loss_action,
            "per_sample_loss": per_sample_loss,
            "v_video": v_pred_video,
            "v_action": v_pred_action if v_pred_action is not None else torch.empty(0, device=device),
            "tau": tau,
        }

    @torch.no_grad()
    def sample_actions_and_video(
        self,
        history_video: torch.Tensor,
        state: torch.Tensor,
        instructions: Union[str, Sequence[str], torch.Tensor] = "perform manipulation task",
        embodiment_tag: Union[EmbodimentTag, str] = EmbodimentTag.YAM,
        solver_schedule: Optional[str] = None,
        committed_action_prefix: Optional[torch.Tensor] = None,
        decode_video: bool = False,
        num_future_latent_frames: int = 1,
        action_horizon: Optional[int] = None,
        camera_names: Optional[Sequence[str]] = None,
        initial_video_noise: Optional[torch.Tensor] = None,
        initial_action_noise: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Sample future video latents/frames and robot action chunk using decoupled K/V-cached Euler solver.

        Supports:
          - "4v4a": 4 full joint passes.
          - "2v4a": 2 joint passes (k=0, 2) + 2 cached action-only passes (k=1, 3) reusing video K/V cache.
          - "1v2a": 1 joint pass (k=0) + 1 cached action-only pass (k=1) reusing video K/V cache.
          - Noisy-Prefix RTC conditioning via `committed_action_prefix`.
          - Real-Time Control Bypass (`decode_video=False` skips VAE pixel decoder).
        """
        resolved_tag = EmbodimentTag.from_any(embodiment_tag)
        spec = self.router.get_spec(resolved_tag)
        schedule_name = (solver_schedule or self.config.default_solver_schedule).strip().lower()
        if schedule_name not in self.SOLVER_SCHEDULES:
            raise ValueError(
                f"Unknown solver_schedule {schedule_name!r}. Choose from {list(self.SOLVER_SCHEDULES.keys())}"
            )
        steps = self.SOLVER_SCHEDULES[schedule_name]
        cams = camera_names or spec.camera_names

        if history_video.dim() == 5:
            history_video = history_video.unsqueeze(1)
        bsz, n_cam = history_video.shape[0], history_video.shape[1]
        device = history_video.device
        dtype = history_video.dtype

        # 1. Encode history video, language instructions (cached!), and proprioceptive state ONCE
        _, z_hist_tokens = self._ensure_video_latents(history_video, camera_names=cams)
        h_text = self.text_encoder(instructions, batch_size=bsz, device=device, dtype=dtype)
        state_tokens = self.router.encode_state(state, resolved_tag)

        # 2. Initialize noisy future video latents and noisy action chunk at sigma = 1.0
        h_lat = self.config.latent_height
        w_lat = self.config.latent_width
        c_lat = self.config.vae_latent_channels
        horizon = action_horizon or spec.action_horizon

        if initial_video_noise is not None:
            z_v = initial_video_noise.clone().to(device=device, dtype=dtype)
        else:
            z_v = torch.randn(
                (bsz, n_cam, num_future_latent_frames, c_lat, h_lat, w_lat),
                device=device,
                dtype=dtype,
            )

        if initial_action_noise is not None:
            a_k = initial_action_noise.clone().to(device=device, dtype=dtype)
        else:
            a_k = torch.randn((bsz, horizon, spec.action_dim), device=device, dtype=dtype)

        if committed_action_prefix is not None:
            d_pref = committed_action_prefix.shape[1]
            a_k[:, :d_pref, :] = committed_action_prefix.to(device=device, dtype=dtype)

        sigma_v = 1.0
        sigma_a = 1.0
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        cached_z_future_tokens: Optional[torch.Tensor] = None
        step_modes: List[str] = []

        self.dit.reset_telemetry()

        for mode, dt_v, dt_a in steps:
            step_modes.append(mode)
            pred = self.predict_velocity(
                z_hist_tokens=z_hist_tokens,
                noisy_future_latents=z_v,
                h_text=h_text,
                sigma_video=sigma_v,
                embodiment_tag=resolved_tag,
                state_tokens=state_tokens,
                noisy_actions=a_k,
                sigma_action=sigma_a,
                committed_action_prefix=committed_action_prefix,
                inject_rtc_noise=False,
                mode=mode,
                kv_cache=kv_cache,
                camera_names=cams,
                cached_z_future_tokens=cached_z_future_tokens,
            )
            kv_cache = pred["kv_cache"]
            cached_z_future_tokens = pred["z_future_tokens"]

            if dt_v > 0.0 and mode == "joint":
                z_v = z_v - dt_v * pred["v_video"]
                sigma_v = max(0.0, sigma_v - dt_v)

            if dt_a > 0.0 and pred["v_action"] is not None:
                a_k = a_k - dt_a * pred["v_action"]
                sigma_a = max(0.0, sigma_a - dt_a)
                if committed_action_prefix is not None:
                    d_pref = committed_action_prefix.shape[1]
                    a_k[:, :d_pref, :] = committed_action_prefix.to(device=device, dtype=dtype)

        # 3. Optional Real-Time Control Bypass for VAE pixel decoding
        predicted_video = self.vae.decode_latents(
            z_v,
            bypass=not decode_video,
            target_num_frames=self.config.num_future_frames,
        )

        return {
            "actions": a_k,
            "executed_actions": a_k[:, : spec.executed_horizon, :],
            "video_latents": z_v,
            "predicted_video": predicted_video,
            "solver_schedule": schedule_name,
            "step_modes": step_modes,
            "telemetry": dict(self.dit.telemetry),
        }


class GR00T2TurboModel(GR00T2WorldActionModel):
    """Convenience constructor for GR00T 2 Turbo (Wan 2.2 16x16 VAE, 70 tokens/frame/camera, 1v2a schedule)."""

    def __init__(self, config: Optional[GR00T2Config] = None, preset: str = "tiny", **kwargs) -> None:
        if config is None:
            config = GR00T2Config.from_preset(preset=preset, variant="turbo", **kwargs)
        elif config.variant != "turbo":
            config = GR00T2Config(
                **{
                    **config.__dict__,
                    "variant": "turbo",
                    "vae_spatial_compression": 16,
                    "default_solver_schedule": "1v2a",
                }
            )
        super().__init__(config=config)
