"""GR00T 2 World-Action Model (WAM) & GR00T 2 Turbo Wrapper.

Re-exports Rectified Flow schedulers (`groot2.models.schedulers`) and Rank-32 LoRA utilities
(`groot2.models.lora`) for full backwards compatibility.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from groot2.configs.model_config import EmbodimentTag, GR00T2Config
from groot2.models.dit import GR00T2DiTBackbone
from groot2.models.encoders import (
    CosmosReason1TextEncoder,
    EmbodimentRouter,
    SequenceLayout,
    UnifiedSequenceAssembler,
)
from groot2.models.lora import (
    COSMOS_DEFAULT_LORA_TARGETS,
    LoRALinear,
    apply_lora_to_dit,
    merge_lora_weights,
)
from groot2.models.schedulers import (
    FlowUniPCConfig,
    FlowUniPCMultistepScheduler,
    RectifiedFlowSchedule,
    SchedulerOutput,
)
from groot2.models.vae import CameraViewEmbedding, FrozenVideoVAE

# ---------------------------------------------------------------------------
# GR00T 2 World-Action Model (WAM) & GR00T 2 Turbo
# ---------------------------------------------------------------------------


class GR00T2WorldActionModel(nn.Module):
    """NVIDIA GR00T 2 World-Action Model (WAM).

    Jointly predicts future multi-view video latents and continuous robot action chunks
    using Cosmos-Predict2.5 Rectified Flow over a shared 2B-parameter DiT backbone with:
      - Frozen Wan 2.1 (16-ch, 8x8 -> 280 tok) or Wan 2.2 Turbo (48-ch, 16x16 -> 70 tok) Causal 3D VAE
      - Frozen Cosmos-Reason1 (Qwen2.5-VL) text encoder with bounded LRU cache & PAD masking
      - Causal joint history+future encoding across `t_0` + strictly monotonic 3D NTK RoPE
      - Decoupled `(sigma_v, sigma_a)` Rectified Flow training & K/V-cached `2v4a`/`2v2a`/`1v2a`/`4v4a`/`unipc` inference
      - Single-source Noisy-Prefix RTC with `tau_prefix=0` conditioning & automatic prefix loss masking
      - Rank-32 LoRA injection, exact merging, and clean re-application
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
        "2v2a": [
            ("joint", 0.50, 0.50),
            ("joint", 0.50, 0.50),
        ],
        "1v2a": [
            ("joint", 1.00, 0.50),
            ("action_only_cached", 0.00, 0.50),
        ],
    }

    def __init__(
        self,
        config: Optional[GR00T2Config] = None,
        load_vae: bool = True,
        load_text_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.config = config or GR00T2Config.tiny()
        self.vae: Optional[FrozenVideoVAE] = FrozenVideoVAE(self.config) if load_vae else None
        self.camera_view_embedding = CameraViewEmbedding(
            hidden_dim=self.config.hidden_dim,
            max_cameras=max(self.config.max_cameras, 8),
            use_3d_pos=False,
        )
        self.text_encoder: Optional[CosmosReason1TextEncoder] = (
            CosmosReason1TextEncoder(self.config) if load_text_encoder else None
        )
        self.router = EmbodimentRouter(self.config)
        self.assembler = UnifiedSequenceAssembler()
        self.dit = GR00T2DiTBackbone(self.config)
        self.flow_schedule = RectifiedFlowSchedule(
            train_time_distribution=self.config.rf_time_distribution,
            shift=self.config.rf_shift,
            decoupled_time_prob=self.config.decoupled_time_prob,
        )
        self.lora_applied: bool = False
        self.lora_merged: bool = False

        if self.config.cosmos_checkpoint_path:
            self.dit.load_cosmos_predict25_checkpoint(self.config.cosmos_checkpoint_path, strict=False)

    def load_cosmos_predict25_checkpoint(
        self,
        path_or_state_dict: Union[str, Path, Dict[str, torch.Tensor]],
        strict: bool = False,
        map_location: Union[str, torch.device] = "cpu",
    ) -> Dict[str, List[str]]:
        """Load official `nvidia/Cosmos-Predict2.5-2B` weights into `self.dit`."""
        return self.dit.load_cosmos_predict25_checkpoint(
            path_or_state_dict, strict=strict, map_location=map_location
        )

    def _normalize_video_or_latent_shape(
        self,
        video_or_latents: torch.Tensor,
        is_latents: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, bool]:
        """Standardize input to 6D `[B, V, T, C, H, W]` and unambiguously classify RGB vs latents."""
        c_lat = int(self.config.vae_latent_channels)
        c_img = int(self.config.image_channels)
        h_lat = self.config.latent_height
        w_lat = self.config.latent_width

        x = video_or_latents
        if x.dim() == 6:
            if is_latents is None:
                c = x.shape[3]
                if c == c_lat and c != c_img:
                    detected_latents = True
                elif c == c_img and c != c_lat:
                    detected_latents = False
                else:
                    detected_latents = (x.shape[4] == h_lat and x.shape[5] == w_lat)
            else:
                detected_latents = bool(is_latents)
            return x, detected_latents

        if x.dim() == 5:
            # Distinguish [B, C, T, H, W] vs [B, T, C, H, W]
            if is_latents is True:
                if x.shape[1] == c_lat and x.shape[2] != c_lat:
                    x = x.permute(0, 2, 1, 3, 4).unsqueeze(1)
                else:
                    x = x.unsqueeze(1)
                return x, True
            if is_latents is False:
                if x.shape[1] == c_img and x.shape[2] != c_img:
                    x = x.permute(0, 2, 1, 3, 4).unsqueeze(1)
                else:
                    x = x.unsqueeze(1)
                return x, False

            # Auto-detect 5D layout & RGB vs latent
            if x.shape[1] == c_lat and c_lat != c_img:
                return x.permute(0, 2, 1, 3, 4).unsqueeze(1), True
            if x.shape[2] == c_lat and c_lat != c_img:
                return x.unsqueeze(1), True
            if x.shape[2] == c_img and x.shape[1] != c_img:
                return x.unsqueeze(1), False
            if x.shape[1] == c_img and x.shape[2] != c_img:
                return x.permute(0, 2, 1, 3, 4).unsqueeze(1), False
            # Fallback: treat dim-2 as channels (`[B, T, C, H, W]`)
            x6 = x.unsqueeze(1)
            return x6, (x6.shape[3] == c_lat and x6.shape[4] == h_lat and x6.shape[5] == w_lat)

        raise ValueError(f"Expected 5D or 6D video/latent tensor, got shape {tuple(x.shape)}")

    def _encode_raw_video(self, video_6d: torch.Tensor) -> torch.Tensor:
        if self.vae is None:
            raise RuntimeError(
                "GR00T2WorldActionModel was initialized with load_vae=False; pass precomputed 6D latents."
            )
        out = self.vae.encode_video(video_6d)
        return out[0] if isinstance(out, tuple) else out

    def _encode_instructions(
        self,
        instructions: Union[str, Sequence[str], torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.text_encoder is not None:
            return self.text_encoder.encode_with_mask(
                instructions,
                batch_size=batch_size,
                device=device,
                dtype=dtype,
                attention_mask=attention_mask,
            )
        if not isinstance(instructions, torch.Tensor) or instructions.dim() != 3:
            raise RuntimeError(
                "GR00T2WorldActionModel was initialized with load_text_encoder=False; "
                "pass precomputed 3D [B, L, D_text] text embeddings."
            )
        emb = instructions.detach().to(device=device, dtype=dtype)
        if attention_mask is not None:
            mask = attention_mask.to(device=device, dtype=torch.bool)
        else:
            mask = torch.ones((emb.shape[0], emb.shape[1]), dtype=torch.bool, device=device)
        return emb, mask

    def patchify_and_view_embed(
        self,
        z_latents: torch.Tensor,
        condition_mask_value: float = 0.0,
        camera_names: Optional[Sequence[str]] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
        """Patchify video latents via Cosmos `dit.x_embedder` and add deterministic CameraViewEmbedding."""
        tokens_bvtd, grid_shape = self.dit.patchify_video_latents(
            z_latents,
            condition_mask_value=condition_mask_value,
            padding_mask=padding_mask,
        )
        bsz, n_cam, _, _ = tokens_bvtd.shape
        view_vecs = self.camera_view_embedding.get_camera_embeddings(
            num_cameras=n_cam,
            device=tokens_bvtd.device,
            dtype=tokens_bvtd.dtype,
            camera_names=camera_names,
        )
        tokens_bvtd = tokens_bvtd + view_vecs
        return tokens_bvtd.reshape(bsz, -1, self.config.hidden_dim), grid_shape

    def _ensure_video_latents(
        self,
        video_or_latents: torch.Tensor,
        condition_mask_value: float = 1.0,
        camera_names: Optional[Sequence[str]] = None,
        is_latents: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int, int, int]]:
        """Accept raw RGB or pre-encoded latents and return `(z_latents, patch_tokens, grid_shape)`."""
        x6, already_latents = self._normalize_video_or_latent_shape(video_or_latents, is_latents=is_latents)
        z_latents = x6 if already_latents else self._encode_raw_video(x6)
        tokens, grid_shape = self.patchify_and_view_embed(
            z_latents,
            condition_mask_value=condition_mask_value,
            camera_names=camera_names,
        )
        return z_latents, tokens, grid_shape

    def _encode_history_and_future_causally(
        self,
        history_video: torch.Tensor,
        future_video: torch.Tensor,
        camera_names: Optional[Sequence[str]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int, int, int]]:
        """Causally encode joint `[history | future]` through the 3D VAE and split at `T_lat_hist`.

        When both inputs are raw RGB clips with sufficient frames (`T_lat_total > T_lat_hist`),
        concatenating along time BEFORE causal VAE encoding preserves exact temporal causality
        across the `t_0` boundary!
        """
        hist_6d, hist_is_lat = self._normalize_video_or_latent_shape(history_video)
        fut_6d, fut_is_lat = self._normalize_video_or_latent_shape(future_video)

        if (
            self.vae is not None
            and (not hist_is_lat)
            and (not fut_is_lat)
            and hist_6d.shape[1] == fut_6d.shape[1]
        ):
            t_hist_pix = hist_6d.shape[2]
            t_fut_pix = fut_6d.shape[2]
            t_lat_hist_expected = self.vae.compute_latent_frames(t_hist_pix)
            t_lat_total_expected = self.vae.compute_latent_frames(t_hist_pix + t_fut_pix)
            if t_lat_total_expected > t_lat_hist_expected:
                joint_rgb = torch.cat([hist_6d, fut_6d], dim=2)
                z_joint = self._encode_raw_video(joint_rgb)
                z_hist = z_joint[:, :, :t_lat_hist_expected]
                z_fut = z_joint[:, :, t_lat_hist_expected:]
            else:
                z_hist = self._encode_raw_video(hist_6d)
                z_fut = self._encode_raw_video(fut_6d)
        else:
            z_hist = hist_6d if hist_is_lat else self._encode_raw_video(hist_6d)
            z_fut = fut_6d if fut_is_lat else self._encode_raw_video(fut_6d)

        z_hist_tokens, hist_grid = self.patchify_and_view_embed(
            z_hist,
            condition_mask_value=1.0,
            camera_names=camera_names,
        )
        return z_hist, z_hist_tokens, z_fut, hist_grid

    def encode_observation_features(
        self,
        history_video: torch.Tensor,
        state: torch.Tensor,
        instructions: Union[str, Sequence[str], torch.Tensor] = "perform task",
        embodiment_tag: Union[EmbodimentTag, str] = EmbodimentTag.YAM,
        camera_names: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        """Extract compact detached multimodal context embedding `[B, D]` for Residual RL."""
        with torch.no_grad():
            _, z_hist_tokens, _ = self._ensure_video_latents(
                history_video, condition_mask_value=1.0, camera_names=camera_names
            )
            state_tok = self.router.encode_state(state, embodiment_tag)
            h_text, text_mask = self._encode_instructions(
                instructions,
                batch_size=z_hist_tokens.shape[0],
                device=z_hist_tokens.device,
                dtype=z_hist_tokens.dtype,
            )
            ctx = self.dit._project_crossattn_context(h_text)
            mask_f = text_mask.unsqueeze(-1).to(dtype=ctx.dtype)
            txt_pooled = (ctx * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
            if txt_pooled.shape[-1] != self.config.hidden_dim:
                if txt_pooled.shape[-1] < self.config.hidden_dim:
                    pad_d = self.config.hidden_dim - txt_pooled.shape[-1]
                    txt_pooled = torch.cat(
                        [txt_pooled, torch.zeros((txt_pooled.shape[0], pad_d), device=txt_pooled.device, dtype=txt_pooled.dtype)],
                        dim=-1,
                    )
                else:
                    txt_pooled = txt_pooled[:, : self.config.hidden_dim]
            vis_pooled = z_hist_tokens.mean(dim=1)
            state_pooled = state_tok.squeeze(1)
            return (vis_pooled + txt_pooled + state_pooled).detach()

    def predict_velocity(
        self,
        z_hist_tokens: torch.Tensor,
        noisy_future_latents: torch.Tensor,
        h_text: torch.Tensor,
        sigma_video: Union[float, torch.Tensor],
        embodiment_tag: Union[EmbodimentTag, str, Sequence[Union[EmbodimentTag, str]]] = EmbodimentTag.YAM,
        state_tokens: Optional[torch.Tensor] = None,
        noisy_actions: Optional[torch.Tensor] = None,
        sigma_action: Optional[Union[float, torch.Tensor]] = None,
        committed_action_prefix: Optional[torch.Tensor] = None,
        inject_rtc_noise: bool = False,
        prefix_already_noised: bool = False,
        mode: str = "joint",
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        camera_names: Optional[Sequence[str]] = None,
        cached_z_future_tokens: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
        hist_grid_shape: Optional[Tuple[int, int, int, int]] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        sample_ids: Optional[torch.Tensor] = None,
        is_action_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Single denoising velocity prediction pass (`mode='joint'` or TRUE `mode='action_only_cached'`)."""
        bsz, n_cam, t_fut_lat, _, h_lat, w_lat = noisy_future_latents.shape
        patch_h = h_lat // self.config.patch_spatial
        patch_w = w_lat // self.config.patch_spatial
        tokens_per_cam_frame = max(patch_h * patch_w, 1)

        if hist_grid_shape is not None:
            t_hist_lat = hist_grid_shape[1]
        else:
            t_hist_lat = max(z_hist_tokens.shape[1] // max(n_cam * tokens_per_cam_frame, 1), 0)

        action_tokens: Optional[torch.Tensor] = None
        prefix_mask: Optional[torch.Tensor] = None
        n_action_prefix = 0
        if noisy_actions is not None:
            action_tokens, prefix_mask = self.router.encode_action(
                noisy_actions=noisy_actions,
                tag=embodiment_tag,
                committed_prefix=committed_action_prefix,
                inject_rtc_noise=inject_rtc_noise,
                prefix_already_noised=prefix_already_noised,
                return_prefix_mask=True,
            )
            if prefix_mask is not None:
                n_action_prefix = int(prefix_mask[0].sum().item())

        # --- TRUE action-only cached path: ZERO video patchify, ZERO video DiT compute! ---
        if mode == "action_only_cached":
            if action_tokens is None:
                raise ValueError("mode='action_only_cached' requires `noisy_actions`")
            n_fut_tok = n_cam * (t_fut_lat // self.config.patch_temporal) * patch_h * patch_w
            n_state_tok = state_tokens.shape[1] if state_tokens is not None else 0
            layout = SequenceLayout(
                n_hist_video=z_hist_tokens.shape[1],
                n_future_video=n_fut_tok,
                n_state=n_state_tok,
                n_action=action_tokens.shape[1],
                n_action_prefix=n_action_prefix,
                num_cameras=n_cam,
                num_hist_latent_frames=t_hist_lat,
                num_fut_latent_frames=t_fut_lat // self.config.patch_temporal,
                patch_grid_h=patch_h,
                patch_grid_w=patch_w,
            )
            out_action_tokens, new_kv_cache = self.dit(
                unified_x=action_tokens,
                tau=sigma_video,
                tau_action=sigma_action,
                h_text=h_text,
                layout=layout,
                mode="action_only_cached",
                kv_cache=kv_cache,
                attention_mask=attention_mask,
                text_attention_mask=text_attention_mask,
            )
            v_action = self.router.decode_action(out_action_tokens, embodiment_tag)
            return {
                "v_video": torch.zeros_like(noisy_future_latents),
                "v_action": v_action,
                "kv_cache": new_kv_cache,
                "z_future_tokens": cached_z_future_tokens,
                "layout": layout,
                "prefix_mask": prefix_mask,
            }

        # --- Standard joint pass ---
        z_future_tokens, fut_grid = self.patchify_and_view_embed(
            noisy_future_latents,
            condition_mask_value=0.0,
            camera_names=camera_names,
        )
        _, t_fut_p, h_p, w_p = fut_grid

        unified_x, layout = self.assembler.assemble(
            z_hist_tokens=z_hist_tokens,
            z_future_tokens=z_future_tokens,
            state_tokens=state_tokens,
            action_tokens=action_tokens,
            n_action_prefix=n_action_prefix,
            num_cameras=n_cam,
            num_hist_latent_frames=t_hist_lat,
            num_fut_latent_frames=t_fut_p,
            patch_grid_h=h_p,
            patch_grid_w=w_p,
        )

        out_x, new_kv_cache = self.dit(
            unified_x=unified_x,
            tau=sigma_video,
            tau_action=sigma_action,
            h_text=h_text,
            layout=layout,
            mode="joint",
            kv_cache=kv_cache,
            attention_mask=attention_mask,
            text_attention_mask=text_attention_mask,
            cu_seqlens=cu_seqlens,
            sample_ids=sample_ids,
            is_action_mask=is_action_mask,
        )

        _, out_future_tokens, _, out_action_tokens = self.assembler.split_sequence(out_x, layout)
        v_video = self.dit.project_video_tokens_to_latents(
            out_future_tokens,
            num_cameras=n_cam,
            num_latent_frames=t_fut_lat,
            patch_grid_h=h_p,
            patch_grid_w=w_p,
        )

        v_action: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None
        if out_action_tokens is not None:
            v_action = self.router.decode_action(out_action_tokens, embodiment_tag)

        return {
            "v_video": v_video,
            "v_action": v_action,
            "kv_cache": new_kv_cache,
            "z_future_tokens": z_future_tokens,
            "layout": layout,
            "prefix_mask": prefix_mask,
        }

    def forward(
        self,
        history_video: torch.Tensor,
        future_video: Optional[torch.Tensor] = None,
        instructions: Union[str, Sequence[str], torch.Tensor] = "perform manipulation task",
        state: Optional[torch.Tensor] = None,
        actions: Optional[torch.Tensor] = None,
        embodiment_tag: Union[EmbodimentTag, str, Sequence[Union[EmbodimentTag, str]]] = EmbodimentTag.YAM,
        lambda_video: Optional[float] = None,
        lambda_action: Optional[float] = None,
        action_loss_mask: Optional[torch.Tensor] = None,
        action_valid_mask: Optional[torch.Tensor] = None,
        video_only: bool = False,
        committed_action_prefix: Optional[torch.Tensor] = None,
        inject_rtc_noise: bool = False,
        prefix_already_noised: bool = False,
        tau: Optional[torch.Tensor] = None,
        tau_video: Optional[torch.Tensor] = None,
        tau_action: Optional[torch.Tensor] = None,
        decoupled_time_prob: Optional[float] = None,
        camera_names: Optional[Sequence[str]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        sample_ids: Optional[torch.Tensor] = None,
        is_action_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Rectified Flow joint training pass (noise-minus-data, decoupled `(sigma_v, sigma_a)`).

        Key behaviors:
          1. **Causal Joint VAE Encoding**: Raw RGB `history_video` + `future_video` are
             concatenated along time before causal 3D VAE encoding and split at `T_lat_hist`.
          2. **Clean History Conditioning**: `z_hist` receives `condition_mask=1`, `tau=0.0`,
             and 3D RoPE `t = 0 .. T_hist - 1`; `z_future` receives `condition_mask=0`,
             `tau=sigma_v`, and 3D RoPE `t = T_hist .. T_hist + T_fut - 1`.
          3. **Decoupled Timestep Sampling**: Samples `(sigma_v, sigma_a)` using Cosmos-Predict2.5
             shifted logit-normal (`shift=5.0`) with configurable `decoupled_time_prob` (0.5).
          4. **Committed RTC Prefix Protection**: Automatically sets `tau_prefix=0` on `[:, :d]`
             AND zeroes `action_loss_mask[:, :d] = 0.0` so committed prefix slots are never penalized.
          5. **Stage 1 vs Stage 2 Human-1M**: `video_only=True` or `actions is None` sets `lambda_a=0`;
             Stage 2 with valid Human-1M 3D hand-pose actions (and optional `action_valid_mask`)
             supervises both video and action.
        """
        is_mixed_tags = EmbodimentRouter._is_batch_tag_sequence(embodiment_tag)
        primary_tag = (
            EmbodimentTag.from_any(embodiment_tag[0])  # type: ignore[index]
            if is_mixed_tags
            else EmbodimentTag.from_any(embodiment_tag)  # type: ignore[arg-type]
        )
        spec = self.router.get_spec(primary_tag)
        cams = camera_names or spec.camera_names

        if future_video is None:
            hist_tmp, _ = self._normalize_video_or_latent_shape(history_video)
            future_video = hist_tmp[:, :, -1:, ...]

        z_hist, z_hist_tokens, z_future_0, hist_grid = self._encode_history_and_future_causally(
            history_video=history_video,
            future_video=future_video,
            camera_names=cams,
        )

        bsz = z_hist.shape[0]
        device = z_hist.device
        dtype = z_hist.dtype

        lam_v = self.config.lambda_video if lambda_video is None else float(lambda_video)
        lam_a = self.config.lambda_action if lambda_action is None else float(lambda_action)
        if video_only or actions is None:
            lam_a = 0.0

        # Sample (sigma_v, sigma_a) via Cosmos-Predict2.5 RectifiedFlowSchedule
        if tau_video is not None or tau_action is not None:
            sigma_v = (
                tau_video.to(device=device, dtype=dtype).reshape(bsz)
                if tau_video is not None
                else (
                    tau.to(device=device, dtype=dtype).reshape(bsz)
                    if tau is not None
                    else self.flow_schedule.sample_sigmas(bsz, device=device, dtype=dtype)
                )
            )
            sigma_a = (
                tau_action.to(device=device, dtype=dtype).reshape(bsz)
                if tau_action is not None
                else sigma_v
            )
        elif tau is not None:
            sigma_v = tau.to(device=device, dtype=dtype).reshape(bsz)
            sigma_a = sigma_v
        else:
            sigma_v, sigma_a = self.flow_schedule.sample_decoupled_sigmas(
                bsz, device=device, dtype=dtype, decoupled_prob=decoupled_time_prob
            )

        eps_v = torch.randn_like(z_future_0)
        z_future_noisy, v_target_video = self.flow_schedule.interpolate(z_future_0, eps_v, sigma_v)

        h_text, text_mask = self._encode_instructions(
            instructions,
            batch_size=bsz,
            device=device,
            dtype=dtype,
            attention_mask=text_attention_mask,
        )

        state_tokens: Optional[torch.Tensor] = None
        if state is not None:
            state_tokens = self.router.encode_state(state, embodiment_tag)
        elif (not video_only) and actions is not None:
            zero_state = torch.zeros((bsz, spec.state_dim), device=device, dtype=dtype)
            state_tokens = self.router.encode_state(zero_state, embodiment_tag)

        noisy_actions: Optional[torch.Tensor] = None
        v_target_action: Optional[torch.Tensor] = None
        if (not video_only) and actions is not None:
            eps_a = torch.randn_like(actions)
            noisy_actions, v_target_action = self.flow_schedule.interpolate(actions, eps_a, sigma_a)

        pred = self.predict_velocity(
            z_hist_tokens=z_hist_tokens,
            noisy_future_latents=z_future_noisy,
            h_text=h_text,
            sigma_video=sigma_v,
            embodiment_tag=embodiment_tag,
            state_tokens=state_tokens,
            noisy_actions=noisy_actions,
            sigma_action=sigma_a if noisy_actions is not None else None,
            committed_action_prefix=committed_action_prefix,
            inject_rtc_noise=inject_rtc_noise,
            prefix_already_noised=prefix_already_noised,
            mode="joint",
            camera_names=cams,
            attention_mask=attention_mask,
            text_attention_mask=text_mask,
            hist_grid_shape=hist_grid,
            cu_seqlens=cu_seqlens,
            sample_ids=sample_ids,
            is_action_mask=is_action_mask,
        )

        v_pred_video = pred["v_video"]
        v_pred_action = pred["v_action"]
        prefix_mask = pred["prefix_mask"]

        per_sample_video_loss = (
            (v_pred_video - v_target_video).pow(2).flatten(start_dim=1).mean(dim=1)
        )
        loss_video = per_sample_video_loss.mean()

        if (
            isinstance(v_pred_action, torch.Tensor)
            and v_target_action is not None
            and lam_a > 0.0
        ):
            diff_sq = (v_pred_action - v_target_action).pow(2)

            # Build effective mask: combine caller `action_loss_mask` + automatic RTC prefix zeroing!
            eff_mask: Optional[torch.Tensor] = None
            if action_loss_mask is not None:
                m = action_loss_mask.to(device=device, dtype=dtype)
                while m.dim() < diff_sq.dim():
                    m = m.unsqueeze(1)
                eff_mask = m.expand_as(diff_sq)

            if prefix_mask is not None:
                free_mask = (~prefix_mask).unsqueeze(-1).to(device=device, dtype=dtype)
                if free_mask.shape[1] == diff_sq.shape[1]:
                    eff_mask = free_mask.expand_as(diff_sq) if eff_mask is None else eff_mask * free_mask

            if eff_mask is not None:
                denom = eff_mask.flatten(start_dim=1).sum(dim=1).clamp_min(1.0)
                per_sample_action_loss = (diff_sq * eff_mask).flatten(start_dim=1).sum(dim=1) / denom
            else:
                per_sample_action_loss = diff_sq.flatten(start_dim=1).mean(dim=1)

            if action_valid_mask is not None:
                valid = action_valid_mask.to(device=device, dtype=dtype).reshape(bsz)
                per_sample_action_loss = per_sample_action_loss * valid
                loss_action = per_sample_action_loss.sum() / valid.sum().clamp_min(1.0)
            else:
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
            "v_action": (
                v_pred_action
                if isinstance(v_pred_action, torch.Tensor)
                else torch.empty(0, device=device, dtype=dtype)
            ),
            "tau": sigma_v,
            "sigma_video": sigma_v,
            "sigma_action": sigma_a,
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
        num_inference_steps: int = 4,
        guidance_scale: float = 0.0,
        uncond_instructions: Union[str, Sequence[str], torch.Tensor] = "",
        text_attention_mask: Optional[torch.Tensor] = None,
        uncond_text_attention_mask: Optional[torch.Tensor] = None,
        causal_history_decode: bool = True,
    ) -> Dict[str, Any]:
        """Sample future video latents and robot action chunk with K/V-cached Euler or FlowUniPC.

        Supported `solver_schedule` values:
          - `"4v4a"`: 4 full joint passes.
          - `"2v4a"`: 2 joint passes (`k=0, 2`) + 2 TRUE action-only cached passes (`k=1, 3`).
          - `"2v2a"`: 2 full joint passes (`k=0, 1`, Dexter default in Tab. 27).
          - `"1v2a"`: 1 joint pass (`k=0`) + 1 TRUE action-only cached pass (`k=1`, G1 Turbo default).
          - `"unipc"`: Multi-step `FlowUniPCMultistepScheduler` (`num_inference_steps`, `shift=rf_shift`,
            optional CFG via `guidance_scale > 0.0`).
        """
        resolved_tag = EmbodimentTag.from_any(embodiment_tag)
        spec = self.router.get_spec(resolved_tag)
        schedule_name = (solver_schedule or self.config.default_solver_schedule).strip().lower()
        if schedule_name != "unipc" and schedule_name not in self.SOLVER_SCHEDULES:
            raise ValueError(
                f"Unknown solver_schedule {schedule_name!r}. "
                f"Choose from {[*self.SOLVER_SCHEDULES.keys(), 'unipc']}"
            )
        cams = camera_names or spec.camera_names

        # 1. Encode history video, language instructions (cached!), and proprioceptive state ONCE
        z_hist, z_hist_tokens, hist_grid = self._ensure_video_latents(
            history_video, condition_mask_value=1.0, camera_names=cams
        )
        bsz, n_cam, _, c_lat, h_lat, w_lat = z_hist.shape
        device = z_hist.device
        dtype = z_hist.dtype

        h_text, text_mask = self._encode_instructions(
            instructions,
            batch_size=bsz,
            device=device,
            dtype=dtype,
            attention_mask=text_attention_mask,
        )
        h_text_uncond: Optional[torch.Tensor] = None
        text_mask_uncond: Optional[torch.Tensor] = None
        if guidance_scale > 0.0:
            h_text_uncond, text_mask_uncond = self._encode_instructions(
                uncond_instructions,
                batch_size=bsz,
                device=device,
                dtype=dtype,
                attention_mask=uncond_text_attention_mask,
            )
        state_tokens = self.router.encode_state(state, resolved_tag)

        # 2. Initialize noisy future video latents and action chunk at sigma = 1.0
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

        self.dit.reset_telemetry()
        step_modes: List[str] = []

        if schedule_name == "unipc":
            sched_v = FlowUniPCMultistepScheduler(
                shift=self.config.rf_shift, solver_order=2, solver_type="bh2"
            )
            sched_a = FlowUniPCMultistepScheduler(
                shift=self.config.rf_shift, solver_order=2, solver_type="bh2"
            )
            sched_v.set_timesteps(num_inference_steps, device=device)
            sched_a.set_timesteps(num_inference_steps, device=device)

            for step_i, t_val in enumerate(sched_v.timesteps):
                step_modes.append("joint")
                sigma_curr = float(sched_v.sigmas[step_i].item())
                pred = self.predict_velocity(
                    z_hist_tokens=z_hist_tokens,
                    noisy_future_latents=z_v,
                    h_text=h_text,
                    sigma_video=sigma_curr,
                    embodiment_tag=resolved_tag,
                    state_tokens=state_tokens,
                    noisy_actions=a_k,
                    sigma_action=sigma_curr,
                    committed_action_prefix=committed_action_prefix,
                    inject_rtc_noise=False,
                    mode="joint",
                    camera_names=cams,
                    text_attention_mask=text_mask,
                    hist_grid_shape=hist_grid,
                )
                v_vid = pred["v_video"]
                v_act = pred["v_action"]

                if guidance_scale > 0.0 and h_text_uncond is not None:
                    pred_u = self.predict_velocity(
                        z_hist_tokens=z_hist_tokens,
                        noisy_future_latents=z_v,
                        h_text=h_text_uncond,
                        sigma_video=sigma_curr,
                        embodiment_tag=resolved_tag,
                        state_tokens=state_tokens,
                        noisy_actions=a_k,
                        sigma_action=sigma_curr,
                        committed_action_prefix=committed_action_prefix,
                        inject_rtc_noise=False,
                        mode="joint",
                        camera_names=cams,
                        text_attention_mask=text_mask_uncond,
                        hist_grid_shape=hist_grid,
                    )
                    # Exact Cosmos-Predict2.5 Video2World CFG: v = cond_v + g * (cond_v - uncond_v)
                    v_vid = v_vid + guidance_scale * (v_vid - pred_u["v_video"])
                    if v_act is not None and pred_u["v_action"] is not None:
                        v_act = v_act + guidance_scale * (v_act - pred_u["v_action"])

                z_v = sched_v.step(v_vid, t_val, z_v).prev_sample
                if v_act is not None:
                    a_k = sched_a.step(v_act, t_val, a_k).prev_sample
                    if committed_action_prefix is not None:
                        d_pref = committed_action_prefix.shape[1]
                        a_k[:, :d_pref, :] = committed_action_prefix.to(device=device, dtype=dtype)
        else:
            steps = self.SOLVER_SCHEDULES[schedule_name]
            sigma_v = 1.0
            sigma_a = 1.0
            kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
            cached_z_future_tokens: Optional[torch.Tensor] = None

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
                    text_attention_mask=text_mask,
                    hist_grid_shape=hist_grid,
                )
                kv_cache = pred["kv_cache"]
                if mode == "joint":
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

        # 3. Real-Time Control Bypass: skip VAE pixel decoding when `decode_video=False`
        predicted_video: Optional[torch.Tensor] = None
        if decode_video and self.vae is not None:
            if causal_history_decode and z_hist.shape[2] > 0:
                z_joint = torch.cat([z_hist, z_v], dim=2)
                full_rgb = self.vae.decode_latents(z_joint, bypass=False)
                if full_rgb is not None:
                    t_hist_pix = self.vae.compute_pixel_frames(int(z_hist.shape[2]))
                    predicted_video = full_rgb[:, :, t_hist_pix:]
            else:
                predicted_video = self.vae.decode_latents(z_v, bypass=False)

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
    """Convenience constructor for GR00T 2 Turbo (Wan 2.2 16x16 48-ch VAE, 70 tok/frame/cam, 1v2a)."""

    def __init__(self, config: Optional[GR00T2Config] = None, preset: str = "tiny", **kwargs: Any) -> None:
        if config is None:
            config = GR00T2Config.from_preset(preset=preset, variant="turbo", **kwargs)
        elif config.variant != "turbo":
            raw = dict(config.__dict__)
            raw["variant"] = "turbo"
            raw["vae_type"] = "wan2.2"
            raw["vae_spatial_compression"] = 16
            raw["vae_latent_channels"] = 48
            raw["default_solver_schedule"] = "1v2a"
            raw["vae_base_channels"] = None
            raw["vae_dec_channels"] = None
            config = GR00T2Config(**raw)
        super().__init__(config=config)
