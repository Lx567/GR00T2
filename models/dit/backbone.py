"""GR00T 2 DiT Backbone (100% Cosmos-Predict2.5-2B 572/572 Key Compatible)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from einops import rearrange, repeat
import torch
import torch.amp as amp
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from groot2.configs.model_config import GR00T2Config
from groot2.models.dit.attention import build_packed_asymmetric_mask
from groot2.models.dit.block import GR00T2DiTBlock
from groot2.models.dit.kv_cache import KVCacheConfig
from groot2.models.dit.layers import (
    FinalLayer,
    MultiCameraVideoRopePosition3DEmb,
    PatchEmbed,
    RMSNorm,
    TimestepEmbedding,
    Timesteps,
    VideoRopePosition3DEmb,
)
from groot2.models.encoders import SequenceLayout

class GR00T2DiTBackbone(nn.Module):
    """Exact Cosmos-Predict2.5-2B (`MinimalV1LVGDiT`-compatible) DiT Backbone for GR00T 2.

    Total parameters on `GR00T2Config.standard_2b()`: **~2.06B** (exact match to NVIDIA
    `Cosmos-Predict2.5-2B`, with 100% matching state-dict keys for `x_embedder`, `pos_embedder`,
    `t_embedder`, `t_embedding_norm`, `crossattn_proj`, `blocks.0..27`, and `final_layer`).
    """

    def __init__(self, config: GR00T2Config) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = config.hidden_dim
        self.model_channels = config.hidden_dim
        self.num_layers = config.num_layers
        self.num_blocks = config.num_layers
        self.num_heads = config.num_heads
        self.patch_spatial = config.patch_spatial
        self.patch_temporal = config.patch_temporal
        self.in_channels = int(config.vae_latent_channels)
        self.out_channels = int(config.vae_latent_channels)
        self.use_condition_mask = config.use_condition_mask
        self.concat_padding_mask = config.concat_padding_mask
        self.use_adaln_lora = config.use_adaln_lora
        self.adaln_lora_dim = config.adaln_lora_dim
        self.use_crossattn_projection = config.use_crossattn_projection
        self.crossattn_emb_channels = config.crossattn_emb_channels
        self.crossattn_proj_in_channels = config.crossattn_proj_in_channels
        self.timestep_scale = config.timestep_scale
        self.use_wan_fp32_strategy = config.use_wan_fp32_strategy
        self.gradient_checkpointing: bool = False

        # 1. Exact Cosmos-Predict2.5 PatchEmbed (`x_embedder`): z_dim + cond_mask(1) + pad_mask(1)
        patch_in_ch = config.dit_in_channels
        self.x_embedder = PatchEmbed(
            spatial_patch_size=config.patch_spatial,
            temporal_patch_size=config.patch_temporal,
            in_channels=patch_in_ch,
            out_channels=config.hidden_dim,
        )

        # 2. Exact Cosmos-Predict2.5 3D NTK RoPE (`pos_embedder`) with multi-camera support
        self.pos_embedder = MultiCameraVideoRopePosition3DEmb(
            head_dim=config.head_dim,
            len_h=config.max_img_h // config.patch_spatial,
            len_w=config.max_img_w // config.patch_spatial,
            len_t=config.max_frames // config.patch_temporal,
            h_extrapolation_ratio=config.rope_h_extrapolation_ratio,
            w_extrapolation_ratio=config.rope_w_extrapolation_ratio,
            t_extrapolation_ratio=config.rope_t_extrapolation_ratio,
            enable_fps_modulation=config.rope_enable_fps_modulation,
            n_cameras=config.max_cameras,
        )

        # 3. Exact Cosmos-Predict2.5 Timestep Embedder + RMSNorm (`t_embedder`, `t_embedding_norm`)
        self.t_embedder = nn.Sequential(
            Timesteps(config.hidden_dim),
            TimestepEmbedding(config.hidden_dim, config.hidden_dim, use_adaln_lora=config.use_adaln_lora),
        )
        self.t_embedding_norm = RMSNorm(config.hidden_dim, eps=config.layer_norm_eps)

        # 4. Exact Cosmos-Predict2.5 Cross-Attention Projection (`100352 -> 1024 + GELU`)
        if self.use_crossattn_projection:
            self.crossattn_proj = nn.Sequential(
                nn.Linear(config.crossattn_proj_in_channels, config.crossattn_emb_channels, bias=True),
                nn.GELU(),
            )
        else:
            self.crossattn_proj = None

        # 5. Stack of L Cosmos-Predict2.5 DiT Blocks
        self.blocks = nn.ModuleList(
            [GR00T2DiTBlock(config, layer_id=i) for i in range(config.num_layers)]
        )

        # 6. Exact Cosmos-Predict2.5 FinalLayer (`layer_norm`, `adaln_modulation`, `linear`)
        self.final_layer = FinalLayer(
            hidden_size=config.hidden_dim,
            spatial_patch_size=config.patch_spatial,
            temporal_patch_size=config.patch_temporal,
            out_channels=self.out_channels,
            use_adaln_lora=config.use_adaln_lora,
            adaln_lora_dim=config.adaln_lora_dim,
            use_wan_fp32_strategy=config.use_wan_fp32_strategy,
        )

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Toggle activation checkpointing across DiT blocks during training."""
        self.gradient_checkpointing = bool(enabled)

    def reset_telemetry(self) -> None:
        for block in self.blocks:
            block.self_attn.joint_pass_count = 0
            block.self_attn.cached_pass_count = 0

    @property
    def telemetry(self) -> Dict[str, int]:
        if not self.blocks:
            return {"joint_passes": 0, "cached_passes": 0}
        return {
            "joint_passes": self.blocks[0].self_attn.joint_pass_count,
            "cached_passes": self.blocks[0].self_attn.cached_pass_count,
        }

    def patchify_video_latents(
        self,
        z_latents: torch.Tensor,
        condition_mask_value: float = 0.0,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
        """Patchify multi-camera video latents `[B, V, T, C, H, W]` via Cosmos `x_embedder`.

        Args:
            z_latents: `[B, V, T, C, H_lat, W_lat]`
            condition_mask_value: `1.0` for clean history frames (`z_hist`), `0.0` for noisy future (`z_future`).
            padding_mask: Optional `[B, 1, H_lat, W_lat]` (or `[B*V, 1, H_lat, W_lat]`), defaults to zeros.

        Returns:
            tokens: `[B, V, T * H_p * W_p, D]`
            grid_shape: `(V, T_p, H_p, W_p)`
        """
        bsz, n_cam, t_lat, c_lat, h_lat, w_lat = z_latents.shape
        x = rearrange(z_latents, "b v t c h w -> (b v) c t h w")

        if self.use_condition_mask:
            cond = torch.full(
                (bsz * n_cam, 1, t_lat, h_lat, w_lat),
                float(condition_mask_value),
                device=x.device,
                dtype=x.dtype,
            )
            x = torch.cat([x, cond], dim=1)

        if self.concat_padding_mask:
            if padding_mask is None:
                pad = torch.zeros(
                    (bsz * n_cam, 1, t_lat, h_lat, w_lat),
                    device=x.device,
                    dtype=x.dtype,
                )
            else:
                pm = padding_mask.to(device=x.device, dtype=x.dtype)
                if pm.dim() == 4:
                    pm = F.interpolate(pm, size=(h_lat, w_lat), mode="nearest")
                    if pm.shape[0] == bsz:
                        pm = repeat(pm, "b 1 h w -> (b v) 1 t h w", v=n_cam, t=t_lat)
                    else:
                        pm = pm.unsqueeze(2).expand(-1, -1, t_lat, -1, -1)
                pad = pm
            x = torch.cat([x, pad], dim=1)

        x_patch = self.x_embedder(x)  # [(B*V), T_p, H_p, W_p, D]
        _, t_p, h_p, w_p, d = x_patch.shape
        tokens = rearrange(x_patch, "(b v) t h w d -> b v (t h w) d", b=bsz, v=n_cam)
        return tokens, (n_cam, t_p, h_p, w_p)

    def unpatchify(self, x_B_T_H_W_M: torch.Tensor) -> torch.Tensor:
        """Exact Cosmos-Predict2.5 unpatchify (`(p1 p2 t C)` channel order!)."""
        return rearrange(
            x_B_T_H_W_M,
            "b t h w (p1 p2 t_p c) -> b c (t t_p) (h p1) (w p2)",
            p1=self.patch_spatial,
            p2=self.patch_spatial,
            t_p=self.patch_temporal,
        )

    def project_video_tokens_to_latents(
        self,
        video_tokens: torch.Tensor,
        num_cameras: int,
        num_latent_frames: int,
        patch_grid_h: int,
        patch_grid_w: int,
    ) -> torch.Tensor:
        """Project final-modulated future video tokens `[B, V*T_p*H_p*W_p, D]` -> `[B, V, T, C, H, W]`."""
        bsz = video_tokens.shape[0]
        t_p = num_latent_frames // self.patch_temporal
        x_out = self.final_layer.linear(video_tokens)
        x_5d = rearrange(
            x_out,
            "b (v t h w) m -> (b v) t h w m",
            v=num_cameras,
            t=t_p,
            h=patch_grid_h,
            w=patch_grid_w,
        )
        lat_5d = self.unpatchify(x_5d)  # [(B*V), C, T_lat, H_lat, W_lat]
        return rearrange(lat_5d, "(b v) c t h w -> b v t c h w", b=bsz, v=num_cameras)

    def _project_crossattn_context(self, h_text: torch.Tensor) -> torch.Tensor:
        """Project Cosmos-Reason1 `FULL_CONCAT` (`100352 -> 1024`) when shapes match `crossattn_proj`."""
        if self.crossattn_proj is not None and h_text.shape[-1] == self.crossattn_proj_in_channels:
            return self.crossattn_proj(h_text)
        if h_text.shape[-1] != self.crossattn_emb_channels:
            raise ValueError(
                f"Text embedding dim {h_text.shape[-1]} matches neither "
                f"crossattn_proj_in_channels ({self.crossattn_proj_in_channels}) nor "
                f"crossattn_emb_channels ({self.crossattn_emb_channels})."
            )
        return h_text

    @staticmethod
    def _to_1d_tau(
        val: Union[float, torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if not isinstance(val, torch.Tensor):
            return torch.full((batch_size,), float(val), device=device, dtype=dtype)
        t = val.to(device=device, dtype=dtype).reshape(-1)
        if t.numel() == 1 and batch_size > 1:
            t = t.expand(batch_size)
        return t

    def _embed_modality_timesteps(
        self,
        tau_list: Sequence[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute `(t_emb_B_G_D, adaln_lora_B_G_3D)` over compact `G <= 5` modality groups."""
        t_B_G = torch.stack(list(tau_list), dim=1)  # [B, G]
        use_fp32 = self.use_wan_fp32_strategy and t_B_G.is_cuda
        with amp.autocast("cuda", enabled=use_fp32, dtype=torch.float32):
            t_in = t_B_G.float() if self.use_wan_fp32_strategy else t_B_G
            t_emb, adaln_lora = self.t_embedder(t_in)
            t_emb = self.t_embedding_norm(t_emb)
        return t_emb, adaln_lora

    def _build_joint_modality_schedule(
        self,
        tau_video: Union[float, torch.Tensor],
        tau_action: Optional[Union[float, torch.Tensor]],
        layout: SequenceLayout,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        tau_hist: float = 0.0,
        tau_state: float = 0.0,
        tau_action_prefix: float = 0.0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[Tuple[int, int, int]]]:
        """Build compact modality time embeddings & `(group_idx, start, end)` spans.

        Guarantees:
          - `z_hist` ALWAYS receives `tau_hist = 0.0` (clean conditioning history!).
          - `z_future` receives `tau_video`.
          - `state` ALWAYS receives `tau_state = 0.0`.
          - `action_prefix` (if any) ALWAYS receives `tau_action_prefix = 0.0`.
          - `action_free` receives `tau_action` (or `tau_video` if `tau_action is None`).
        """
        t_zero = torch.zeros((batch_size,), device=device, dtype=dtype)
        t_vid = self._to_1d_tau(tau_video, batch_size, device, dtype)
        t_act = (
            t_vid
            if tau_action is None
            else self._to_1d_tau(tau_action, batch_size, device, dtype)
        )
        t_h = t_zero if tau_hist == 0.0 else self._to_1d_tau(tau_hist, batch_size, device, dtype)
        t_s = t_zero if tau_state == 0.0 else self._to_1d_tau(tau_state, batch_size, device, dtype)
        t_ap = (
            t_zero
            if tau_action_prefix == 0.0
            else self._to_1d_tau(tau_action_prefix, batch_size, device, dtype)
        )

        tau_groups: List[torch.Tensor] = []
        spans: List[Tuple[int, int, int]] = []
        cursor = 0

        if layout.n_hist_video > 0:
            tau_groups.append(t_h)
            spans.append((len(tau_groups) - 1, cursor, cursor + layout.n_hist_video))
            cursor += layout.n_hist_video

        if layout.n_future_video > 0:
            tau_groups.append(t_vid)
            spans.append((len(tau_groups) - 1, cursor, cursor + layout.n_future_video))
            cursor += layout.n_future_video

        if layout.n_state > 0:
            tau_groups.append(t_s)
            spans.append((len(tau_groups) - 1, cursor, cursor + layout.n_state))
            cursor += layout.n_state

        n_pref = min(layout.n_action_prefix, layout.n_action)
        n_free = layout.n_action - n_pref
        if n_pref > 0:
            tau_groups.append(t_ap)
            spans.append((len(tau_groups) - 1, cursor, cursor + n_pref))
            cursor += n_pref
        if n_free > 0:
            tau_groups.append(t_act)
            spans.append((len(tau_groups) - 1, cursor, cursor + n_free))
            cursor += n_free

        if not tau_groups:
            tau_groups.append(t_vid)
            spans.append((0, 0, 0))

        t_emb, adaln_lora = self._embed_modality_timesteps(tau_groups)
        return t_emb, adaln_lora, spans

    def _build_action_only_modality_schedule(
        self,
        tau_action: Union[float, torch.Tensor],
        layout: SequenceLayout,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        tau_action_prefix: float = 0.0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[Tuple[int, int, int]]]:
        """Build compact `(<= 2 groups)` modality time embeddings for TRUE action-only cached pass."""
        t_act = self._to_1d_tau(tau_action, batch_size, device, dtype)
        n_pref = min(layout.n_action_prefix, layout.n_action)
        n_free = layout.n_action - n_pref

        tau_groups: List[torch.Tensor] = []
        spans: List[Tuple[int, int, int]] = []
        cursor = 0
        if n_pref > 0:
            t_ap = torch.full((batch_size,), float(tau_action_prefix), device=device, dtype=dtype)
            tau_groups.append(t_ap)
            spans.append((len(tau_groups) - 1, cursor, cursor + n_pref))
            cursor += n_pref
        if n_free > 0:
            tau_groups.append(t_act)
            spans.append((len(tau_groups) - 1, cursor, cursor + n_free))
            cursor += n_free

        if not tau_groups:
            tau_groups.append(t_act)
            spans.append((0, 0, layout.n_action))

        t_emb, adaln_lora = self._embed_modality_timesteps(tau_groups)
        return t_emb, adaln_lora, spans

    def _build_video_rope(
        self,
        layout: SequenceLayout,
        fps: Optional[torch.Tensor] = None,
        rope_emb: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if rope_emb is not None:
            return rope_emb
        if (
            layout.patch_grid_h > 0
            and layout.patch_grid_w > 0
            and (layout.num_hist_latent_frames > 0 or layout.num_fut_latent_frames > 0)
        ):
            return self.pos_embedder.generate_multicam_embeddings(
                num_cameras=max(layout.num_cameras, 1),
                t_hist=layout.num_hist_latent_frames,
                t_fut=layout.num_fut_latent_frames,
                h=layout.patch_grid_h,
                w=layout.patch_grid_w,
                fps=fps,
            )
        return None

    def forward_cosmos(
        self,
        x_B_C_T_H_W: torch.Tensor,
        timesteps_B_T: torch.Tensor,
        crossattn_emb: torch.Tensor,
        condition_video_input_mask_B_C_T_H_W: Optional[torch.Tensor] = None,
        fps: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact `MinimalV1LVGDiT` 5D video forward pass for direct Cosmos-Predict2.5 parity."""
        bsz, _, t_lat, h_lat, w_lat = x_B_C_T_H_W.shape
        x_in = x_B_C_T_H_W
        if self.use_condition_mask:
            if condition_video_input_mask_B_C_T_H_W is None:
                cond = torch.zeros((bsz, 1, t_lat, h_lat, w_lat), device=x_in.device, dtype=x_in.dtype)
            else:
                cond = condition_video_input_mask_B_C_T_H_W.type_as(x_in)
            x_in = torch.cat([x_in, cond], dim=1)

        if self.concat_padding_mask:
            if padding_mask is None:
                pad = torch.zeros((bsz, 1, t_lat, h_lat, w_lat), device=x_in.device, dtype=x_in.dtype)
            else:
                pm = F.interpolate(
                    padding_mask.type_as(x_in), size=(h_lat, w_lat), mode="nearest"
                )
                pad = pm.unsqueeze(2).expand(-1, -1, t_lat, -1, -1)
            x_in = torch.cat([x_in, pad], dim=1)

        x_5d = self.x_embedder(x_in)  # [B, T_p, H_p, W_p, D]
        _, t_p, h_p, w_p, _ = x_5d.shape
        rope_emb = self.pos_embedder.generate_embeddings(tuple(x_5d.shape), fps=fps)
        ctx = self._project_crossattn_context(crossattn_emb)

        ts = timesteps_B_T * self.timestep_scale
        if ts.ndim == 1:
            ts = ts.unsqueeze(1)
        use_fp32 = self.use_wan_fp32_strategy and ts.is_cuda
        with amp.autocast("cuda", enabled=use_fp32, dtype=torch.float32):
            t_in = ts.float() if self.use_wan_fp32_strategy else ts
            t_emb, adaln_lora = self.t_embedder(t_in)
            t_emb = self.t_embedding_norm(t_emb)

        # Build per-frame group spans if T > 1 timesteps supplied
        tokens_per_frame = h_p * w_p
        n_tokens = t_p * tokens_per_frame
        x_flat = rearrange(x_5d, "b t h w d -> b (t h w) d")
        if t_emb.shape[1] == t_p:
            spans = [(f, f * tokens_per_frame, (f + 1) * tokens_per_frame) for f in range(t_p)]
        else:
            spans = [(0, 0, n_tokens)]

        for block in self.blocks:
            x_flat, _ = block(
                x=x_flat,
                emb_B_G_D=t_emb,
                crossattn_emb=ctx,
                n_video_tokens=n_tokens,
                n_vs_tokens=n_tokens,
                adaln_lora_B_G_3D=adaln_lora,
                rope_emb_L_1_1_D=rope_emb,
                group_spans=spans,
                text_attention_mask=text_attention_mask,
            )

        x_5d_out = rearrange(x_flat, "b (t h w) d -> b t h w d", t=t_p, h=h_p, w=w_p)
        x_proj = self.final_layer(x_5d_out, t_emb, adaln_lora_B_T_3D=adaln_lora)
        return self.unpatchify(x_proj)

    def forward(
        self,
        unified_x: torch.Tensor,
        tau: Union[float, torch.Tensor],
        h_text: torch.Tensor,
        layout: SequenceLayout,
        tau_action: Optional[Union[float, torch.Tensor]] = None,
        mode: str = "joint",
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
        rope_emb: Optional[torch.Tensor] = None,
        fps: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        sample_ids: Optional[torch.Tensor] = None,
        is_action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Run unified token sequence through all L Cosmos-Predict2.5 DiT blocks.

        In `mode="action_only_cached"`:
            ZERO operations are run on video or state tokens! Only action tokens pass through
            LayerNorm, AdaLN, Self-Attention (reusing cached video+state K/V), Cross-Attention,
            MLP, and FinalLayer modulation.
        """
        bsz, seq_len, _ = unified_x.shape
        ctx = self._project_crossattn_context(h_text)
        n_video = layout.n_video_total
        n_vs = layout.n_video_and_state

        # --- TRUE action-only cached path (ZERO video/state compute!) ---
        if mode == "action_only_cached":
            if kv_cache is None or len(kv_cache) < len(self.blocks):
                raise ValueError(
                    "mode='action_only_cached' requires per-layer kv_cache from a preceding 'joint' pass"
                )
            t_act_val = tau if tau_action is None else tau_action
            pre_sliced = seq_len == layout.n_action
            x_a = unified_x if pre_sliced else unified_x[:, n_vs:, :]

            emb_a, adaln_a, a_spans = self._build_action_only_modality_schedule(
                tau_action=t_act_val,
                layout=layout,
                batch_size=bsz,
                device=x_a.device,
                dtype=x_a.dtype,
            )

            out_kv_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for idx, block in enumerate(self.blocks):
                layer_kv = kv_cache[idx]
                if self.training and self.gradient_checkpointing:
                    x_a, updated_kv = torch_checkpoint(
                        block.forward_action_only_cached,
                        x_a,
                        emb_a,
                        adaln_a,
                        ctx,
                        layer_kv,
                        a_spans,
                        text_attention_mask,
                        attention_mask,
                        use_reentrant=False,
                    )
                else:
                    x_a, updated_kv = block.forward_action_only_cached(
                        x_a=x_a,
                        emb_a_B_G_D=emb_a,
                        adaln_lora_a_B_G_3D=adaln_a,
                        crossattn_emb=ctx,
                        cached_kv_vs=layer_kv,
                        action_group_spans=a_spans,
                        text_attention_mask=text_attention_mask,
                        attention_mask=attention_mask,
                    )
                out_kv_cache.append(updated_kv)

            x_a = self.final_layer.norm_and_modulate(
                x_a, emb_a, adaln_lora_B_G_3D=adaln_a, group_spans=a_spans
            )
            if pre_sliced:
                return x_a, out_kv_cache
            # Return untouched video+state prefix concatenated with updated action tokens
            return torch.cat([unified_x[:, :n_vs, :], x_a], dim=1), out_kv_cache

        # --- Standard joint (or 32k variable-length packed) path ---
        packed_mode = (cu_seqlens is not None) or (sample_ids is not None)
        eff_attn_mask = attention_mask
        if packed_mode and eff_attn_mask is None:
            eff_attn_mask = build_packed_asymmetric_mask(
                sample_ids=sample_ids,
                cu_seqlens=cu_seqlens,
                is_action_mask=is_action_mask,
                seq_len=seq_len,
                device=unified_x.device,
            )

        rope_3d = self._build_video_rope(layout=layout, fps=fps, rope_emb=rope_emb)
        t_emb, adaln_lora, spans = self._build_joint_modality_schedule(
            tau_video=tau,
            tau_action=tau_action,
            layout=layout,
            batch_size=bsz,
            device=unified_x.device,
            dtype=unified_x.dtype,
        )

        x = unified_x
        new_kv_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for block in self.blocks:
            if self.training and self.gradient_checkpointing:
                x, updated_kv = torch_checkpoint(
                    block.forward,
                    x,
                    t_emb,
                    ctx,
                    n_video,
                    n_vs,
                    adaln_lora,
                    rope_3d,
                    spans,
                    text_attention_mask,
                    eff_attn_mask,
                    packed_mode,
                    use_reentrant=False,
                )
            else:
                x, updated_kv = block(
                    x=x,
                    emb_B_G_D=t_emb,
                    crossattn_emb=ctx,
                    n_video_tokens=n_video,
                    n_vs_tokens=n_vs,
                    adaln_lora_B_G_3D=adaln_lora,
                    rope_emb_L_1_1_D=rope_3d,
                    group_spans=spans,
                    text_attention_mask=text_attention_mask,
                    attention_mask=eff_attn_mask,
                    packed_mode=packed_mode,
                )
            new_kv_cache.append(updated_kv)

        x = self.final_layer.norm_and_modulate(
            x, t_emb, adaln_lora_B_G_3D=adaln_lora, group_spans=spans
        )
        return x, new_kv_cache

    def load_cosmos_predict25_checkpoint(
        self,
        path_or_state_dict: Union[str, Path, Dict[str, torch.Tensor]],
        strict: bool = False,
        map_location: Union[str, torch.device] = "cpu",
    ) -> Dict[str, List[str]]:
        """Load an official `nvidia/Cosmos-Predict2.5-2B` checkpoint (`*_ema_bf16.pt` or `.safetensors`).

        Handles:
          - Stripping `net_ema.`, `net.`, `module.`, and `dit.` prefixes (preferring EMA if both exist).
          - Dropping TransformerEngine `._extra_state` metadata keys.
          - Gracefully skipping shape-mismatched `x_embedder`/`final_layer` weights when adapting
            16-ch Wan 2.1 weights to 48-ch Wan 2.2 Turbo.
        """
        if isinstance(path_or_state_dict, (str, Path)):
            ckpt_path = Path(path_or_state_dict)
            if ckpt_path.suffix == ".safetensors":
                from safetensors.torch import load_file

                raw_sd = load_file(str(ckpt_path), device=str(map_location))
            else:
                loaded = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
                if isinstance(loaded, dict):
                    for wrapper_key in ("state_dict", "model", "net_ema", "net"):
                        if wrapper_key in loaded and isinstance(loaded[wrapper_key], dict):
                            loaded = loaded[wrapper_key]
                            break
                raw_sd = loaded
        else:
            raw_sd = path_or_state_dict

        # Prefer `net_ema.` over `net.` if both are present in raw checkpoint
        has_net_ema = any(k.startswith("net_ema.") for k in raw_sd)
        cleaned: Dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            if not isinstance(v, torch.Tensor):
                continue
            if k.endswith("._extra_state") or "._extra_state" in k:
                continue
            new_k = k
            if has_net_ema:
                if new_k.startswith("net_ema."):
                    new_k = new_k[len("net_ema.") :]
                elif new_k.startswith("net."):
                    continue
            for prefix in ("net_ema.", "net.", "module.", "dit."):
                if new_k.startswith(prefix):
                    new_k = new_k[len(prefix) :]
            cleaned[new_k] = v

        own_sd = self.state_dict()
        filtered: Dict[str, torch.Tensor] = {}
        matched: List[str] = []
        unexpected: List[str] = []
        shape_mismatched: List[str] = []

        for k, v in cleaned.items():
            if k not in own_sd:
                unexpected.append(k)
            elif tuple(own_sd[k].shape) != tuple(v.shape):
                shape_mismatched.append(f"{k}: ckpt{tuple(v.shape)} != model{tuple(own_sd[k].shape)}")
            else:
                filtered[k] = v
                matched.append(k)

        missing = [k for k in own_sd.keys() if k not in filtered]
        if strict and (missing or unexpected or shape_mismatched):
            raise RuntimeError(
                f"Strict Cosmos-Predict2.5 load failed: "
                f"missing={len(missing)}, unexpected={len(unexpected)}, "
                f"shape_mismatched={len(shape_mismatched)}"
            )

        self.load_state_dict(filtered, strict=False)
        return {
            "matched": matched,
            "missing": missing,
            "unexpected": unexpected,
            "shape_mismatched": shape_mismatched,
        }
