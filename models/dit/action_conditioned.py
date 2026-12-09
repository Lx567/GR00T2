"""Action-Chunk Conditioned DiT (DreamDojo / Cosmos-Predict2.5 Action World Model)."""

from __future__ import annotations

from typing import Optional

from einops import rearrange
import torch
import torch.amp as amp
import torch.nn as nn
import torch.nn.functional as F

from groot2.configs.model_config import GR00T2Config
from groot2.models.dit.backbone import GR00T2DiTBackbone

# ---------------------------------------------------------------------------
# ActionChunkConditionedDiT (Cosmos-Predict2.5 DreamDojo / Action-Conditioned WFM)
# ---------------------------------------------------------------------------


class _ActionConditionMlp(nn.Module):
    """Exact Cosmos-Predict2.5 action embedder MLP (`fc1 -> GELU(tanh) -> fc2`)."""

    def __init__(self, in_features: int, hidden_features: int, out_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.activation = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation(self.fc1(x)))


class ActionChunkConditionedDiT(GR00T2DiTBackbone):
    """Cosmos-Predict2.5 `ActionChunkConditionedMinimalV1LVGDiT` for DreamDojo & Action World Models.

    Groups `temporal_compression_ratio` (default 4) robot actions per future latent frame,
    projects via `action_embedder_B_D` & `action_embedder_B_3D`, zero-pads context frames,
    masks conditional frames via `(1 - condition_video_input_mask)`, and injects additively into
    per-latent-frame `t_embedding_B_T_D` and `adaln_lora_B_T_3D`.
    100% weight-compatible with base `nvidia/Cosmos-Predict2.5-2B` checkpoints (`strict=False`)!
    """

    def __init__(
        self,
        config: GR00T2Config,
        action_dim: int = 32,
        temporal_compression_ratio: int = 4,
        hidden_dim_in_action_embedder: Optional[int] = None,
    ) -> None:
        super().__init__(config)
        self.action_dim = int(action_dim)
        self.num_action_per_latent_frame = int(temporal_compression_ratio)
        act_hid = hidden_dim_in_action_embedder or (self.model_channels * 4)
        in_feat = self.action_dim * self.num_action_per_latent_frame

        self.action_embedder_B_D = _ActionConditionMlp(in_feat, act_hid, self.model_channels)
        self.action_embedder_B_3D = _ActionConditionMlp(in_feat, act_hid, self.model_channels * 3)

    def forward(  # type: ignore[override]
        self,
        x_B_C_T_H_W: torch.Tensor,
        timesteps_B_T: torch.Tensor,
        crossattn_emb: torch.Tensor,
        action: torch.Tensor,
        condition_video_input_mask_B_C_T_H_W: Optional[torch.Tensor] = None,
        fps: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
        timesteps_are_scaled_1000: bool = False,
    ) -> torch.Tensor:
        """Predict video velocity `[B, C, T, H, W]` conditioned on per-latent-frame action chunks."""
        bsz, _, t_lat, h_lat, w_lat = x_B_C_T_H_W.shape

        # Group action chunk `[B, T_act, D_act]` -> `[B, T_act_lat, k * D_act]`
        k = self.num_action_per_latent_frame
        n_act = action.shape[1]
        if n_act % k != 0:
            pad_n = k - (n_act % k)
            action = torch.cat([action, action[:, -1:, :].expand(-1, pad_n, -1)], dim=1)
        t_act_lat = action.shape[1] // k
        act_grouped = action.reshape(bsz, t_act_lat, k * self.action_dim)

        act_emb_D = self.action_embedder_B_D(act_grouped)  # [B, T_act_lat, D]
        act_emb_3D = self.action_embedder_B_3D(act_grouped)  # [B, T_act_lat, 3D]

        # Align temporal length with video latents T_lat by prepending zero context frames
        if t_act_lat < t_lat:
            n_ctx = t_lat - t_act_lat
            zero_d = torch.zeros((bsz, n_ctx, self.model_channels), device=act_emb_D.device, dtype=act_emb_D.dtype)
            zero_3d = torch.zeros((bsz, n_ctx, 3 * self.model_channels), device=act_emb_3D.device, dtype=act_emb_3D.dtype)
            act_emb_D = torch.cat([zero_d, act_emb_D], dim=1)
            act_emb_3D = torch.cat([zero_3d, act_emb_3D], dim=1)
        elif t_act_lat > t_lat:
            act_emb_D = act_emb_D[:, :t_lat, :]
            act_emb_3D = act_emb_3D[:, :t_lat, :]

        if condition_video_input_mask_B_C_T_H_W is not None:
            fut_mask = (1.0 - condition_video_input_mask_B_C_T_H_W[:, 0, :, 0, 0]).unsqueeze(-1)
            act_emb_D = act_emb_D * fut_mask.to(dtype=act_emb_D.dtype)
            act_emb_3D = act_emb_3D * fut_mask.to(dtype=act_emb_3D.dtype)

        x_in = x_B_C_T_H_W
        if self.use_condition_mask:
            cond = (
                torch.zeros((bsz, 1, t_lat, h_lat, w_lat), device=x_in.device, dtype=x_in.dtype)
                if condition_video_input_mask_B_C_T_H_W is None
                else condition_video_input_mask_B_C_T_H_W.type_as(x_in)
            )
            x_in = torch.cat([x_in, cond], dim=1)
        if self.concat_padding_mask:
            if padding_mask is None:
                pad = torch.zeros((bsz, 1, t_lat, h_lat, w_lat), device=x_in.device, dtype=x_in.dtype)
            else:
                pm = F.interpolate(padding_mask.type_as(x_in), size=(h_lat, w_lat), mode="nearest")
                pad = pm.unsqueeze(2).expand(-1, -1, t_lat, -1, -1)
            x_in = torch.cat([x_in, pad], dim=1)

        x_5d = self.x_embedder(x_in)
        _, t_p, h_p, w_p, _ = x_5d.shape
        rope_emb = self.pos_embedder.generate_embeddings(tuple(x_5d.shape), fps=fps)
        ctx = self._project_crossattn_context(crossattn_emb)

        ts = timesteps_B_T * self.timestep_scale if timesteps_are_scaled_1000 else timesteps_B_T
        if ts.ndim == 1:
            ts = ts.unsqueeze(1).expand(bsz, t_p)
        elif ts.shape[1] == 1 and t_p > 1:
            ts = ts.expand(bsz, t_p)

        use_fp32 = self.use_wan_fp32_strategy and ts.is_cuda
        with amp.autocast("cuda", enabled=use_fp32, dtype=torch.float32):
            t_in = ts.float() if self.use_wan_fp32_strategy else ts
            t_emb, adaln_lora = self.t_embedder(t_in)
            t_emb = self.t_embedding_norm(t_emb + act_emb_D.to(dtype=t_emb.dtype))
            if adaln_lora is not None:
                adaln_lora = adaln_lora + act_emb_3D.to(dtype=adaln_lora.dtype)

        tokens_per_frame = h_p * w_p
        n_tokens = t_p * tokens_per_frame
        x_flat = rearrange(x_5d, "b t h w d -> b (t h w) d")
        spans = [(f, f * tokens_per_frame, (f + 1) * tokens_per_frame) for f in range(t_p)]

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
