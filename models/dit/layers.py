"""Pure-PyTorch Cosmos-Predict2.5 DiT Primitives (RMSNorm, 3D NTK RoPE, Timesteps, PatchEmbed, FinalLayer)."""

from __future__ import annotations

from collections import namedtuple
import math
from typing import Optional, Sequence, Tuple, Union

from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import torch
import torch.amp as amp
import torch.nn as nn
import torch.nn.functional as F

VideoSize = namedtuple("VideoSize", ["T", "H", "W"])


def _apply_grouped_modulate(
    x: torch.Tensor,
    norm_layer: nn.Module,
    shift: torch.Tensor,
    scale: torch.Tensor,
    group_spans: Optional[Sequence[Tuple[int, int, int]]] = None,
) -> torch.Tensor:
    """Apply `norm(x) * (1 + scale) + shift` via compact modality broadcasting (no [B, N, 9D] blowup)."""
    x_norm = norm_layer(x)
    shift_t = shift.to(dtype=x_norm.dtype)
    scale_t = scale.to(dtype=x_norm.dtype)

    if group_spans is None or shift_t.shape[1] == 1:
        s = shift_t if shift_t.dim() == 3 else shift_t.unsqueeze(1)
        sc = scale_t if scale_t.dim() == 3 else scale_t.unsqueeze(1)
        return x_norm * (1.0 + sc) + s

    if len(group_spans) == 1:
        g, start, end = group_spans[0]
        if start == 0 and end == x_norm.shape[1]:
            return x_norm * (1.0 + scale_t[:, g : g + 1, :]) + shift_t[:, g : g + 1, :]

    out_parts = []
    for g, start, end in group_spans:
        if end <= start:
            continue
        out_parts.append(
            x_norm[:, start:end, :] * (1.0 + scale_t[:, g : g + 1, :]) + shift_t[:, g : g + 1, :]
        )
    return torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]


def _apply_grouped_gate_residual(
    x: torch.Tensor,
    delta: torch.Tensor,
    gate: torch.Tensor,
    group_spans: Optional[Sequence[Tuple[int, int, int]]] = None,
) -> torch.Tensor:
    """Apply `x + gate * delta` via compact modality broadcasting."""
    gate_t = gate.to(dtype=delta.dtype)
    if group_spans is None or gate_t.shape[1] == 1:
        g = gate_t if gate_t.dim() == 3 else gate_t.unsqueeze(1)
        return x + g * delta

    if len(group_spans) == 1:
        g_idx, start, end = group_spans[0]
        if start == 0 and end == delta.shape[1]:
            return x + gate_t[:, g_idx : g_idx + 1, :] * delta

    out_parts = []
    for g_idx, start, end in group_spans:
        if end <= start:
            continue
        out_parts.append(
            x[:, start:end, :] + gate_t[:, g_idx : g_idx + 1, :] * delta[:, start:end, :]
        )
    return torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]


# ---------------------------------------------------------------------------
# Pure-PyTorch Cosmos-Predict2.5 Primitives (100% State-Dict Compatible)
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Pure-PyTorch RMSNorm matching `te.pytorch.RMSNorm` parameter name `weight` and eps=1e-6."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self._norm(x.float()).type_as(x)
        return out * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    x: torch.Tensor,
    freqs: torch.Tensor,
    tensor_format: str = "bshd",
    use_fp32: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch drop-in replacement for `te.pytorch.attention.rope.apply_rotary_pos_emb`.

    Args:
        x: Tensor of shape `[B, S, H, D]` (when `tensor_format="bshd"`) or `[S, B, H, D]`.
        freqs: RoPE angles of shape `[S, 1, 1, D]` (or `[B, S, 1, D]` / `[1, S, 1, D]`).
        tensor_format: `"bshd"` (default) or `"sbhd"`.
        use_fp32: Upcast `x` to float32 during rotation (Wan / Cosmos FP32 strategy).
    """
    orig_dtype = x.dtype
    x_work = x.float() if use_fp32 else x

    if freqs.dim() == 4:
        if tensor_format == "bshd":
            # Cosmos VideoRopePosition3DEmb returns [S, 1, 1, D] -> [1, S, 1, D]
            if freqs.shape[0] == x_work.shape[1] and freqs.shape[1] == 1:
                freqs_b = freqs.transpose(0, 1)
            else:
                freqs_b = freqs
        else:
            freqs_b = freqs
    else:
        raise ValueError(f"Expected 4D rope freqs, got shape {tuple(freqs.shape)}")

    freqs_b = freqs_b.to(device=x_work.device, dtype=x_work.dtype)
    cos = freqs_b.cos()
    sin = freqs_b.sin()
    out = (x_work * cos) + (_rotate_half(x_work) * sin)
    return out.to(dtype=orig_dtype)


class GPT2FeedForward(nn.Module):
    """Exact Cosmos-Predict2.5 2-matrix GELU FFN (`layer1`, `layer2`, `bias=False`)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.activation = nn.GELU()
        self.layer1 = nn.Linear(d_model, d_ff, bias=False)
        self.layer2 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self._layer_id: Optional[int] = None
        self._dim = d_model
        self._hidden_dim = d_ff
        self.init_weights()

    def init_weights(self) -> None:
        std = 1.0 / math.sqrt(self._dim)
        nn.init.trunc_normal_(self.layer1.weight, std=std, a=-3 * std, b=3 * std)
        std = 1.0 / math.sqrt(self._hidden_dim)
        if self._layer_id is not None:
            std = std / math.sqrt(2 * (self._layer_id + 1))
        nn.init.trunc_normal_(self.layer2.weight, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(self.drop(self.activation(self.layer1(x))))


class VideoRopePosition3DEmb(nn.Module):
    """Exact Cosmos-Predict2.5 3D Factorized NTK RoPE (`dim_h=42, dim_w=42, dim_t=44` for head_dim=128)."""

    def __init__(
        self,
        *,
        head_dim: int,
        len_h: int,
        len_w: int,
        len_t: int,
        base_fps: int = 24,
        h_extrapolation_ratio: float = 3.0,
        w_extrapolation_ratio: float = 3.0,
        t_extrapolation_ratio: float = 1.0,
        enable_fps_modulation: bool = False,
        **kwargs: Any,
    ) -> None:
        del kwargs
        super().__init__()
        self.register_buffer("seq", torch.arange(max(len_h, len_w, len_t), dtype=torch.float32))
        self.base_fps = base_fps
        self.max_h = len_h
        self.max_w = len_w
        self.max_t = len_t
        self.enable_fps_modulation = enable_fps_modulation

        dim = head_dim
        dim_h = (dim // 6) * 2
        dim_w = dim_h
        dim_t = dim - 2 * dim_h
        assert dim == dim_h + dim_w + dim_t and dim_h >= 2 and dim_t >= 2, (
            f"Invalid head_dim={dim} for 3D RoPE split ({dim_h}, {dim_w}, {dim_t})"
        )

        self.register_buffer(
            "dim_spatial_range",
            torch.arange(0, dim_h, 2)[: (dim_h // 2)].float() / dim_h,
            persistent=True,
        )
        self.register_buffer(
            "dim_temporal_range",
            torch.arange(0, dim_t, 2)[: (dim_t // 2)].float() / dim_t,
            persistent=True,
        )
        self._dim_h = dim_h
        self._dim_t = dim_t

        self.h_ntk_factor = float(h_extrapolation_ratio) ** (dim_h / max(dim_h - 2, 2))
        self.w_ntk_factor = float(w_extrapolation_ratio) ** (dim_w / max(dim_w - 2, 2))
        self.t_ntk_factor = float(t_extrapolation_ratio) ** (dim_t / max(dim_t - 2, 2))

    def reset_parameters(self) -> None:
        device = self.dim_spatial_range.device
        self.seq = torch.arange(max(self.max_h, self.max_w, self.max_t), dtype=torch.float32, device=device)
        self.dim_spatial_range = (
            torch.arange(0, self._dim_h, 2, device=device)[: (self._dim_h // 2)].float() / self._dim_h
        )
        self.dim_temporal_range = (
            torch.arange(0, self._dim_t, 2, device=device)[: (self._dim_t // 2)].float() / self._dim_t
        )

    def _get_seq(self, length: int, device: torch.device) -> torch.Tensor:
        if length <= self.seq.shape[0]:
            return self.seq[:length].to(device=device, dtype=torch.float32)
        return torch.arange(length, device=device, dtype=torch.float32)

    def generate_embeddings(
        self,
        B_T_H_W_C: Tuple[int, int, int, int, int],
        fps: Optional[torch.Tensor] = None,
        h_ntk_factor: Optional[float] = None,
        w_ntk_factor: Optional[float] = None,
        t_ntk_factor: Optional[float] = None,
        t_offset: int = 0,
    ) -> torch.Tensor:
        """Generate `[T*H*W, 1, 1, head_dim]` FP32 RoPE frequencies."""
        h_ntk = self.h_ntk_factor if h_ntk_factor is None else h_ntk_factor
        w_ntk = self.w_ntk_factor if w_ntk_factor is None else w_ntk_factor
        t_ntk = self.t_ntk_factor if t_ntk_factor is None else t_ntk_factor

        device = self.dim_spatial_range.device
        h_theta = 10000.0 * h_ntk
        w_theta = 10000.0 * w_ntk
        t_theta = 10000.0 * t_ntk

        h_spatial_freqs = 1.0 / (h_theta ** self.dim_spatial_range.float())
        w_spatial_freqs = 1.0 / (w_theta ** self.dim_spatial_range.float())
        temporal_freqs = 1.0 / (t_theta ** self.dim_temporal_range.float())

        _, T, H, W, _ = B_T_H_W_C
        seq_h = self._get_seq(H, device)
        seq_w = self._get_seq(W, device)
        seq_t = self._get_seq(t_offset + T, device)[t_offset : t_offset + T]

        half_emb_h = torch.outer(seq_h, h_spatial_freqs)
        half_emb_w = torch.outer(seq_w, w_spatial_freqs)

        if self.enable_fps_modulation and fps is not None:
            scale_t = float(self.base_fps) / float(fps.flatten()[0].item())
            half_emb_t = torch.outer(seq_t * scale_t, temporal_freqs)
        else:
            half_emb_t = torch.outer(seq_t, temporal_freqs)

        em_T_H_W_D = torch.cat(
            [
                repeat(half_emb_t, "t d -> t h w d", h=H, w=W),
                repeat(half_emb_h, "h d -> t h w d", t=T, w=W),
                repeat(half_emb_w, "w d -> t h w d", t=T, h=H),
            ]
            * 2,
            dim=-1,
        )
        return rearrange(em_T_H_W_D, "t h w d -> (t h w) 1 1 d").float()

    def generate_embeddings_from_seq_pos(self, seq_pos: "VideoSeqPos") -> torch.Tensor:
        """Generate `[L, 1, 1, head_dim]` RoPE frequencies for arbitrary global VideoSeqPos coordinates."""
        device = self.dim_spatial_range.device
        h_theta = 10000.0 * self.h_ntk_factor
        w_theta = 10000.0 * self.w_ntk_factor
        t_theta = 10000.0 * self.t_ntk_factor

        h_freqs = 1.0 / (h_theta ** self.dim_spatial_range.float())
        w_freqs = 1.0 / (w_theta ** self.dim_spatial_range.float())
        t_freqs = 1.0 / (t_theta ** self.dim_temporal_range.float())

        pos_t = seq_pos.pos_t.to(device=device, dtype=torch.float32)
        pos_h = seq_pos.pos_h.to(device=device, dtype=torch.float32)
        pos_w = seq_pos.pos_w.to(device=device, dtype=torch.float32)

        emb_t = torch.outer(pos_t, t_freqs)
        emb_h = torch.outer(pos_h, h_freqs)
        emb_w = torch.outer(pos_w, w_freqs)
        em = torch.cat([emb_t, emb_h, emb_w] * 2, dim=-1)
        return em[:, None, None, :].float()

    def forward(
        self, x_B_T_H_W_C: torch.Tensor, fps: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.generate_embeddings(tuple(x_B_T_H_W_C.shape), fps=fps)


class MultiCameraVideoRopePosition3DEmb(VideoRopePosition3DEmb):
    """Multi-camera 3D RoPE sharing aligned `(t, h, w)` coordinates across views.

    Supports both standard Cosmos-Predict2.5 `(V*T, H, W)` layout and GR00T 2's
    contiguous `[Z_hist(V, T_hist, H, W) | Z_fut(V, T_fut, H, W)]` layout with strictly
    monotonic temporal indices (`t = 0..T_hist-1` for history, `t = T_hist..T_hist+T_fut-1`
    for future).
    """

    def __init__(self, *args: Any, n_cameras: int = 1, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.n_cameras = max(1, int(n_cameras))

    def generate_multicam_embeddings(
        self,
        num_cameras: int,
        t_hist: int,
        t_fut: int,
        h: int,
        w: int,
        fps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return `[(V*T_hist + V*T_fut)*H*W, 1, 1, head_dim]` aligned with `[Z_hist | Z_fut]`.

        History frames always receive `t = 0 .. T_hist - 1`; future frames always receive
        `t = T_hist .. T_hist + T_fut - 1` (zero temporal aliasing across the t_0 boundary!).
        """
        t_total = t_hist + t_fut
        if t_total <= 0 or h <= 0 or w <= 0:
            return torch.empty((0, 1, 1, self._dim_h * 2 + self._dim_t), device=self.dim_spatial_range.device)

        em_full = super().generate_embeddings((1, t_total, h, w, 1), fps=fps)
        em_thwd = rearrange(em_full, "(t h w) 1 1 d -> t h w d", t=t_total, h=h, w=w)

        parts: List[torch.Tensor] = []
        if t_hist > 0:
            em_hist = em_thwd[:t_hist]  # t in [0 .. T_hist - 1]
            em_hist_v = repeat(em_hist, "t h w d -> (v t h w) 1 1 d", v=num_cameras)
            parts.append(em_hist_v)
        if t_fut > 0:
            em_fut = em_thwd[t_hist : t_hist + t_fut]  # t in [T_hist .. T_hist + T_fut - 1]
            em_fut_v = repeat(em_fut, "t h w d -> (v t h w) 1 1 d", v=num_cameras)
            parts.append(em_fut_v)
        return torch.cat(parts, dim=0)


class Timesteps(nn.Module):
    """Exact Cosmos-Predict2.5 sinusoidal timestep embedder (`[cos, sin]` order)."""

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.num_channels = num_channels

    def forward(self, timesteps_B_T: torch.Tensor) -> torch.Tensor:
        if timesteps_B_T.ndim == 1:
            timesteps_B_T = timesteps_B_T.unsqueeze(1)
        assert timesteps_B_T.ndim == 2, f"Expected 2D input, got {timesteps_B_T.ndim}D"
        in_dtype = timesteps_B_T.dtype
        timesteps = timesteps_B_T.flatten().float()
        half_dim = self.num_channels // 2
        exponent = -math.log(10000.0) * torch.arange(
            half_dim, dtype=torch.float32, device=timesteps.device
        )
        exponent = exponent / float(max(half_dim, 1))
        emb = timesteps[:, None] * torch.exp(exponent)[None, :]
        emb = torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)
        if self.num_channels % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return rearrange(
            emb.to(dtype=in_dtype),
            "(b t) d -> b t d",
            b=timesteps_B_T.shape[0],
            t=timesteps_B_T.shape[1],
        )


class TimestepEmbedding(nn.Module):
    """Exact Cosmos-Predict2.5 TimestepEmbedding with `use_adaln_lora=True` shared base modulation."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        use_adaln_lora: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = in_features
        self.out_dim = out_features
        self.use_adaln_lora = use_adaln_lora
        self.linear_1 = nn.Linear(in_features, out_features, bias=not use_adaln_lora)
        self.activation = nn.SiLU()
        self.linear_2 = nn.Linear(
            out_features, 3 * out_features if use_adaln_lora else out_features, bias=False
        )
        self.init_weights()

    def init_weights(self) -> None:
        std = 1.0 / math.sqrt(self.in_dim)
        nn.init.trunc_normal_(self.linear_1.weight, std=std, a=-3 * std, b=3 * std)
        std = 1.0 / math.sqrt(self.out_dim)
        nn.init.trunc_normal_(self.linear_2.weight, std=std, a=-3 * std, b=3 * std)

    def forward(
        self, sample: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        emb = self.linear_2(self.activation(self.linear_1(sample)))
        if self.use_adaln_lora:
            return sample, emb
        return emb, None


class PatchEmbed(nn.Module):
    """Exact Cosmos-Predict2.5 `x_embedder` (`(c r m n)` channel-first patch flatten, `bias=False`)."""

    def __init__(
        self,
        spatial_patch_size: int = 2,
        temporal_patch_size: int = 1,
        in_channels: int = 18,
        out_channels: int = 2048,
    ) -> None:
        super().__init__()
        self.spatial_patch_size = spatial_patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dim = in_channels * spatial_patch_size * spatial_patch_size * temporal_patch_size
        self.proj = nn.Sequential(
            Rearrange(
                "b c (t r) (h m) (w n) -> b t h w (c r m n)",
                r=temporal_patch_size,
                m=spatial_patch_size,
                n=spatial_patch_size,
            ),
            nn.Linear(self.dim, out_channels, bias=False),
        )
        self.init_weights()

    def init_weights(self) -> None:
        std = 1.0 / math.sqrt(self.dim)
        nn.init.trunc_normal_(self.proj[1].weight, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 5, f"PatchEmbed expects 5D [B, C, T, H, W], got {tuple(x.shape)}"
        _, _, T, H, W = x.shape
        assert H % self.spatial_patch_size == 0 and W % self.spatial_patch_size == 0, (
            f"H, W {(H, W)} must be divisible by spatial_patch_size {self.spatial_patch_size}"
        )
        assert T % self.temporal_patch_size == 0, (
            f"T={T} must be divisible by temporal_patch_size {self.temporal_patch_size}"
        )
        return self.proj(x)


class FinalLayer(nn.Module):
    """Exact Cosmos-Predict2.5 `FinalLayer` with AdaLN-LoRA and `(p1 p2 t C)` unpatchify."""

    def __init__(
        self,
        hidden_size: int,
        spatial_patch_size: int,
        temporal_patch_size: int,
        out_channels: int,
        use_adaln_lora: bool = True,
        adaln_lora_dim: int = 256,
        use_wan_fp32_strategy: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.spatial_patch_size = spatial_patch_size
        self.temporal_patch_size = temporal_patch_size
        self.out_channels = out_channels
        self.use_adaln_lora = use_adaln_lora
        self.adaln_lora_dim = adaln_lora_dim
        self.use_wan_fp32_strategy = use_wan_fp32_strategy

        self.layer_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(
            hidden_size,
            spatial_patch_size * spatial_patch_size * temporal_patch_size * out_channels,
            bias=False,
        )
        if use_adaln_lora:
            self.adaln_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, adaln_lora_dim, bias=False),
                nn.Linear(adaln_lora_dim, 2 * hidden_size, bias=False),
            )
        else:
            self.adaln_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 2 * hidden_size, bias=False),
            )
        self.init_weights()

    def init_weights(self) -> None:
        std = 1.0 / math.sqrt(self.hidden_size)
        nn.init.trunc_normal_(self.linear.weight, std=std, a=-3 * std, b=3 * std)
        if self.use_adaln_lora:
            nn.init.trunc_normal_(self.adaln_modulation[1].weight, std=std, a=-3 * std, b=3 * std)
            nn.init.zeros_(self.adaln_modulation[2].weight)
        else:
            nn.init.zeros_(self.adaln_modulation[1].weight)
        self.layer_norm.reset_parameters()

    def compute_shift_scale(
        self,
        emb_B_G_D: torch.Tensor,
        adaln_lora_B_G_3D: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        use_fp32 = self.use_wan_fp32_strategy and emb_B_G_D.is_cuda
        with amp.autocast("cuda", enabled=use_fp32, dtype=torch.float32):
            if self.use_adaln_lora:
                assert adaln_lora_B_G_3D is not None
                mod = self.adaln_modulation(emb_B_G_D) + adaln_lora_B_G_3D[..., : 2 * self.hidden_size]
            else:
                mod = self.adaln_modulation(emb_B_G_D)
            shift, scale = mod.chunk(2, dim=-1)
        return shift, scale

    def norm_and_modulate(
        self,
        x: torch.Tensor,
        emb_B_G_D: torch.Tensor,
        adaln_lora_B_G_3D: Optional[torch.Tensor] = None,
        group_spans: Optional[Sequence[Tuple[int, int, int]]] = None,
    ) -> torch.Tensor:
        """Apply FinalLayer LayerNorm + broadcasted modality AdaLN (for unified or action-only sequences)."""
        shift, scale = self.compute_shift_scale(emb_B_G_D, adaln_lora_B_G_3D)
        return _apply_grouped_modulate(x, self.layer_norm, shift, scale, group_spans)

    def forward(
        self,
        x_B_T_H_W_D: torch.Tensor,
        emb_B_T_D: torch.Tensor,
        adaln_lora_B_T_3D: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Standard Cosmos-Predict2.5 5D forward pass returning `[B, T, H, W, p1*p2*t*C]`."""
        shift, scale = self.compute_shift_scale(emb_B_T_D, adaln_lora_B_T_3D)
        shift_5d = rearrange(shift, "b t d -> b t 1 1 d").type_as(x_B_T_H_W_D)
        scale_5d = rearrange(scale, "b t d -> b t 1 1 d").type_as(x_B_T_H_W_D)
        x_mod = self.layer_norm(x_B_T_H_W_D) * (1.0 + scale_5d) + shift_5d
        return self.linear(x_mod)
