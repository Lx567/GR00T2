"""Unified Multimodal Sequence Layout Metadata and Assembler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn

@dataclass
class SequenceLayout:
    """Bookkeeping layout of token counts & 3D video grid metadata in unified sequence X."""

    n_hist_video: int
    n_future_video: int
    n_state: int
    n_action: int
    n_action_prefix: int = 0
    num_cameras: int = 1
    num_hist_latent_frames: int = 0
    num_fut_latent_frames: int = 0
    patch_grid_h: int = 0
    patch_grid_w: int = 0

    @property
    def n_video_total(self) -> int:
        return self.n_hist_video + self.n_future_video

    @property
    def n_video_and_state(self) -> int:
        """Video + State tokens cached together in K/V buffers (App. F.1.1)."""
        return self.n_hist_video + self.n_future_video + self.n_state

    @property
    def n_action_state_total(self) -> int:
        return self.n_state + self.n_action

    @property
    def n_total(self) -> int:
        return self.n_video_total + self.n_action_state_total


class UnifiedSequenceAssembler(nn.Module):
    """Concatenates [Z_hist | Z_future^(k) | E_state | E_action^(k)] into X in R^{B x N_total x D}."""

    def __init__(self) -> None:
        super().__init__()

    def assemble(
        self,
        z_hist_tokens: torch.Tensor,
        z_future_tokens: torch.Tensor,
        state_tokens: Optional[torch.Tensor] = None,
        action_tokens: Optional[torch.Tensor] = None,
        n_action_prefix: int = 0,
        num_cameras: int = 1,
        num_hist_latent_frames: int = 0,
        num_fut_latent_frames: int = 0,
        patch_grid_h: int = 0,
        patch_grid_w: int = 0,
    ) -> Tuple[torch.Tensor, SequenceLayout]:
        """Assemble multimodal tokens into a flat sequence X and return its SequenceLayout."""
        parts: List[torch.Tensor] = [z_hist_tokens, z_future_tokens]
        n_hist = z_hist_tokens.shape[1]
        n_fut = z_future_tokens.shape[1]
        n_state = 0
        n_action = 0

        if state_tokens is not None:
            if state_tokens.dim() == 2:
                state_tokens = state_tokens.unsqueeze(1)
            parts.append(state_tokens)
            n_state = state_tokens.shape[1]

        if action_tokens is not None:
            parts.append(action_tokens)
            n_action = action_tokens.shape[1]

        unified_x = torch.cat(parts, dim=1)
        layout = SequenceLayout(
            n_hist_video=n_hist,
            n_future_video=n_fut,
            n_state=n_state,
            n_action=n_action,
            n_action_prefix=n_action_prefix,
            num_cameras=num_cameras,
            num_hist_latent_frames=num_hist_latent_frames,
            num_fut_latent_frames=num_fut_latent_frames,
            patch_grid_h=patch_grid_h,
            patch_grid_w=patch_grid_w,
        )
        return unified_x, layout

    def forward(
        self,
        z_hist_tokens: torch.Tensor,
        z_future_tokens: torch.Tensor,
        state_tokens: Optional[torch.Tensor] = None,
        action_tokens: Optional[torch.Tensor] = None,
        **layout_kwargs,
    ) -> Tuple[torch.Tensor, SequenceLayout]:
        return self.assemble(
            z_hist_tokens=z_hist_tokens,
            z_future_tokens=z_future_tokens,
            state_tokens=state_tokens,
            action_tokens=action_tokens,
            **layout_kwargs,
        )

    @staticmethod
    def split_sequence(
        unified_x: torch.Tensor,
        layout: SequenceLayout,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Separate unified sequence X back into (z_hist, z_future, state_tokens, action_tokens)."""
        idx0 = layout.n_hist_video
        idx1 = idx0 + layout.n_future_video
        idx2 = idx1 + layout.n_state
        idx3 = idx2 + layout.n_action

        z_hist = unified_x[:, :idx0, :]
        z_future = unified_x[:, idx0:idx1, :]
        state_tok = unified_x[:, idx1:idx2, :] if layout.n_state > 0 else None
        action_tok = unified_x[:, idx2:idx3, :] if layout.n_action > 0 else None
        return z_hist, z_future, state_tok, action_tok
