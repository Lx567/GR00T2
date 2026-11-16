"""Language Encoder with Instruction Cache, Embodiment-Specific MLPs & Router, and Sequence Assembler."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from groot2.configs.model_config import (
    DEFAULT_EMBODIMENT_SPECS,
    EmbodimentSpec,
    EmbodimentTag,
    GR00T2Config,
)


class CosmosReason1TextEncoder(nn.Module):
    """Frozen Cosmos-Reason1 VLM Text Encoder with O(1) Cross-Step Instruction Embedding Cache.

    Produces dense language representations H_text in R^{B x L_text x D}.
    Across denoising steps k and consecutive robot control steps where the language goal string
    remains unchanged, returns cached embeddings directly without re-running the Transformer.
    """

    def __init__(self, config: GR00T2Config) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = config.hidden_dim
        self.text_dim = config.text_dim
        self.max_text_len = config.max_text_len
        self.vocab_size = config.vocab_size
        self.enable_cache = config.enable_instruction_cache

        self.token_embedding = nn.Embedding(self.vocab_size, self.text_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.max_text_len, self.text_dim))
        nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.text_dim,
            nhead=config.text_encoder_heads,
            dim_feedforward=self.text_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.text_encoder_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(self.text_dim, eps=config.layer_norm_eps)
        self.proj_to_dit = (
            nn.Linear(self.text_dim, self.hidden_dim)
            if self.text_dim != self.hidden_dim
            else nn.Identity()
        )

        # Instruction Embedding Cache: maps instruction string -> [1, L_text, D] tensor on CPU/device
        self._instruction_cache: Dict[str, torch.Tensor] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0

        # Freeze the text encoder backbone per GR00T 2 spec
        self.freeze()

    def freeze(self) -> None:
        for param in self.parameters():
            param.requires_grad = False

    @property
    def cache_size(self) -> int:
        return len(self._instruction_cache)

    def clear_cache(self) -> None:
        self._instruction_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0

    def tokenize_text(self, text: str, device: torch.device) -> torch.Tensor:
        """Deterministic subword/word hash tokenizer producing [1, max_text_len] token IDs."""
        words = text.strip().split()
        ids: List[int] = [1]  # BOS token = 1
        for word in words[: self.max_text_len - 2]:
            digest = hashlib.md5(word.lower().encode("utf-8")).digest()
            tok_id = 3 + (int.from_bytes(digest[:4], "little") % (self.vocab_size - 4))
            ids.append(tok_id)
        ids.append(2)  # EOS token = 2
        while len(ids) < self.max_text_len:
            ids.append(0)  # PAD token = 0
        return torch.tensor([ids[: self.max_text_len]], dtype=torch.long, device=device)

    def _encode_single_instruction(
        self, text: str, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        cache_key = text.strip()
        if self.enable_cache and cache_key in self._instruction_cache:
            self.cache_hits += 1
            cached = self._instruction_cache[cache_key]
            return cached.to(device=device, dtype=dtype)

        self.cache_misses += 1
        with torch.no_grad():
            token_ids = self.tokenize_text(cache_key, device=device)
            x = self.token_embedding(token_ids) + self.pos_embedding[:, : token_ids.shape[1], :]
            x = self.transformer(x)
            x = self.final_norm(x)
            h_text = self.proj_to_dit(x).to(dtype=dtype)

        if self.enable_cache:
            self._instruction_cache[cache_key] = h_text.detach()
        return h_text

    def forward(
        self,
        instructions: Union[str, Sequence[str], torch.Tensor],
        batch_size: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Encode natural language goal prompt(s) into H_text in R^{B x L_text x D}."""
        param = next(self.parameters())
        target_device = device or param.device
        target_dtype = dtype or param.dtype

        if isinstance(instructions, torch.Tensor):
            if instructions.dim() == 3:
                return self.proj_to_dit(instructions.to(device=target_device, dtype=target_dtype))
            with torch.no_grad():
                tok_ids = instructions.to(device=target_device, dtype=torch.long)
                seq_len = min(tok_ids.shape[1], self.max_text_len)
                tok_ids = tok_ids[:, :seq_len]
                x = self.token_embedding(tok_ids) + self.pos_embedding[:, :seq_len, :]
                x = self.transformer(x)
                x = self.final_norm(x)
                return self.proj_to_dit(x).to(dtype=target_dtype)

        if isinstance(instructions, str):
            single = self._encode_single_instruction(instructions, target_device, target_dtype)
            b = batch_size or 1
            return single.expand(b, -1, -1).contiguous()

        encoded_list = [
            self._encode_single_instruction(str(inst), target_device, target_dtype)
            for inst in instructions
        ]
        out = torch.cat(encoded_list, dim=0)
        if batch_size is not None and out.shape[0] == 1 and batch_size > 1:
            out = out.expand(batch_size, -1, -1).contiguous()
        return out


class StateEncoderMLP(nn.Module):
    """Embodiment-specific 3-layer MLP mapping proprioceptive state q_t to [B, 1, D].

    Architecture: Linear(D_state, D_mid) -> LayerNorm -> GELU -> Linear(D_mid, D_mid) -> GELU -> Linear(D_mid, D)
    """

    def __init__(self, state_dim: int, mid_dim: int, hidden_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.mid_dim = mid_dim
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(state_dim, mid_dim),
            nn.LayerNorm(mid_dim, eps=eps),
            nn.GELU(),
            nn.Linear(mid_dim, mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, hidden_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Map state [B, D_state] or [B, 1, D_state] -> [B, 1, D]."""
        if state.dim() == 2:
            state = state.unsqueeze(1)
        return self.net(state)


class ActionEncoderMLP(nn.Module):
    """Embodiment-specific 3-layer Action Encoder MLP + Action Temporal Positional Embedding.

    Architecture: Linear(D_action, D_mid) -> GELU -> Linear(D_mid, D_mid) -> GELU -> Linear(D_mid, D)
    Supports Noisy-Prefix Real-Time Chunking (RTC) where committed prefix actions a_committed
    are spliced/concatenated with noisy future actions a^(k).
    """

    def __init__(
        self,
        action_dim: int,
        mid_dim: int,
        hidden_dim: int,
        max_horizon: int = 128,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.mid_dim = mid_dim
        self.hidden_dim = hidden_dim
        self.max_horizon = max_horizon

        self.net = nn.Sequential(
            nn.Linear(action_dim, mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, hidden_dim),
        )
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, max_horizon, hidden_dim))
        nn.init.normal_(self.temporal_pos_embed, mean=0.0, std=0.02)

    def forward(
        self,
        noisy_actions: torch.Tensor,
        committed_prefix: Optional[torch.Tensor] = None,
        inject_rtc_noise: bool = False,
        rtc_noise_std: float = 0.1,
        concat_prefix: bool = False,
    ) -> torch.Tensor:
        """Project noisy action chunk (with optional RTC committed prefix) to [B, H, D]."""
        actions = noisy_actions
        if committed_prefix is not None:
            prefix = committed_prefix
            if inject_rtc_noise and rtc_noise_std > 0.0:
                prefix = prefix + rtc_noise_std * torch.randn_like(prefix)
            d = prefix.shape[1]
            if concat_prefix or d > actions.shape[1]:
                actions = torch.cat([prefix, actions], dim=1)
            else:
                actions = torch.cat([prefix, actions[:, d:, :]], dim=1)

        horizon = actions.shape[1]
        if horizon > self.max_horizon:
            raise ValueError(
                f"Action horizon {horizon} exceeds max_horizon {self.max_horizon}"
            )
        tokens = self.net(actions) + self.temporal_pos_embed[:, :horizon, :]
        return tokens


class ActionDecoderMLP(nn.Module):
    """Embodiment-specific 3-layer Action Decoder MLP mapping [B, H, D] -> [B, H, D_action].

    Architecture: Linear(D, D_mid) -> GELU -> Linear(D_mid, D_mid) -> GELU -> Linear(D_mid, D_action)
    """

    def __init__(self, hidden_dim: int, mid_dim: int, action_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mid_dim = mid_dim
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, action_dim),
        )

    def forward(self, action_tokens: torch.Tensor) -> torch.Tensor:
        return self.net(action_tokens)


class EmbodimentRouter(nn.Module):
    """Dynamic router holding StateEncoderMLP, ActionEncoderMLP, and ActionDecoderMLP per EmbodimentTag."""

    def __init__(self, config: GR00T2Config) -> None:
        super().__init__()
        self.config = config
        self.specs: Dict[str, EmbodimentSpec] = {}
        state_encoders: Dict[str, nn.Module] = {}
        action_encoders: Dict[str, nn.Module] = {}
        action_decoders: Dict[str, nn.Module] = {}

        specs_source = config.embodiment_specs or DEFAULT_EMBODIMENT_SPECS
        for tag, spec in specs_source.items():
            resolved_tag = EmbodimentTag.from_any(tag)
            key = resolved_tag.value
            self.specs[key] = spec
            max_h = max(config.max_action_horizon, spec.action_horizon * 2)
            state_encoders[key] = StateEncoderMLP(
                state_dim=spec.state_dim,
                mid_dim=config.mlp_mid_dim,
                hidden_dim=config.hidden_dim,
                eps=config.layer_norm_eps,
            )
            action_encoders[key] = ActionEncoderMLP(
                action_dim=spec.action_dim,
                mid_dim=config.mlp_mid_dim,
                hidden_dim=config.hidden_dim,
                max_horizon=max_h,
            )
            action_decoders[key] = ActionDecoderMLP(
                hidden_dim=config.hidden_dim,
                mid_dim=config.mlp_mid_dim,
                action_dim=spec.action_dim,
            )

        self.state_encoders = nn.ModuleDict(state_encoders)
        self.action_encoders = nn.ModuleDict(action_encoders)
        self.action_decoders = nn.ModuleDict(action_decoders)

    def _resolve_key(self, tag: Union[EmbodimentTag, str]) -> str:
        return EmbodimentTag.from_any(tag).value

    def get_spec(self, tag: Union[EmbodimentTag, str]) -> EmbodimentSpec:
        return self.specs[self._resolve_key(tag)]

    def encode_state(
        self, state: torch.Tensor, tag: Union[EmbodimentTag, str]
    ) -> torch.Tensor:
        key = self._resolve_key(tag)
        return self.state_encoders[key](state)

    def encode_action(
        self,
        noisy_actions: torch.Tensor,
        tag: Union[EmbodimentTag, str],
        committed_prefix: Optional[torch.Tensor] = None,
        inject_rtc_noise: bool = False,
        rtc_noise_std: Optional[float] = None,
        concat_prefix: bool = False,
    ) -> torch.Tensor:
        key = self._resolve_key(tag)
        std = self.config.rtc_noise_std if rtc_noise_std is None else rtc_noise_std
        return self.action_encoders[key](
            noisy_actions=noisy_actions,
            committed_prefix=committed_prefix,
            inject_rtc_noise=inject_rtc_noise,
            rtc_noise_std=std,
            concat_prefix=concat_prefix,
        )

    def decode_action(
        self, action_tokens: torch.Tensor, tag: Union[EmbodimentTag, str]
    ) -> torch.Tensor:
        key = self._resolve_key(tag)
        return self.action_decoders[key](action_tokens)


@dataclass(frozen=True)
class SequenceLayout:
    """Bookkeeping layout of token counts in the unified multi-modal sequence X."""

    n_hist_video: int
    n_future_video: int
    n_state: int
    n_action: int

    @property
    def n_video_total(self) -> int:
        return self.n_hist_video + self.n_future_video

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
        )
        return unified_x, layout

    def forward(
        self,
        z_hist_tokens: torch.Tensor,
        z_future_tokens: torch.Tensor,
        state_tokens: Optional[torch.Tensor] = None,
        action_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, SequenceLayout]:
        return self.assemble(
            z_hist_tokens=z_hist_tokens,
            z_future_tokens=z_future_tokens,
            state_tokens=state_tokens,
            action_tokens=action_tokens,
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
