"""Embodiment-Specific State/Action MLPs and Mixed-Batch Embodiment Router."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from groot2.configs.model_config import (
    DEFAULT_EMBODIMENT_SPECS,
    EmbodimentSpec,
    EmbodimentTag,
    GR00T2Config,
)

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

    Supports Noisy-Prefix Real-Time Chunking (RTC) with single-source noise control and
    explicit `prefix_mask` reporting so the DiT conditions committed prefix tokens at `tau=0`
    and the WAM masks them out of the flow-matching velocity loss.
    """

    def __init__(
        self,
        action_dim: int,
        mid_dim: int,
        hidden_dim: int,
        max_horizon: int = 128,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.mid_dim = mid_dim
        self.hidden_dim = hidden_dim
        self.max_horizon = max_horizon

        self.net = nn.Sequential(
            nn.Linear(action_dim, mid_dim),
            nn.LayerNorm(mid_dim, eps=eps),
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
        prefix_already_noised: bool = False,
        concat_prefix: bool = False,
        return_prefix_mask: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        """Project noisy action chunk (with optional RTC committed prefix) to [B, H, D].

        Single-source RTC noise rule:
            Noise is injected here ONLY when `inject_rtc_noise=True` AND `prefix_already_noised=False`
            AND `rtc_noise_std > 0`. If the caller already perturbed `committed_prefix` (e.g., via
            `NoisyPrefixRTCInjector`), pass `prefix_already_noised=True` (or `inject_rtc_noise=False`)
            so noise is never double-injected!
        """
        actions = noisy_actions
        prefix_mask: Optional[torch.Tensor] = None

        if committed_prefix is not None:
            prefix = committed_prefix.to(device=actions.device, dtype=actions.dtype)
            if inject_rtc_noise and (not prefix_already_noised) and rtc_noise_std > 0.0:
                prefix = prefix + float(rtc_noise_std) * torch.randn_like(prefix)
            d = prefix.shape[1]
            if concat_prefix or d > actions.shape[1]:
                actions = torch.cat([prefix, actions], dim=1)
            else:
                actions = torch.cat([prefix, actions[:, d:, :]], dim=1)

            bsz, total_h = actions.shape[0], actions.shape[1]
            prefix_mask = torch.zeros((bsz, total_h), dtype=torch.bool, device=actions.device)
            prefix_mask[:, :d] = True

        horizon = actions.shape[1]
        if horizon > self.max_horizon:
            raise ValueError(
                f"Action horizon {horizon} exceeds max_horizon {self.max_horizon}"
            )
        tokens = self.net(actions) + self.temporal_pos_embed[:, :horizon, :]
        if return_prefix_mask:
            return tokens, prefix_mask
        return tokens


class ActionDecoderMLP(nn.Module):
    """Embodiment-specific 3-layer Action Decoder MLP mapping [B, H, D] -> [B, H, D_action]."""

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
    """Dynamic router holding StateEncoderMLP, ActionEncoderMLP, and ActionDecoderMLP per EmbodimentTag.

    Supports both single-embodiment batches (`tag=EmbodimentTag.YAM`) and mixed-embodiment
    batches (`tag=[EmbodimentTag.YAM, EmbodimentTag.DEXTER, ...]`) of length `B`.
    """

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
            if key in self.specs:
                continue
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
                eps=config.layer_norm_eps,
            )
            action_decoders[key] = ActionDecoderMLP(
                hidden_dim=config.hidden_dim,
                mid_dim=config.mlp_mid_dim,
                action_dim=spec.action_dim,
            )

        self.state_encoders = nn.ModuleDict(state_encoders)
        self.action_encoders = nn.ModuleDict(action_encoders)
        self.action_decoders = nn.ModuleDict(action_decoders)

    @staticmethod
    def _is_batch_tag_sequence(
        tag: Union[EmbodimentTag, str, Sequence[Union[EmbodimentTag, str]]]
    ) -> bool:
        return isinstance(tag, (list, tuple)) and not isinstance(tag, (str, EmbodimentTag))

    def _resolve_key(self, tag: Union[EmbodimentTag, str]) -> str:
        return EmbodimentTag.from_any(tag).value

    def get_spec(self, tag: Union[EmbodimentTag, str]) -> EmbodimentSpec:
        return self.specs[self._resolve_key(tag)]

    def encode_state(
        self,
        state: Union[torch.Tensor, Sequence[torch.Tensor]],
        tag: Union[EmbodimentTag, str, Sequence[Union[EmbodimentTag, str]]],
    ) -> torch.Tensor:
        """Encode proprioceptive state(s) into `[B, 1, D]`, supporting mixed-embodiment batches."""
        if not self._is_batch_tag_sequence(tag):
            key = self._resolve_key(tag)  # type: ignore[arg-type]
            assert isinstance(state, torch.Tensor)
            return self.state_encoders[key](state)

        tags_list = [self._resolve_key(t) for t in tag]  # type: ignore[union-attr]
        bsz = len(tags_list)
        if len(set(tags_list)) == 1 and isinstance(state, torch.Tensor):
            spec = self.specs[tags_list[0]]
            s_in = state[..., : spec.state_dim] if state.shape[-1] > spec.state_dim else state
            return self.state_encoders[tags_list[0]](s_in)

        # Group indices by embodiment key for vectorized mixed-batch encoding
        groups: Dict[str, List[int]] = {}
        for i, key in enumerate(tags_list):
            groups.setdefault(key, []).append(i)

        ref = state[0] if isinstance(state, (list, tuple)) else state
        out = torch.empty(
            (bsz, 1, self.config.hidden_dim),
            device=ref.device,
            dtype=ref.dtype,
        )
        for key, idxs in groups.items():
            spec = self.specs[key]
            if isinstance(state, (list, tuple)):
                sub = torch.stack(
                    [
                        state[i].squeeze(0) if state[i].dim() == 2 else state[i]
                        for i in idxs
                    ],
                    dim=0,
                )
            else:
                sub = state[idxs, ..., : spec.state_dim]
            enc = self.state_encoders[key](sub)
            out[idxs] = enc.to(dtype=out.dtype)
        return out

    def encode_action(
        self,
        noisy_actions: Union[torch.Tensor, Sequence[torch.Tensor]],
        tag: Union[EmbodimentTag, str, Sequence[Union[EmbodimentTag, str]]],
        committed_prefix: Optional[Union[torch.Tensor, Sequence[Optional[torch.Tensor]]]] = None,
        inject_rtc_noise: bool = False,
        rtc_noise_std: Optional[float] = None,
        prefix_already_noised: bool = False,
        concat_prefix: bool = False,
        return_prefix_mask: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        """Encode noisy action chunk(s) into `[B, H, D]`, supporting mixed-embodiment batches."""
        std = self.config.rtc_noise_std if rtc_noise_std is None else float(rtc_noise_std)

        if not self._is_batch_tag_sequence(tag):
            key = self._resolve_key(tag)  # type: ignore[arg-type]
            assert isinstance(noisy_actions, torch.Tensor)
            pref = committed_prefix if isinstance(committed_prefix, torch.Tensor) else None
            return self.action_encoders[key](
                noisy_actions=noisy_actions,
                committed_prefix=pref,
                inject_rtc_noise=inject_rtc_noise,
                rtc_noise_std=std,
                prefix_already_noised=prefix_already_noised,
                concat_prefix=concat_prefix,
                return_prefix_mask=return_prefix_mask,
            )

        tags_list = [self._resolve_key(t) for t in tag]  # type: ignore[union-attr]
        bsz = len(tags_list)
        if len(set(tags_list)) == 1 and isinstance(noisy_actions, torch.Tensor):
            spec = self.specs[tags_list[0]]
            a_in = (
                noisy_actions[..., : spec.action_dim]
                if noisy_actions.shape[-1] > spec.action_dim
                else noisy_actions
            )
            p_in = None
            if isinstance(committed_prefix, torch.Tensor):
                p_in = (
                    committed_prefix[..., : spec.action_dim]
                    if committed_prefix.shape[-1] > spec.action_dim
                    else committed_prefix
                )
            return self.action_encoders[tags_list[0]](
                noisy_actions=a_in,
                committed_prefix=p_in,
                inject_rtc_noise=inject_rtc_noise,
                rtc_noise_std=std,
                prefix_already_noised=prefix_already_noised,
                concat_prefix=concat_prefix,
                return_prefix_mask=return_prefix_mask,
            )

        # Mixed-embodiment batch encoding
        groups: Dict[str, List[int]] = {}
        for i, key in enumerate(tags_list):
            groups.setdefault(key, []).append(i)

        ref = noisy_actions[0] if isinstance(noisy_actions, (list, tuple)) else noisy_actions
        horizon = ref.shape[-2] if ref.dim() >= 2 else ref.shape[0]
        if concat_prefix and isinstance(committed_prefix, torch.Tensor):
            horizon += committed_prefix.shape[1]

        out = torch.empty(
            (bsz, horizon, self.config.hidden_dim),
            device=ref.device,
            dtype=ref.dtype,
        )
        full_prefix_mask: Optional[torch.Tensor] = None

        for key, idxs in groups.items():
            spec = self.specs[key]
            if isinstance(noisy_actions, (list, tuple)):
                sub_a = torch.stack(
                    [
                        noisy_actions[i].squeeze(0) if noisy_actions[i].dim() == 3 else noisy_actions[i]
                        for i in idxs
                    ],
                    dim=0,
                )
            else:
                sub_a = noisy_actions[idxs, :, : spec.action_dim]

            sub_pref: Optional[torch.Tensor] = None
            if isinstance(committed_prefix, torch.Tensor):
                sub_pref = committed_prefix[idxs, :, : spec.action_dim]
            elif isinstance(committed_prefix, (list, tuple)):
                prefs = [committed_prefix[i] for i in idxs]
                if all(p is not None for p in prefs):
                    sub_pref = torch.stack(
                        [p.squeeze(0) if p.dim() == 3 else p for p in prefs],  # type: ignore[union-attr]
                        dim=0,
                    )

            enc, pm = self.action_encoders[key](
                noisy_actions=sub_a,
                committed_prefix=sub_pref,
                inject_rtc_noise=inject_rtc_noise,
                rtc_noise_std=std,
                prefix_already_noised=prefix_already_noised,
                concat_prefix=concat_prefix,
                return_prefix_mask=True,
            )
            out[idxs] = enc.to(dtype=out.dtype)
            if pm is not None:
                if full_prefix_mask is None:
                    full_prefix_mask = torch.zeros(
                        (bsz, horizon), dtype=torch.bool, device=ref.device
                    )
                full_prefix_mask[idxs] = pm

        if return_prefix_mask:
            return out, full_prefix_mask
        return out

    def decode_action(
        self,
        action_tokens: torch.Tensor,
        tag: Union[EmbodimentTag, str, Sequence[Union[EmbodimentTag, str]]],
        pad_mixed_output: bool = False,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """Decode action tokens `[B, H, D]` back to continuous actions.

        For homogeneous tags returns a single tensor `[B, H, D_action]`.
        For heterogeneous mixed-embodiment tags returns a list of `[H, D_action_i]` tensors
        (or a zero-padded `[B, H, max_D_action]` tensor when `pad_mixed_output=True`).
        """
        if not self._is_batch_tag_sequence(tag):
            key = self._resolve_key(tag)  # type: ignore[arg-type]
            return self.action_decoders[key](action_tokens)

        tags_list = [self._resolve_key(t) for t in tag]  # type: ignore[union-attr]
        if len(set(tags_list)) == 1:
            return self.action_decoders[tags_list[0]](action_tokens)

        bsz, horizon, _ = action_tokens.shape
        groups: Dict[str, List[int]] = {}
        for i, key in enumerate(tags_list):
            groups.setdefault(key, []).append(i)

        decoded_per_sample: List[Optional[torch.Tensor]] = [None] * bsz
        max_dim = 0
        for key, idxs in groups.items():
            dec = self.action_decoders[key](action_tokens[idxs])
            max_dim = max(max_dim, dec.shape[-1])
            for local_i, global_i in enumerate(idxs):
                decoded_per_sample[global_i] = dec[local_i]

        results = [t for t in decoded_per_sample if t is not None]
        if pad_mixed_output:
            padded = torch.zeros(
                (bsz, horizon, max_dim),
                device=action_tokens.device,
                dtype=action_tokens.dtype,
            )
            for i, t in enumerate(results):
                padded[i, :, : t.shape[-1]] = t
            return padded
        return results
