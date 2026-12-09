"""Rank-32 LoRA Injection & Exact Weight Merging for GR00T 2 DiT (App. A.3 & Cosmos-Predict2.5)."""

from __future__ import annotations

import math
import re
from typing import Iterable, Optional, Tuple, Union

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Rank-32 LoRA Injection & Exact Weight Merging (App. A.3 & Cosmos-Predict2.5)
# ---------------------------------------------------------------------------


COSMOS_DEFAULT_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "output_proj",
    "layer1",
    "layer2",
)


class LoRALinear(nn.Module):
    """Low-Rank Adaptation (LoRA) wrapper for `nn.Linear` layers (GR00T 2 App. A.3).

    Computes `y = W_0 x + (alpha / r) * B (A x)` and supports exact in-place weight merging:
    `W_merged = W_0 + (alpha / r) * (B @ A)`.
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
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(max(rank, 1))
        self.merged: bool = False

        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def get_delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    def merge(self) -> nn.Linear:
        """Fold LoRA weights into `base_layer.weight` in-place and return the merged `nn.Linear`."""
        if not self.merged:
            with torch.no_grad():
                delta = self.get_delta_weight().to(
                    device=self.base_layer.weight.device, dtype=self.base_layer.weight.dtype
                )
                self.base_layer.weight.data.add_(delta)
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
    target_mode: Optional[str] = None,
    target_modules: Optional[Sequence[str]] = None,
) -> nn.Module:
    """Attach Rank-32 LoRA adapters to linear layers inside the DiT backbone (GR00T 2 App. A.3).

    Freezes ALL non-LoRA parameters (base DiT weights, VAE, Cosmos-Reason1 text encoder,
    camera view embeddings, and embodiment state/action MLPs). Resets `model.lora_merged = False`
    so re-application after a prior merge works cleanly.

    Args:
        model: `GR00T2WorldActionModel` or `GR00T2DiTBackbone`.
        rank: LoRA rank (default 32 per App. A.3).
        alpha: LoRA scaling alpha (default 32.0).
        dropout: Optional LoRA input dropout.
        target_mode: `"all_linear"` (GR00T 2 App. A.3: every linear layer in DiT) or
            `"cosmos_default"` (`q_proj, k_proj, v_proj, output_proj, layer1, layer2`).
        target_modules: Optional explicit list of module leaf names or suffixes to wrap.
    """
    cfg = getattr(model, "config", None)
    eff_mode = (
        target_mode
        or (getattr(cfg, "lora_target_mode", "all_linear") if cfg is not None else "all_linear")
    ).strip().lower()

    if target_modules is not None:
        allowed_names: Optional[Tuple[str, ...]] = tuple(target_modules)
    elif eff_mode == "cosmos_default":
        allowed_names = COSMOS_DEFAULT_LORA_TARGETS
    elif eff_mode == "all_linear":
        allowed_names = None
    else:
        raise ValueError(f"Unknown target_mode {eff_mode!r}. Use 'all_linear' or 'cosmos_default'.")

    # Freeze all parameters in the entire model first
    for param in model.parameters():
        param.requires_grad = False

    target_root = getattr(model, "dit", model)

    def _should_wrap(full_name: str, leaf_name: str) -> bool:
        if allowed_names is None:
            return True
        return leaf_name in allowed_names or any(full_name.endswith(t) for t in allowed_names)

    def _replace_linears(module: nn.Module, prefix: str = "") -> int:
        count = 0
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, LoRALinear):
                if child.merged:
                    # Re-wrap merged base linear with fresh LoRA parameters
                    fresh = LoRALinear(
                        base_layer=child.base_layer, rank=rank, alpha=alpha, dropout=dropout
                    )
                    setattr(module, name, fresh)
                else:
                    child.lora_A.requires_grad = True
                    child.lora_B.requires_grad = True
                count += 1
            elif isinstance(child, nn.Linear) and _should_wrap(full_name, name):
                lora_layer = LoRALinear(
                    base_layer=child, rank=rank, alpha=alpha, dropout=dropout
                )
                setattr(module, name, lora_layer)
                count += 1
            else:
                count += _replace_linears(child, prefix=full_name)
        return count

    num_replaced = _replace_linears(target_root)
    setattr(model, "lora_applied", True)
    setattr(model, "lora_merged", False)
    setattr(model, "num_lora_layers", num_replaced)
    return model


def merge_lora_weights(model: nn.Module, unwrap_linear: bool = True) -> nn.Module:
    """Merge all LoRALinear adapters in-place (`W_merged = W_0 + (alpha/r) B @ A`) and optionally unwrap."""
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
    if unwrap_linear:
        setattr(model, "lora_applied", False)
    return model
