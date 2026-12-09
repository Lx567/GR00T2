# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Wan 2.1 & Wan 2.2 Causal 3D Video VAE architecture portions adapted from:
# Copyright 2024-2025 The Alibaba Wan Team Authors & NVIDIA Cosmos-Predict2.5.
# Pure-PyTorch port with zero megatron / transformer_engine / hydra dependencies.

"""Optional NVIDIA Cosmos-Tokenizer Adapter (Continuous CV / Discrete DV)."""

from __future__ import annotations

import importlib
import os
import sys
from typing import Any, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from groot2.models.vae.common import VAEStreamingCache

# =============================================================================
# Optional NVIDIA Cosmos-Tokenizer Adapter (Continuous CV / Discrete DV)
# =============================================================================


class CosmosTokenizerAdapter(nn.Module):
    """Optional adapter wrapping NVIDIA `Cosmos-Tokenizer` continuous (CV) or discrete (DV) video tokenizers.

    Supports either:
    1. Pre-instantiated `CausalVideoTokenizer` / custom `encoder` + `decoder` modules,
    2. TorchScript `.jit` encoder/decoder files (`checkpoint_enc`, `checkpoint_dec`), or
    3. Lazy import of `cosmos_tokenizer.video_lib.CausalVideoTokenizer` (optionally from
       `Cosmos-Predict-Resources/Cosmos-Tokenizer`).
    """

    def __init__(
        self,
        mode: str = "continuous",
        z_dim: int = 16,
        temporal_compression: int = 4,
        spatial_compression: int = 8,
        tokenizer: Optional[nn.Module] = None,
        checkpoint: Optional[str] = None,
        checkpoint_enc: Optional[str] = None,
        checkpoint_dec: Optional[str] = None,
        tokenizer_config: Optional[Dict[str, Any]] = None,
        cosmos_repo_path: Optional[str] = None,
        device: str = "cpu",
        dtype: str = "float32",
    ) -> None:
        super().__init__()
        if mode not in ("continuous", "discrete"):
            raise ValueError(f"CosmosTokenizerAdapter mode must be 'continuous' or 'discrete', got {mode}")
        self.mode = mode
        self.z_dim = z_dim
        self._temporal_compression = temporal_compression
        self._spatial_compression = spatial_compression
        self.temporal_window = temporal_compression

        self.tokenizer: Optional[nn.Module] = None
        self.enc_model: Optional[nn.Module] = None
        self.dec_model: Optional[nn.Module] = None

        if tokenizer is not None:
            self.tokenizer = tokenizer
        elif (
            checkpoint_enc is not None
            and checkpoint_dec is not None
            and checkpoint_enc.endswith(".jit")
            and checkpoint_dec.endswith(".jit")
        ):
            target_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
            self.enc_model = torch.jit.load(checkpoint_enc, map_location=device).to(target_dtype)
            self.dec_model = torch.jit.load(checkpoint_dec, map_location=device).to(target_dtype)
        elif checkpoint is not None or checkpoint_enc is not None or checkpoint_dec is not None:
            if cosmos_repo_path and os.path.isdir(cosmos_repo_path) and cosmos_repo_path not in sys.path:
                sys.path.insert(0, cosmos_repo_path)
            try:
                video_lib = importlib.import_module("cosmos_tokenizer.video_lib")
            except ImportError as exc:
                raise ImportError(
                    "cosmos_tokenizer package is not installed. Pass `cosmos_repo_path` pointing to "
                    "`Cosmos-Predict-Resources/Cosmos-Tokenizer` or pass TorchScript `.jit` checkpoints."
                ) from exc
            self.tokenizer = video_lib.CausalVideoTokenizer(
                checkpoint=checkpoint,
                checkpoint_enc=checkpoint_enc,
                checkpoint_dec=checkpoint_dec,
                tokenizer_config=tokenizer_config,
                device=device,
                dtype=dtype,
            )

    @property
    def spatial_compression_factor(self) -> int:
        return self._spatial_compression

    @property
    def temporal_compression_factor(self) -> int:
        return self._temporal_compression

    def clear_cache(self) -> None:
        return None

    def init_encoder_cache(self) -> VAEStreamingCache:
        return VAEStreamingCache(feat_map=[], step=0, mode="encode")

    def init_decoder_cache(self) -> VAEStreamingCache:
        return VAEStreamingCache(feat_map=[], step=0, mode="decode")

    def encode(
        self,
        x: torch.Tensor,
        scale: Optional[Sequence[Union[torch.Tensor, float]]] = None,
        clear_encoder_cache: bool = True,
        pad_temporal: bool = True,
    ) -> torch.Tensor:
        """Encode `[B, 3, T, H, W]` -> `[B, C_lat, T_lat, H_lat, W_lat]` (or discrete indices/codes)."""
        del scale, clear_encoder_cache, pad_temporal
        if self.tokenizer is not None:
            out = self.tokenizer.encode(x)
        elif self.enc_model is not None:
            out = self.enc_model(x)
        else:
            raise RuntimeError(
                "CosmosTokenizerAdapter is not initialized with a tokenizer or checkpoint. "
                "Provide `tokenizer`, `checkpoint`, or `checkpoint_enc`/`checkpoint_dec`."
            )
        if isinstance(out, tuple):
            # CV returns (latent,); DV returns (indices, discrete_code)
            return out[0] if self.mode == "continuous" else out[-1]
        return out

    def decode(
        self,
        z: torch.Tensor,
        scale: Optional[Sequence[Union[torch.Tensor, float]]] = None,
        clear_decoder_cache: bool = True,
    ) -> torch.Tensor:
        """Decode latent tensor/indices back to `[B, 3, T_pix, H, W]` in `[-1, 1]`."""
        del scale, clear_decoder_cache
        if self.tokenizer is not None:
            return self.tokenizer.decode(z)
        if self.dec_model is not None:
            return self.dec_model(z)
        raise RuntimeError(
            "CosmosTokenizerAdapter is not initialized with a tokenizer or checkpoint. "
            "Provide `tokenizer`, `checkpoint`, or `checkpoint_enc`/`checkpoint_dec`."
        )

    def encode_streaming_step(
        self,
        x: torch.Tensor,
        feat_cache: Optional[Union[VAEStreamingCache, List[Optional[Any]]]] = None,
        scale: Optional[Sequence[Union[torch.Tensor, float]]] = None,
        pad_temporal: bool = True,
    ) -> Tuple[torch.Tensor, VAEStreamingCache]:
        cache = feat_cache if isinstance(feat_cache, VAEStreamingCache) else self.init_encoder_cache()
        out = self.encode(x, scale=scale, pad_temporal=pad_temporal)
        cache.step += 1
        return out, cache

    def decode_streaming_step(
        self,
        z: torch.Tensor,
        feat_cache: Optional[Union[VAEStreamingCache, List[Optional[Any]]]] = None,
        scale: Optional[Sequence[Union[torch.Tensor, float]]] = None,
    ) -> Tuple[torch.Tensor, VAEStreamingCache]:
        cache = feat_cache if isinstance(feat_cache, VAEStreamingCache) else self.init_decoder_cache()
        out = self.decode(z, scale=scale)
        cache.step += 1
        return out, cache
