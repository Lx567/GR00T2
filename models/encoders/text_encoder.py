"""Cosmos-Reason1 (Qwen2.5-VL) Text Encoder & Deterministic Offline Fallback."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import re
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from groot2.configs.model_config import GR00T2Config

COSMOS_REASON1_SYSTEM_PROMPT = (
    "You are a helpful assistant who will provide prompts to an image generator."
)


class CosmosReason1TextEncoder(nn.Module):
    """Frozen Cosmos-Reason1 (Qwen2.5-VL) VLM Text Encoder with bounded CPU LRU cache.

    Dual-mode design:
    1. **Real HuggingFace Mode** (`config.hf_text_model_name` is set, e.g. `"nvidia/Cosmos-Reason1-7B"`
       or a local Qwen2.5-VL checkpoint):
       Loads `Qwen2_5_VLForConditionalGeneration` / `AutoModel` + `AutoProcessor` / `AutoTokenizer`
       via `transformers`, formats instructions with the exact Cosmos-Predict2.5 system prompt,
       pads/truncates to `max_text_len` (512 for 2B), extracts `hidden_states[1:]` (all 28 layers),
       applies per-token `mean_normalize`, and concatenates (`FULL_CONCAT` -> `[B, L, 100352]`)
       while returning a real boolean `text_attention_mask` (`True` = valid token, `False` = PAD).
    2. **Offline Deterministic Mode** (`config.hf_text_model_name is None`):
       Uses a deterministic subword/byte-level tokenizer + frozen lightweight TransformerEncoder
       with `src_key_padding_mask` so PAD tokens never pollute representations, outputting
       `[B, L, text_dim]` along with the exact boolean `text_attention_mask`.
    """

    PAD_ID: int = 0
    BOS_ID: int = 1
    EOS_ID: int = 2
    _TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")

    def __init__(
        self,
        config: GR00T2Config,
        max_cache_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = config.hidden_dim
        self.text_dim = config.text_dim
        self.max_text_len = config.max_text_len
        self.vocab_size = config.vocab_size
        self.enable_cache = config.enable_instruction_cache
        self.max_cache_size = int(
            max_cache_size
            if max_cache_size is not None
            else getattr(config, "instruction_cache_max_size", 1024)
        )
        self.hf_model_name: Optional[str] = config.hf_text_model_name
        self.mode: str = "offline"
        self.output_dim: int = self.text_dim

        # Bounded LRU cache storing detached CPU (embedding, attention_mask) pairs
        self._instruction_cache: "OrderedDict[str, Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.last_attention_mask: Optional[torch.Tensor] = None

        # Optional HuggingFace model / processor handles
        self.hf_model: Optional[nn.Module] = None
        self.hf_processor = None
        self.hf_tokenizer = None

        if self.hf_model_name:
            self._init_hf_backend(self.hf_model_name)
        else:
            self._init_offline_backend(config)

        # Freeze the text encoder backbone per GR00T 2 spec
        self.freeze()

    def _init_hf_backend(self, model_name_or_path: str) -> None:
        """Load real Cosmos-Reason1 / Qwen2.5-VL text backbone via HuggingFace transformers."""
        from transformers import AutoModel, AutoProcessor, AutoTokenizer

        try:
            from transformers import Qwen2_5_VLForConditionalGeneration
        except ImportError:
            Qwen2_5_VLForConditionalGeneration = None

        try:
            self.hf_processor = AutoProcessor.from_pretrained(model_name_or_path)
            self.hf_tokenizer = getattr(self.hf_processor, "tokenizer", self.hf_processor)
        except Exception:
            self.hf_processor = None
            self.hf_tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

        model_loaded = None
        if Qwen2_5_VLForConditionalGeneration is not None:
            try:
                model_loaded = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_name_or_path,
                    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                )
            except Exception:
                model_loaded = None
        if model_loaded is None:
            model_loaded = AutoModel.from_pretrained(
                model_name_or_path,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            )

        self.hf_model = model_loaded
        self.hf_model.eval()
        self.mode = "hf_cosmos_reason1"

        # Determine exact FULL_CONCAT output dimension (28 * 3584 = 100352 for Cosmos-Reason1-7B)
        hf_cfg = getattr(self.hf_model, "config", None)
        text_cfg = getattr(hf_cfg, "text_config", hf_cfg)
        n_layers = getattr(text_cfg, "num_hidden_layers", 28)
        h_size = getattr(text_cfg, "hidden_size", 3584)
        self.output_dim = int(n_layers) * int(h_size)

    def _init_offline_backend(self, config: GR00T2Config) -> None:
        """Initialize deterministic offline Transformer text encoder."""
        self.mode = "offline"
        self.output_dim = self.text_dim
        self.token_embedding = nn.Embedding(
            self.vocab_size, self.text_dim, padding_idx=self.PAD_ID
        )
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.max_text_len, self.text_dim))
        nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)

        n_heads = min(config.text_encoder_heads, max(1, self.text_dim))
        while self.text_dim % n_heads != 0 and n_heads > 1:
            n_heads -= 1

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.text_dim,
            nhead=n_heads,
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

    def freeze(self) -> None:
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

    @staticmethod
    def mean_normalize(tensor: torch.Tensor) -> torch.Tensor:
        """Cosmos-Predict2.5 per-token, per-layer standardization (text_encoder.py:119-129)."""
        return (tensor - tensor.mean(dim=-1, keepdim=True)) / (
            tensor.std(dim=-1, keepdim=True) + 1e-8
        )

    @property
    def cache_size(self) -> int:
        return len(self._instruction_cache)

    def clear_cache(self) -> None:
        self._instruction_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0

    def _cache_get(
        self, cache_key: str, device: torch.device, dtype: torch.dtype
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if not self.enable_cache or cache_key not in self._instruction_cache:
            return None
        self._instruction_cache.move_to_end(cache_key)
        emb_cpu, mask_cpu = self._instruction_cache[cache_key]
        self.cache_hits += 1
        return emb_cpu.to(device=device, dtype=dtype), mask_cpu.to(device=device)

    def _cache_put(
        self, cache_key: str, emb: torch.Tensor, mask: torch.Tensor
    ) -> None:
        if not self.enable_cache or self.max_cache_size <= 0:
            return
        self._instruction_cache[cache_key] = (
            emb.detach().to(device="cpu"),
            mask.detach().to(device="cpu", dtype=torch.bool),
        )
        self._instruction_cache.move_to_end(cache_key)
        while len(self._instruction_cache) > self.max_cache_size:
            self._instruction_cache.popitem(last=False)

    def tokenize_text(
        self, text: str, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Deterministic subword/byte-level tokenizer returning (token_ids [1, L], attention_mask [1, L]).

        Splits words and punctuation cleanly, hashes subword chunks (<= 4 UTF-8 bytes per sub-piece)
        with SHA-256 into `[3, vocab_size - 1]` while reserving PAD=0, BOS=1, EOS=2.
        """
        ids: List[int] = [self.BOS_ID]
        max_content = max(self.max_text_len - 2, 0)
        pieces = self._TOKEN_PATTERN.findall(text.strip().lower())
        for piece in pieces:
            raw_bytes = piece.encode("utf-8")
            # Subword chunking of 4-byte pieces preserves morphological overlap deterministically
            for start in range(0, len(raw_bytes), 4):
                if len(ids) - 1 >= max_content:
                    break
                sub = raw_bytes[start : start + 4]
                digest = hashlib.sha256(sub).digest()
                tok_id = 3 + (int.from_bytes(digest[:4], "little") % (self.vocab_size - 3))
                ids.append(tok_id)
            if len(ids) - 1 >= max_content:
                break
        ids.append(self.EOS_ID)
        valid_len = min(len(ids), self.max_text_len)
        pad_len = self.max_text_len - valid_len
        if pad_len > 0:
            ids.extend([self.PAD_ID] * pad_len)

        token_ids = torch.tensor([ids[: self.max_text_len]], dtype=torch.long, device=device)
        attn_mask = torch.zeros((1, self.max_text_len), dtype=torch.bool, device=device)
        attn_mask[:, :valid_len] = True
        return token_ids, attn_mask

    @torch.no_grad()
    def _encode_hf_single(
        self, text: str, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode one prompt with real Cosmos-Reason1 / Qwen2.5-VL FULL_CONCAT."""
        assert self.hf_model is not None and self.hf_tokenizer is not None
        conversations = [
            {
                "role": "system",
                "content": [{"type": "text", "text": COSMOS_REASON1_SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": text}],
            },
        ]

        input_ids_list: List[int]
        if hasattr(self.hf_tokenizer, "apply_chat_template"):
            try:
                tok_out = self.hf_tokenizer.apply_chat_template(
                    conversations,
                    tokenize=True,
                    add_generation_prompt=False,
                    add_vision_id=False,
                )
                if isinstance(tok_out, dict):
                    raw_ids = tok_out["input_ids"]
                else:
                    raw_ids = tok_out
                if isinstance(raw_ids, torch.Tensor):
                    raw_ids = raw_ids.flatten().tolist()
                elif len(raw_ids) > 0 and isinstance(raw_ids[0], list):
                    raw_ids = raw_ids[0]
                input_ids_list = [int(i) for i in raw_ids]
            except Exception:
                prompt = f"{COSMOS_REASON1_SYSTEM_PROMPT}\n{text}"
                input_ids_list = list(self.hf_tokenizer.encode(prompt))
        else:
            prompt = f"{COSMOS_REASON1_SYSTEM_PROMPT}\n{text}"
            input_ids_list = list(self.hf_tokenizer.encode(prompt))

        pad_id = getattr(self.hf_tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.hf_tokenizer, "eos_token_id", 0) or 0

        valid_len = min(len(input_ids_list), self.max_text_len)
        if len(input_ids_list) < self.max_text_len:
            input_ids_list = input_ids_list + [int(pad_id)] * (self.max_text_len - len(input_ids_list))
        else:
            input_ids_list = input_ids_list[: self.max_text_len]

        model_device = next(self.hf_model.parameters()).device
        input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=model_device)
        attn_mask = torch.zeros((1, self.max_text_len), dtype=torch.bool, device=model_device)
        attn_mask[:, :valid_len] = True

        outputs = self.hf_model(
            input_ids=input_ids,
            attention_mask=attn_mask.long(),
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states
        # Exact Cosmos-Predict2.5 FULL_CONCAT over hidden_states[1:] (all transformer layers)
        normalized = [self.mean_normalize(h.float()) for h in hidden_states[1:]]
        full_emb = torch.cat(normalized, dim=-1)
        full_emb = full_emb * attn_mask.unsqueeze(-1).to(full_emb.dtype)
        return full_emb.to(device=device, dtype=dtype), attn_mask.to(device=device)

    @torch.no_grad()
    def _encode_offline_tokens(
        self,
        token_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = min(token_ids.shape[1], self.max_text_len)
        token_ids = token_ids[:, :seq_len]
        attn_mask = attn_mask[:, :seq_len]

        # Ensure at least one valid token per row to avoid NaN softmax in TransformerEncoder
        all_pad = ~attn_mask.any(dim=1)
        if all_pad.any():
            attn_mask = attn_mask.clone()
            attn_mask[all_pad, 0] = True

        x = self.token_embedding(token_ids) + self.pos_embedding[:, :seq_len, :]
        x = self.transformer(x, src_key_padding_mask=~attn_mask)
        x = self.final_norm(x)
        x = x * attn_mask.unsqueeze(-1).to(x.dtype)
        return x.to(dtype=dtype), attn_mask

    @torch.no_grad()
    def _encode_single_instruction(
        self, text: str, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cache_key = text.strip()
        cached = self._cache_get(cache_key, device=device, dtype=dtype)
        if cached is not None:
            return cached

        self.cache_misses += 1
        if self.mode == "hf_cosmos_reason1":
            h_text, attn_mask = self._encode_hf_single(cache_key, device=device, dtype=dtype)
        else:
            param_device = self.token_embedding.weight.device
            tok_ids, mask_local = self.tokenize_text(cache_key, device=param_device)
            h_text_local, mask_local = self._encode_offline_tokens(
                tok_ids, mask_local, dtype=dtype
            )
            h_text = h_text_local.to(device=device, dtype=dtype)
            attn_mask = mask_local.to(device=device)

        self._cache_put(cache_key, h_text, attn_mask)
        return h_text, attn_mask

    @torch.no_grad()
    def encode_with_mask(
        self,
        instructions: Union[str, Sequence[str], torch.Tensor],
        batch_size: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode instructions and return `(h_text [B, L, D_text], text_attention_mask [B, L] bool)`."""
        try:
            param = next(self.parameters())
            default_dev, default_dtype = param.device, param.dtype
        except StopIteration:
            default_dev, default_dtype = torch.device("cpu"), torch.float32

        target_device = device or default_dev
        target_dtype = dtype or default_dtype

        if isinstance(instructions, torch.Tensor):
            if instructions.dim() == 3:
                emb = instructions.detach().to(device=target_device, dtype=target_dtype)
                if attention_mask is not None:
                    mask = attention_mask.to(device=target_device, dtype=torch.bool)
                else:
                    mask = torch.ones(
                        (emb.shape[0], emb.shape[1]), dtype=torch.bool, device=target_device
                    )
                self.last_attention_mask = mask
                return emb, mask

            # 2D token IDs
            tok_ids = instructions.to(dtype=torch.long)
            if self.mode == "hf_cosmos_reason1" and self.hf_model is not None:
                model_dev = next(self.hf_model.parameters()).device
                tok_ids = tok_ids[:, : self.max_text_len].to(device=model_dev)
                pad_id = getattr(self.hf_tokenizer, "pad_token_id", 0) or 0
                if attention_mask is not None:
                    mask = attention_mask[:, : tok_ids.shape[1]].to(device=model_dev, dtype=torch.bool)
                else:
                    mask = tok_ids != pad_id
                outputs = self.hf_model(
                    input_ids=tok_ids,
                    attention_mask=mask.long(),
                    output_hidden_states=True,
                    return_dict=True,
                )
                normalized = [self.mean_normalize(h.float()) for h in outputs.hidden_states[1:]]
                emb = torch.cat(normalized, dim=-1) * mask.unsqueeze(-1).float()
                emb = emb.to(device=target_device, dtype=target_dtype)
                mask = mask.to(device=target_device)
            else:
                param_dev = self.token_embedding.weight.device
                tok_ids = tok_ids[:, : self.max_text_len].to(device=param_dev)
                if attention_mask is not None:
                    mask = attention_mask[:, : tok_ids.shape[1]].to(device=param_dev, dtype=torch.bool)
                else:
                    mask = tok_ids != self.PAD_ID
                emb, mask = self._encode_offline_tokens(tok_ids, mask, dtype=target_dtype)
                emb = emb.to(device=target_device, dtype=target_dtype)
                mask = mask.to(device=target_device)

            self.last_attention_mask = mask
            return emb, mask

        if isinstance(instructions, str):
            single_emb, single_mask = self._encode_single_instruction(
                instructions, target_device, target_dtype
            )
            b = batch_size or 1
            emb = single_emb.expand(b, -1, -1).contiguous()
            mask = single_mask.expand(b, -1).contiguous()
            self.last_attention_mask = mask
            return emb, mask

        embs: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []
        for inst in instructions:
            e, m = self._encode_single_instruction(str(inst), target_device, target_dtype)
            embs.append(e)
            masks.append(m)
        emb = torch.cat(embs, dim=0)
        mask = torch.cat(masks, dim=0)
        if batch_size is not None and emb.shape[0] == 1 and batch_size > 1:
            emb = emb.expand(batch_size, -1, -1).contiguous()
            mask = mask.expand(batch_size, -1).contiguous()
        self.last_attention_mask = mask
        return emb, mask

    def forward(
        self,
        instructions: Union[str, Sequence[str], torch.Tensor],
        batch_size: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        return_mask: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Encode natural language prompt(s).

        Returns `h_text` by default (backwards compatible), or `(h_text, text_attention_mask)`
        when `return_mask=True`. Always populates `self.last_attention_mask`.
        """
        emb, mask = self.encode_with_mask(
            instructions=instructions,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
            attention_mask=attention_mask,
        )
        if return_mask:
            return emb, mask
        return emb
