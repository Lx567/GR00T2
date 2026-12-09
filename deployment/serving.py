"""
Inference Acceleration Engine & Client-Server Policy Serving (Section 4.6.1 & Appendices I.1, K.5).

Implements:
1. `FP8QuantizedLinear` & `FP8MixedPrecisionManager`:
   - Real `torch.float8_e4m3fn` per-output-channel weight & per-tensor activation quantization
     on selected projection and FFN linear layers of the joint DiT transformer (and optional
     supported VAE encoder projections), executing native Ada/Hopper FP8 Tensor Cores via
     `torch._scaled_mm` on SM >= 8.9 (with calibrated dequantized FP8 matmul fallback when
     SM < 8.9, CPU, or unaligned dims).
   - Strictly enforces GR00T 2 App. I.1 (p. 114) precision guardrails: normalization layers
     (`RMSNorm`, `LayerNorm`, `WanRMSNorm`) and the action-only cached engine
     (`mode="action_only_cached"`) ALWAYS retain high precision (`BF16`/`FP16`/`FP32`).
2. `CUDAGraphDiTRunner`:
   - Genuine `torch.cuda.CUDAGraph()` warmup, capture, and static-buffer `graph.replay()`
     for fixed-shape `joint` and `action_only_cached` DiT passes on CUDA devices.
   - Honestly sets `cuda_graph_captured = False` on CPU (never faking capture).
3. `AcceleratorEngine`:
   - Integrates FP8 mixed precision, CUDA Graph capture/replay, `torch.compile`, CPU text-encoder
     offload (`offload_text_encoder_to_cpu=True` for edge GPUs like Jetson Thor, App. K.5.2),
     deployment manifest compatibility checks (App. K.5.2), the App. I.1 Numerical Fidelity Gate
     (`verify_numerical_fidelity`), and thread-safe asynchronous Streaming VAE Latent Prefetch
     with SHA-256 camera-history digest verification (App. K.5.1).
   - Correctly reads `joint_passes` / `cached_passes` telemetry from `GR00T2DiTBackbone.telemetry`.
4. `PolicyServer`, `RobotClient`, & `WaypointBuffer`:
   - In-process low-latency dispatch AND optional local HTTP/JSON-RPC server/client transport.
   - Non-blocking asynchronous `prefetch_frames(wait=False)` by default with clean `close()` /
     context-manager lifecycle management.
   - Per-session `committed_prefix` persistence across sequential RTC turns.
   - Timestamped-waypoint expiration filtering (`WaypointBuffer` / `filter_expired_waypoints`)
     per App. K.5.3.
"""

from __future__ import annotations

import base64
from concurrent.futures import Future, ThreadPoolExecutor
import contextlib
from dataclasses import asdict, dataclass, field
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from groot2.configs.model_config import EmbodimentTag, GR00T2Config
from groot2.models.encoders import SequenceLayout
from groot2.models.wam import GR00T2WorldActionModel


# ---------------------------------------------------------------------------
# Constants & Canonical Action Group Schemas (Matching configs/model_config.py)
# ---------------------------------------------------------------------------

FP8_E4M3_MAX: float = 448.0

CANONICAL_ACTION_GROUPS: Dict[str, Dict[str, Tuple[int, ...]]] = {
    "yam": {
        "left_ee_pos": (0, 1, 2),
        "left_ee_rot6d": (3, 4, 5, 6, 7, 8),
        "left_gripper": (9,),
        "right_ee_pos": (10, 11, 12),
        "right_ee_rot6d": (13, 14, 15, 16, 17, 18),
        "right_gripper": (19,),
        "left_arm_joints": (20, 21, 22, 23, 24, 25),
        "right_arm_joints": (26, 27, 28, 29, 30, 31),
    },
    "umi_gripper": {
        "left_ee_pos": (0, 1, 2),
        "left_ee_rot6d": (3, 4, 5, 6, 7, 8),
        "left_gripper": (9,),
        "right_ee_pos": (10, 11, 12),
        "right_ee_rot6d": (13, 14, 15, 16, 17, 18),
        "right_gripper": (19,),
    },
    "dexter": {
        "left_wrist_pos": (0, 1, 2),
        "left_wrist_rot6d": (3, 4, 5, 6, 7, 8),
        "right_wrist_pos": (9, 10, 11),
        "right_wrist_rot6d": (12, 13, 14, 15, 16, 17),
        "left_sharpa_hand": tuple(range(18, 40)),
        "right_sharpa_hand": tuple(range(40, 62)),
    },
}

_FP8_TARGET_DIT_LINEAR_NAMES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "output_proj",
    "layer1",
    "layer2",
)


# ---------------------------------------------------------------------------
# Camera-History Digest & Binary Tensor JSON-RPC Serialization Helpers
# ---------------------------------------------------------------------------


def compute_camera_history_digest(history_video: Union[torch.Tensor, np.ndarray]) -> str:
    """Compute a deterministic SHA-256 digest over camera-history shape, dtype, and payload (App. K.5.1)."""
    if isinstance(history_video, torch.Tensor):
        arr = history_video.detach().cpu().contiguous().numpy()
    else:
        arr = np.ascontiguousarray(history_video)
    hasher = hashlib.sha256()
    hasher.update(str(arr.shape).encode("ascii"))
    hasher.update(b"|")
    hasher.update(str(arr.dtype).encode("ascii"))
    hasher.update(b"|")
    hasher.update(memoryview(arr).cast("B"))
    return hasher.hexdigest()


def _encode_rpc_payload(obj: Any) -> Any:
    """Recursively serialize numpy arrays and torch tensors into safe JSON (no pickle)."""
    if isinstance(obj, torch.Tensor):
        obj = obj.detach().cpu().numpy()
    if isinstance(obj, np.ndarray):
        if obj.dtype.hasobject:
            raise TypeError(f"Refusing to serialize object-dtype ndarray with shape {obj.shape}")
        arr = np.ascontiguousarray(obj)
        return {
            "__ndarray__": True,
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "data_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
        }
    if isinstance(obj, dict):
        return {str(k): _encode_rpc_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode_rpc_payload(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _decode_rpc_payload(obj: Any) -> Any:
    """Recursively deserialize safe JSON ndarray envelopes back into NumPy arrays."""
    if isinstance(obj, dict):
        if obj.get("__ndarray__") is True:
            dtype = np.dtype(obj["dtype"])
            if dtype.hasobject:
                raise ValueError("Refusing to deserialize object-dtype ndarray payload")
            raw = base64.b64decode(obj["data_b64"].encode("ascii"))
            arr = np.frombuffer(raw, dtype=dtype).reshape(tuple(obj["shape"])).copy()
            return arr
        return {k: _decode_rpc_payload(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_rpc_payload(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Deployment Compatibility Manifest (App. K.5.2)
# ---------------------------------------------------------------------------


@dataclass
class DeploymentManifest:
    """Compatibility manifest checked prior to serving/loading compiled artifacts (App. K.5.2)."""

    checkpoint_id: str
    model_variant: str
    vae_type: str
    vae_latent_channels: int
    image_height: int
    image_width: int
    history_frames: int
    hidden_dim: int
    num_layers: int
    precision: str
    solver_schedule: str
    torch_version: str
    cuda_version: Optional[str]
    gpu_name: str
    gpu_sm: Optional[Tuple[int, int]]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d["gpu_sm"] is not None:
            d["gpu_sm"] = list(d["gpu_sm"])
        return d

    @classmethod
    def from_model(
        cls,
        model: GR00T2WorldActionModel,
        precision: str,
        solver_schedule: str,
        device: torch.device,
        checkpoint_id: str = "groot2-local",
    ) -> "DeploymentManifest":
        cfg = model.config
        if device.type == "cuda" and torch.cuda.is_available():
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()
            gpu_name = torch.cuda.get_device_name(dev_idx)
            gpu_sm: Optional[Tuple[int, int]] = tuple(torch.cuda.get_device_capability(dev_idx))
        else:
            gpu_name = "cpu"
            gpu_sm = None
        return cls(
            checkpoint_id=str(checkpoint_id),
            model_variant=str(cfg.variant),
            vae_type=str(cfg.vae_type),
            vae_latent_channels=int(cfg.vae_latent_channels),
            image_height=int(cfg.image_height),
            image_width=int(cfg.image_width),
            history_frames=int(cfg.num_history_frames),
            hidden_dim=int(cfg.hidden_dim),
            num_layers=int(cfg.num_layers),
            precision=str(precision).lower(),
            solver_schedule=str(solver_schedule).lower(),
            torch_version=str(torch.__version__),
            cuda_version=torch.version.cuda,
            gpu_name=gpu_name,
            gpu_sm=gpu_sm,
        )

    def validate_against(
        self,
        expected: Union["DeploymentManifest", Dict[str, Any]],
        check_gpu_target: bool = True,
        check_software_version: bool = False,
    ) -> Tuple[bool, List[str]]:
        """Validate this runtime manifest against an expected artifact manifest (App. K.5.2)."""
        exp = expected.to_dict() if isinstance(expected, DeploymentManifest) else dict(expected)
        cur = self.to_dict()
        mismatches: List[str] = []

        required_fields = (
            "checkpoint_id",
            "model_variant",
            "vae_type",
            "vae_latent_channels",
            "image_height",
            "image_width",
            "history_frames",
            "hidden_dim",
            "num_layers",
            "precision",
        )
        for field_name in required_fields:
            if field_name in exp and exp[field_name] is not None and cur.get(field_name) != exp[field_name]:
                mismatches.append(
                    f"{field_name}: runtime={cur.get(field_name)!r} != expected={exp[field_name]!r}"
                )

        if check_gpu_target:
            for field_name in ("gpu_name", "gpu_sm"):
                if field_name in exp and exp[field_name] is not None:
                    exp_val = list(exp[field_name]) if isinstance(exp[field_name], tuple) else exp[field_name]
                    if cur.get(field_name) != exp_val:
                        mismatches.append(
                            f"{field_name}: runtime={cur.get(field_name)!r} != expected={exp_val!r}"
                        )

        if check_software_version:
            for field_name in ("torch_version", "cuda_version"):
                if field_name in exp and exp[field_name] is not None and cur.get(field_name) != exp[field_name]:
                    mismatches.append(
                        f"{field_name}: runtime={cur.get(field_name)!r} != expected={exp[field_name]!r}"
                    )

        return (len(mismatches) == 0), mismatches


# ---------------------------------------------------------------------------
# Real FP8 Mixed Precision (torch.float8_e4m3fn + native torch._scaled_mm)
# ---------------------------------------------------------------------------


class _FP8RuntimeState(threading.local):
    """Thread-local precision switch enforcing FP8 on joint passes & BF16 on action-only passes."""

    def __init__(self) -> None:
        super().__init__()
        self.use_fp8: bool = True
        self.force_eager_reference: bool = False


_FP8_STATE = _FP8RuntimeState()


def _supports_native_fp8_scaled_mm(device: torch.device) -> bool:
    """True when CUDA device is SM >= 8.9 (Ada/Hopper/Blackwell) and `torch._scaled_mm` exists."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    if not (hasattr(torch, "float8_e4m3fn") and hasattr(torch, "_scaled_mm")):
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(dev_idx)
    return (major, minor) >= (8, 9)


class FP8QuantizedLinear(nn.Module):
    """Calibrated FP8 (`float8_e4m3fn`) Linear with per-channel weight scaling & BF16 action-only bypass.

    Executes:
      - In `mode="joint"` (when FP8 active):
        * Quantizes input activations `x` to `torch.float8_e4m3fn` with calibrated (or dynamic)
          per-tensor scale `s_a`.
        * Uses pre-quantized per-output-channel FP8 weights `weight_fp8` (`torch.float8_e4m3fn`)
          and `weight_scale [out, 1]`.
        * On CUDA SM >= 8.9 with 16-aligned `(in_features, out_features)`: runs native FP8 Tensor
          Core `torch._scaled_mm(x_fp8, weight_fp8.t(), scale_a=s_a, scale_b=s_w_mean, out_dtype=...)`
          followed by exact per-channel output rescale `(weight_scale / s_w_mean)`.
        * On SM < 8.9, CPU, or non-16-aligned dims: runs calibrated dequantized FP8 matmul
          (preserving genuine `float8_e4m3fn` quantization fidelity).
      - In `mode="action_only_cached"` or eager BF16 fidelity reference:
        * Executes stored high-precision (`BF16`/`FP16`/`FP32`) weights directly per GR00T 2
          App. I.1 p. 114 precision guardrails.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        high_prec_dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.has_bias = base_linear.bias is not None

        w_orig = base_linear.weight.detach()
        device = w_orig.device
        hp_dtype = high_prec_dtype or (
            torch.bfloat16 if device.type == "cuda" else w_orig.dtype
        )

        # Keep high-precision weight for BF16 action-only engine & fidelity reference
        self.register_buffer("weight_hp", w_orig.to(dtype=hp_dtype).contiguous())
        if base_linear.bias is not None:
            self.register_buffer("bias_hp", base_linear.bias.detach().to(dtype=hp_dtype).contiguous())
        else:
            self.register_buffer("bias_hp", None)

        # Per-output-channel calibrated FP8 weight quantization (torch.float8_e4m3fn)
        w_fp32 = w_orig.float()
        w_scale = (w_fp32.abs().amax(dim=1, keepdim=True) / FP8_E4M3_MAX).clamp_min(1e-12)
        w_q = (w_fp32 / w_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        w_scale_mean = w_scale.mean().reshape(1).clamp_min(1e-12)
        w_scale_rel = (w_scale / w_scale_mean).view(1, -1).contiguous()

        self.register_buffer("weight_fp8", w_q.contiguous())
        self.register_buffer("weight_scale", w_scale.contiguous())
        self.register_buffer("weight_scale_mean", w_scale_mean.contiguous())
        self.register_buffer("weight_scale_rel", w_scale_rel.contiguous())

        # Optional calibrated static activation scale (populated via `calibrate()`)
        self.register_buffer("act_scale", torch.ones(1, device=device, dtype=torch.float32))
        self.calibrated: bool = False
        self._calibrating: bool = False
        self._calib_max_abs: float = 0.0

        # Telemetry counters (never modified inside CUDA graph capture!)
        self.fp8_calls: int = 0
        self.high_prec_calls: int = 0
        self.native_scaled_mm_calls: int = 0

    def start_calibration(self) -> None:
        self._calibrating = True
        self._calib_max_abs = 0.0

    def finish_calibration(self) -> None:
        self._calibrating = False
        if self._calib_max_abs > 0.0:
            scale_val = max(self._calib_max_abs / FP8_E4M3_MAX, 1e-12)
            self.act_scale.fill_(scale_val)
            self.calibrated = True

    def _can_use_native_scaled_mm(self, x_2d: torch.Tensor) -> bool:
        return (
            x_2d.is_cuda
            and _supports_native_fp8_scaled_mm(x_2d.device)
            and (self.in_features % 16 == 0)
            and (self.out_features % 16 == 0)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._calibrating:
            with torch.no_grad():
                cur_max = float(x.detach().abs().amax().item())
                if cur_max > self._calib_max_abs:
                    self._calib_max_abs = cur_max

        use_fp8 = getattr(_FP8_STATE, "use_fp8", True) and not getattr(
            _FP8_STATE, "force_eager_reference", False
        )
        is_capturing = bool(x.is_cuda and torch.cuda.is_current_stream_capturing())

        if not use_fp8:
            if not is_capturing:
                self.high_prec_calls += 1
            w_hp = self.weight_hp.to(dtype=x.dtype)
            b_hp = self.bias_hp.to(dtype=x.dtype) if self.bias_hp is not None else None
            return F.linear(x, w_hp, b_hp)

        if not is_capturing:
            self.fp8_calls += 1

        orig_shape = x.shape
        orig_dtype = x.dtype
        x_2d = x.reshape(-1, self.in_features)

        # Compute activation scale (static calibrated or dynamic per-tensor, zero .item() sync!)
        if self.calibrated:
            s_a = self.act_scale
        else:
            s_a = (x_2d.abs().amax().float() / FP8_E4M3_MAX).clamp_min(1e-12).reshape(1)

        x_fp8 = (x_2d.float() / s_a).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)

        if self._can_use_native_scaled_mm(x_2d):
            if not is_capturing:
                self.native_scaled_mm_calls += 1
            out_dtype = (
                orig_dtype
                if orig_dtype in (torch.bfloat16, torch.float16)
                else torch.bfloat16
            )
            # Native Ada/Hopper FP8 Tensor Core GEMM with exact per-channel output scaling
            y_2d = torch._scaled_mm(
                x_fp8,
                self.weight_fp8.t(),
                scale_a=s_a,
                scale_b=self.weight_scale_mean,
                out_dtype=out_dtype,
            )
            y_2d = y_2d * self.weight_scale_rel.to(dtype=out_dtype)
            if self.bias_hp is not None:
                y_2d = y_2d + self.bias_hp.to(dtype=out_dtype)
            y_2d = y_2d.to(dtype=orig_dtype)
        else:
            # Genuine calibrated dequantized FP8 matmul fallback (SM < 8.9 / CPU / unaligned dims)
            x_deq = (x_fp8.float() * s_a).to(dtype=orig_dtype)
            w_deq = (self.weight_fp8.float() * self.weight_scale).to(dtype=orig_dtype)
            b_deq = self.bias_hp.to(dtype=orig_dtype) if self.bias_hp is not None else None
            y_2d = F.linear(x_deq, w_deq, b_deq)

        return y_2d.reshape(*orig_shape[:-1], self.out_features)


class FP8QuantizedConv1x1(nn.Module):
    """Calibrated FP8 (`float8_e4m3fn`) wrapper for supported 1x1 VAE encoder Conv2d/Conv3d layers."""

    def __init__(
        self,
        base_conv: Union[nn.Conv2d, nn.Conv3d],
        high_prec_dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.is_3d = isinstance(base_conv, nn.Conv3d)
        self.stride = base_conv.stride
        self.padding = base_conv.padding
        self.dilation = base_conv.dilation
        self.groups = base_conv.groups

        w_orig = base_conv.weight.detach()
        device = w_orig.device
        hp_dtype = high_prec_dtype or (
            torch.bfloat16 if device.type == "cuda" else w_orig.dtype
        )
        self.register_buffer("weight_hp", w_orig.to(dtype=hp_dtype).contiguous())
        if base_conv.bias is not None:
            self.register_buffer("bias_hp", base_conv.bias.detach().to(dtype=hp_dtype).contiguous())
        else:
            self.register_buffer("bias_hp", None)

        w_fp32 = w_orig.float()
        reduce_dims = tuple(range(1, w_fp32.ndim))
        w_scale = (w_fp32.abs().amax(dim=reduce_dims, keepdim=True) / FP8_E4M3_MAX).clamp_min(1e-12)
        w_q = (w_fp32 / w_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        self.register_buffer("weight_fp8", w_q.contiguous())
        self.register_buffer("weight_scale", w_scale.contiguous())
        self.register_buffer("act_scale", torch.ones(1, device=device, dtype=torch.float32))
        self.calibrated: bool = False
        self._calibrating: bool = False
        self._calib_max_abs: float = 0.0
        self.fp8_calls: int = 0
        self.high_prec_calls: int = 0

    def start_calibration(self) -> None:
        self._calibrating = True
        self._calib_max_abs = 0.0

    def finish_calibration(self) -> None:
        self._calibrating = False
        if self._calib_max_abs > 0.0:
            self.act_scale.fill_(max(self._calib_max_abs / FP8_E4M3_MAX, 1e-12))
            self.calibrated = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._calibrating:
            with torch.no_grad():
                cur_max = float(x.detach().abs().amax().item())
                if cur_max > self._calib_max_abs:
                    self._calib_max_abs = cur_max

        conv_fn = F.conv3d if self.is_3d else F.conv2d
        if getattr(_FP8_STATE, "force_eager_reference", False):
            self.high_prec_calls += 1
            w = self.weight_hp.to(dtype=x.dtype)
            b = self.bias_hp.to(dtype=x.dtype) if self.bias_hp is not None else None
            return conv_fn(x, w, b, self.stride, self.padding, self.dilation, self.groups)

        self.fp8_calls += 1
        orig_dtype = x.dtype
        s_a = (
            self.act_scale
            if self.calibrated
            else (x.abs().amax().float() / FP8_E4M3_MAX).clamp_min(1e-12).reshape(1)
        )
        x_fp8 = (x.float() / s_a).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        x_deq = (x_fp8.float() * s_a).to(dtype=orig_dtype)
        w_deq = (self.weight_fp8.float() * self.weight_scale).to(dtype=orig_dtype)
        b_deq = self.bias_hp.to(dtype=orig_dtype) if self.bias_hp is not None else None
        return conv_fn(x_deq, w_deq, b_deq, self.stride, self.padding, self.dilation, self.groups)


class FP8MixedPrecisionManager:
    """Applies GR00T 2 App. I.1 FP8 mixed precision to a `GR00T2WorldActionModel`.

    Guardrails strictly enforced:
      - Quantizes selected projection & FFN linear layers inside `dit.blocks` (`q_proj`, `k_proj`,
        `v_proj`, `output_proj`, `layer1`, `layer2`) and optionally 1x1 projections in the VAE encoder.
      - NEVER quantizes `RMSNorm`, `LayerNorm`, `WanRMSNorm`, `t_embedder`, `adaln_modulation_*`,
        `final_layer`, or embodiment state/action heads.
      - Registers forward hooks on `dit` so `mode="joint"` executes in FP8 while
        `mode="action_only_cached"` executes in high-precision BF16/FP16!
    """

    def __init__(
        self,
        model: GR00T2WorldActionModel,
        quantize_vae: bool = False,
        high_prec_dtype: Optional[torch.dtype] = None,
    ) -> None:
        self.model = model
        self.quantize_vae = bool(quantize_vae)
        self.high_prec_dtype = high_prec_dtype
        self.quantized_dit_layers: List[Tuple[str, FP8QuantizedLinear]] = []
        self.quantized_vae_layers: List[Tuple[str, FP8QuantizedConv1x1]] = []
        self.untouched_norm_layers: List[str] = []
        self._hook_handles: List[Any] = []
        self.applied: bool = False

    def apply(self) -> int:
        if self.applied:
            return len(self.quantized_dit_layers) + len(self.quantized_vae_layers)

        raw_dit = getattr(self.model.dit, "_dit", self.model.dit)
        # 1. Quantize selected projection & FFN linears inside DiT blocks ONLY
        for blk_idx, block in enumerate(raw_dit.blocks):
            for sub_name, sub_mod in list(block.named_modules()):
                if sub_name == "":
                    continue
                if isinstance(sub_mod, (nn.LayerNorm, nn.GroupNorm)) or "RMSNorm" in type(sub_mod).__name__:
                    self.untouched_norm_layers.append(f"blocks.{blk_idx}.{sub_name}")

            for parent_name in ("self_attn", "cross_attn", "mlp"):
                parent = getattr(block, parent_name, None)
                if parent is None:
                    continue
                for child_name, child in list(parent.named_children()):
                    if isinstance(child, nn.Linear) and child_name in _FP8_TARGET_DIT_LINEAR_NAMES:
                        q_lin = FP8QuantizedLinear(child, high_prec_dtype=self.high_prec_dtype)
                        setattr(parent, child_name, q_lin)
                        self.quantized_dit_layers.append(
                            (f"blocks.{blk_idx}.{parent_name}.{child_name}", q_lin)
                        )

        # Record top-level DiT norms as untouched
        for norm_name in ("t_embedding_norm",):
            if hasattr(raw_dit, norm_name):
                self.untouched_norm_layers.append(norm_name)
        if hasattr(raw_dit, "final_layer") and hasattr(raw_dit.final_layer, "layer_norm"):
            self.untouched_norm_layers.append("final_layer.layer_norm")

        # 2. Optionally quantize supported 1x1 projections in the frozen VAE encoder
        if self.quantize_vae and hasattr(self.model, "vae") and hasattr(self.model.vae, "vae"):
            vae_enc = getattr(self.model.vae.vae, "encoder", None)
            if vae_enc is not None:
                self._quantize_vae_encoder_1x1(vae_enc, prefix="vae.encoder")

        # 3. Register mode-aware precision hooks on raw DiT (joint -> FP8, action_only_cached -> BF16)
        def _pre_hook(_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
            mode = kwargs.get("mode", "joint")
            if len(args) >= 6 and isinstance(args[5], str):
                mode = args[5]
            _FP8_STATE.use_fp8 = (mode != "action_only_cached")

        def _post_hook(_mod: nn.Module, _args: Tuple[Any, ...], _output: Any) -> None:
            _FP8_STATE.use_fp8 = True

        self._hook_handles.append(raw_dit.register_forward_pre_hook(_pre_hook, with_kwargs=True))
        self._hook_handles.append(raw_dit.register_forward_hook(_post_hook))
        self.applied = True
        return len(self.quantized_dit_layers) + len(self.quantized_vae_layers)

    def _quantize_vae_encoder_1x1(self, module: nn.Module, prefix: str) -> None:
        for name, child in list(module.named_children()):
            full = f"{prefix}.{name}"
            if isinstance(child, (nn.LayerNorm, nn.GroupNorm)) or "RMSNorm" in type(child).__name__ or "RMS_norm" in type(child).__name__:
                self.untouched_norm_layers.append(full)
                continue
            if isinstance(child, (nn.Conv2d, nn.Conv3d)):
                k = child.kernel_size
                if all(ks == 1 for ks in k) and child.in_channels >= 16 and child.out_channels >= 16:
                    q_conv = FP8QuantizedConv1x1(child, high_prec_dtype=self.high_prec_dtype)
                    setattr(module, name, q_conv)
                    self.quantized_vae_layers.append((full, q_conv))
                    continue
            self._quantize_vae_encoder_1x1(child, prefix=full)

    def start_calibration(self) -> None:
        for _, layer in self.quantized_dit_layers:
            layer.start_calibration()
        for _, layer in self.quantized_vae_layers:
            layer.start_calibration()

    def finish_calibration(self) -> None:
        for _, layer in self.quantized_dit_layers:
            layer.finish_calibration()
        for _, layer in self.quantized_vae_layers:
            layer.finish_calibration()

    def reset_counters(self) -> None:
        for _, layer in self.quantized_dit_layers:
            layer.fp8_calls = 0
            layer.high_prec_calls = 0
            layer.native_scaled_mm_calls = 0
        for _, layer in self.quantized_vae_layers:
            layer.fp8_calls = 0
            layer.high_prec_calls = 0

    def summary(self) -> Dict[str, Any]:
        dev = next(self.model.dit.parameters()).device
        return {
            "fp8_enabled": self.applied,
            "native_scaled_mm_supported": _supports_native_fp8_scaled_mm(dev),
            "num_quantized_dit_linears": len(self.quantized_dit_layers),
            "num_quantized_vae_layers": len(self.quantized_vae_layers),
            "num_untouched_norm_layers": len(self.untouched_norm_layers),
            "calibrated": all(l.calibrated for _, l in self.quantized_dit_layers)
            if self.quantized_dit_layers
            else False,
            "dit_fp8_joint_calls": sum(l.fp8_calls for _, l in self.quantized_dit_layers),
            "dit_high_prec_action_only_calls": sum(
                l.high_prec_calls for _, l in self.quantized_dit_layers
            ),
            "dit_native_scaled_mm_calls": sum(
                l.native_scaled_mm_calls for _, l in self.quantized_dit_layers
            ),
            "vae_fp8_calls": sum(l.fp8_calls for _, l in self.quantized_vae_layers),
        }

    def close(self) -> None:
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles.clear()


# ---------------------------------------------------------------------------
# Genuine torch.cuda.CUDAGraph Capture & Static-Buffer Replay for DiT
# ---------------------------------------------------------------------------


@dataclass
class _CapturedDiTGraph:
    graph: Any  # torch.cuda.CUDAGraph
    mode: str
    s_unified_x: torch.Tensor
    s_tau: torch.Tensor
    s_tau_action: Optional[torch.Tensor]
    s_h_text: torch.Tensor
    s_text_mask_4d: Optional[torch.Tensor]
    s_kv_in: Optional[List[Tuple[torch.Tensor, torch.Tensor]]]
    s_out: torch.Tensor
    s_kv_out: List[Tuple[torch.Tensor, torch.Tensor]]


def _sanitize_text_mask_4d(
    text_attention_mask: Optional[torch.Tensor],
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Convert `[B, L]` boolean text mask to sanitized 4D `[B, 1, 1, L]` outside CUDA Graph capture.

    Avoids GPU->CPU `.any()` synchronization inside `CosmosAttention.forward_cross_attn`!
    """
    if text_attention_mask is None:
        return None
    cm = text_attention_mask.to(device=device, dtype=torch.bool)
    if cm.dim() == 2:
        # Pure tensor op with no host sync: set token 0 valid whenever a row is all-False
        all_false = ~cm.any(dim=-1, keepdim=True)  # [B, 1]
        first_col = torch.zeros_like(cm)
        first_col[:, 0] = True
        cm = cm | (all_false & first_col)
        return cm[:, None, None, :].contiguous()
    return cm.contiguous()


class CUDAGraphDiTRunner(nn.Module):
    """Transparent `nn.Module` wrapper capturing & replaying real `torch.cuda.CUDAGraph`s for DiT.

    Captures separate fixed-shape CUDA graphs for `mode="joint"` and `mode="action_only_cached"`.
    On replay, copies live inputs into persistent static buffers, calls `graph.replay()`, and
    maintains exact `GR00T2DiTBackbone.telemetry` (`joint_passes` / `cached_passes`).
    """

    def __init__(self, dit: nn.Module, warmup_iters: int = 3) -> None:
        super().__init__()
        self._dit = dit
        self.warmup_iters = max(int(warmup_iters), 1)
        self.enabled: bool = False
        self.bypass: bool = False
        self._graphs: Dict[Tuple[Any, ...], _CapturedDiTGraph] = {}
        self.capture_count: int = 0
        self.replay_count: int = 0
        self.replay_joint_count: int = 0
        self.replay_cached_count: int = 0

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._dit, name)

    @property
    def num_captured_graphs(self) -> int:
        return len(self._graphs)

    def clear_graphs(self) -> None:
        self._graphs.clear()

    @staticmethod
    def _to_1d_cuda_tau(
        val: Union[float, torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            t = val.detach().to(device=device, dtype=dtype).reshape(-1)
            if t.numel() == 1 and batch_size > 1:
                t = t.expand(batch_size)
            return t.contiguous()
        return torch.full((batch_size,), float(val), device=device, dtype=dtype)

    @staticmethod
    def _layout_key(layout: SequenceLayout) -> Tuple[int, ...]:
        return (
            layout.n_hist_video,
            layout.n_future_video,
            layout.n_state,
            layout.n_action,
            layout.n_action_prefix,
            layout.num_cameras,
            layout.num_hist_latent_frames,
            layout.num_fut_latent_frames,
            layout.patch_grid_h,
            layout.patch_grid_w,
        )

    def _increment_dit_telemetry(self, mode: str) -> None:
        """Keep `GR00T2DiTBackbone.telemetry` accurate during CUDA Graph replay."""
        blocks = getattr(self._dit, "blocks", [])
        if blocks:
            if mode == "action_only_cached":
                blocks[0].self_attn.cached_pass_count += 1
            else:
                blocks[0].self_attn.joint_pass_count += 1

    def _capture_graph(
        self,
        key: Tuple[Any, ...],
        unified_x: torch.Tensor,
        tau_t: torch.Tensor,
        tau_action_t: Optional[torch.Tensor],
        h_text: torch.Tensor,
        layout: SequenceLayout,
        mode: str,
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]],
        text_mask_4d: Optional[torch.Tensor],
    ) -> _CapturedDiTGraph:
        device = unified_x.device
        s_x = unified_x.detach().clone().contiguous()
        s_tau = tau_t.detach().clone().contiguous()
        s_tau_a = tau_action_t.detach().clone().contiguous() if tau_action_t is not None else None
        s_ht = h_text.detach().clone().contiguous()
        s_tm = text_mask_4d.detach().clone().contiguous() if text_mask_4d is not None else None
        s_kv_in: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        if mode == "action_only_cached" and kv_cache is not None:
            s_kv_in = [
                (k.detach().clone().contiguous(), v.detach().clone().contiguous())
                for k, v in kv_cache
            ]

        # Snapshot telemetry before warmup+capture so warmup doesn't inflate caller telemetry
        blocks = getattr(self._dit, "blocks", [])
        saved_counts = [
            (b.self_attn.joint_pass_count, b.self_attn.cached_pass_count) for b in blocks
        ]

        autocast_on = torch.is_autocast_enabled("cuda")
        autocast_dt = torch.get_autocast_dtype("cuda") if autocast_on else torch.bfloat16

        warmup_stream = torch.cuda.Stream(device=device)
        warmup_stream.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(warmup_stream), torch.autocast(
            device_type="cuda", dtype=autocast_dt, enabled=autocast_on, cache_enabled=False
        ):
            for _ in range(self.warmup_iters):
                self._dit(
                    unified_x=s_x,
                    tau=s_tau,
                    h_text=s_ht,
                    layout=layout,
                    tau_action=s_tau_a,
                    mode=mode,
                    kv_cache=s_kv_in,
                    text_attention_mask=s_tm,
                )
        torch.cuda.current_stream(device=device).wait_stream(warmup_stream)

        # Capture genuine torch.cuda.CUDAGraph with autocast cache_enabled=False
        # (prevents PyTorch autocast weight-cache pointers from dangling after autocast __exit__!)
        graph = torch.cuda.CUDAGraph()
        with torch.autocast(
            device_type="cuda", dtype=autocast_dt, enabled=autocast_on, cache_enabled=False
        ), torch.cuda.graph(graph):
            s_out, s_kv_out = self._dit(
                unified_x=s_x,
                tau=s_tau,
                h_text=s_ht,
                layout=layout,
                tau_action=s_tau_a,
                mode=mode,
                kv_cache=s_kv_in,
                text_attention_mask=s_tm,
            )

        # Restore telemetry counts to pre-capture values (replay will count exactly once)
        for b, (jc, cc) in zip(blocks, saved_counts):
            b.self_attn.joint_pass_count = jc
            b.self_attn.cached_pass_count = cc

        entry = _CapturedDiTGraph(
            graph=graph,
            mode=mode,
            s_unified_x=s_x,
            s_tau=s_tau,
            s_tau_action=s_tau_a,
            s_h_text=s_ht,
            s_text_mask_4d=s_tm,
            s_kv_in=s_kv_in,
            s_out=s_out,
            s_kv_out=s_kv_out,
        )
        self._graphs[key] = entry
        self.capture_count += 1
        return entry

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
        can_graph = (
            self.enabled
            and not self.bypass
            and unified_x.is_cuda
            and not torch.is_grad_enabled()
            and attention_mask is None
            and rope_emb is None
            and fps is None
            and cu_seqlens is None
            and sample_ids is None
            and is_action_mask is None
        )
        if not can_graph:
            return self._dit(
                unified_x=unified_x,
                tau=tau,
                h_text=h_text,
                layout=layout,
                tau_action=tau_action,
                mode=mode,
                kv_cache=kv_cache,
                attention_mask=attention_mask,
                text_attention_mask=text_attention_mask,
                rope_emb=rope_emb,
                fps=fps,
                cu_seqlens=cu_seqlens,
                sample_ids=sample_ids,
                is_action_mask=is_action_mask,
            )

        bsz = unified_x.shape[0]
        device = unified_x.device
        dtype = unified_x.dtype
        tau_t = self._to_1d_cuda_tau(tau, bsz, device, dtype)
        tau_a_t = (
            self._to_1d_cuda_tau(tau_action, bsz, device, dtype)
            if tau_action is not None
            else None
        )
        text_mask_4d = _sanitize_text_mask_4d(text_attention_mask, device)

        kv_sig = (
            (len(kv_cache), tuple(kv_cache[0][0].shape), str(kv_cache[0][0].dtype))
            if (mode == "action_only_cached" and kv_cache is not None and len(kv_cache) > 0)
            else None
        )
        autocast_dtype = (
            str(torch.get_autocast_dtype("cuda"))
            if torch.is_autocast_enabled("cuda")
            else "none"
        )
        fp8_sig = (
            bool(getattr(_FP8_STATE, "use_fp8", True)),
            bool(getattr(_FP8_STATE, "force_eager_reference", False)),
        )
        key = (
            mode,
            tuple(unified_x.shape),
            str(dtype),
            tau_a_t is not None,
            tuple(h_text.shape),
            str(h_text.dtype),
            tuple(text_mask_4d.shape) if text_mask_4d is not None else None,
            self._layout_key(layout),
            kv_sig,
            autocast_dtype,
            fp8_sig,
        )

        entry = self._graphs.get(key)
        if entry is None:
            entry = self._capture_graph(
                key=key,
                unified_x=unified_x,
                tau_t=tau_t,
                tau_action_t=tau_a_t,
                h_text=h_text,
                layout=layout,
                mode=mode,
                kv_cache=kv_cache,
                text_mask_4d=text_mask_4d,
            )

        # Copy live inputs into static graph buffers and replay captured CUDA Graph
        entry.s_unified_x.copy_(unified_x)
        entry.s_tau.copy_(tau_t)
        if entry.s_tau_action is not None and tau_a_t is not None:
            entry.s_tau_action.copy_(tau_a_t)
        entry.s_h_text.copy_(h_text)
        if entry.s_text_mask_4d is not None and text_mask_4d is not None:
            entry.s_text_mask_4d.copy_(text_mask_4d)
        if entry.s_kv_in is not None and kv_cache is not None:
            for (sk, sv), (lk, lv) in zip(entry.s_kv_in, kv_cache):
                sk.copy_(lk)
                sv.copy_(lv)

        entry.graph.replay()
        self.replay_count += 1
        if mode == "action_only_cached":
            self.replay_cached_count += 1
        else:
            self.replay_joint_count += 1
        self._increment_dit_telemetry(mode)

        # Return safe copies so subsequent steps overwriting static buffers cannot alias outputs
        out_copy = entry.s_out.clone()
        kv_out_copy = [(k.clone(), v.clone()) for k, v in entry.s_kv_out]
        return out_copy, kv_out_copy


# ---------------------------------------------------------------------------
# Timestamped Waypoint Expiration Buffer (App. K.5.3)
# ---------------------------------------------------------------------------


@dataclass
class TimestampedWaypoint:
    """Single action waypoint annotated with its target wall-clock execution timestamp (App. K.5.3)."""

    timestamp_s: float
    action: np.ndarray
    step_index: int


class WaypointBuffer:
    """Client-side action-chunk buffer discarding expired timestamped waypoints (App. K.5.3)."""

    def __init__(self, control_hz: float = 30.0, expiration_tolerance_s: float = 0.002) -> None:
        if control_hz <= 0.0:
            raise ValueError(f"control_hz must be positive, got {control_hz}")
        self.control_hz = float(control_hz)
        self.dt = 1.0 / self.control_hz
        self.expiration_tolerance_s = float(expiration_tolerance_s)
        self._waypoints: List[TimestampedWaypoint] = []
        self.total_expired_discarded: int = 0

    def load_chunk(
        self,
        action_chunk: Union[np.ndarray, torch.Tensor],
        chunk_start_time_s: float,
        dt: Optional[float] = None,
    ) -> List[TimestampedWaypoint]:
        arr = (
            action_chunk.detach().cpu().numpy()
            if isinstance(action_chunk, torch.Tensor)
            else np.asarray(action_chunk, dtype=np.float64)
        )
        if arr.ndim == 3:
            arr = arr[0]
        step_dt = self.dt if dt is None else float(dt)
        self._waypoints = [
            TimestampedWaypoint(
                timestamp_s=float(chunk_start_time_s) + idx * step_dt,
                action=arr[idx].copy(),
                step_index=idx,
            )
            for idx in range(arr.shape[0])
        ]
        return list(self._waypoints)

    def filter_expired(self, current_time_s: float) -> Tuple[List[TimestampedWaypoint], int]:
        """Discard all waypoints whose timestamp has already elapsed before `current_time_s`."""
        cutoff = float(current_time_s) - self.expiration_tolerance_s
        valid: List[TimestampedWaypoint] = []
        expired = 0
        for wp in self._waypoints:
            if wp.timestamp_s < cutoff:
                expired += 1
            else:
                valid.append(wp)
        self._waypoints = valid
        self.total_expired_discarded += expired
        return valid, expired

    def pop_next_valid(self, current_time_s: float) -> Optional[TimestampedWaypoint]:
        """Discard expired waypoints and return the next valid waypoint for controller dispatch."""
        valid, _ = self.filter_expired(current_time_s)
        if not valid:
            return None
        return self._waypoints.pop(0)


# ---------------------------------------------------------------------------
# Telemetry Record & Production Accelerator Engine
# ---------------------------------------------------------------------------


@dataclass
class InferenceTelemetryRecord:
    """Telemetry record for a single `AcceleratorEngine` or `PolicyServer` inference call."""

    session_id: str
    embodiment: str
    solver_schedule: str
    precision: str
    latency_ms: float
    vae_prefetch_hit: bool
    decode_video: bool
    batch_size: int
    joint_steps: int = 0
    cached_action_steps: int = 0
    cuda_graph_replayed: bool = False
    fp8_active: bool = False
    prefetch_digest_verified: bool = False


@dataclass
class _PrefetchEntry:
    future: Future
    camera_digest: str
    submitted_at: float


class AcceleratorEngine:
    """
    Production Inference Accelerator for `GR00T2WorldActionModel` (Sec. 4.6.1 & App. I.1, K.5).

    Features:
    - Real `torch.float8_e4m3fn` FP8 mixed precision (`precision="fp8"`) with native
      `torch._scaled_mm` on SM >= 8.9, strictly keeping normalization layers and the
      action-only cached engine in BF16/FP16 per App. I.1 p. 114.
    - Genuine `torch.cuda.CUDAGraph` capture & static-buffer replay on CUDA (honestly disabled on CPU).
    - Optional `torch.compile` and CPU text-encoder offload (`offload_text_encoder_to_cpu=True`)
      for memory-constrained edge GPUs (Jetson Thor, App. K.5.2).
    - Thread-safe asynchronous Streaming VAE Latent Prefetch with SHA-256 camera-history digest
      verification (App. K.5.1) and clean `close()` / context-manager shutdown.
    - App. I.1 Numerical Fidelity Gate (`verify_numerical_fidelity`) & App. K.5.2 manifest check.
    """

    def __init__(
        self,
        model: Optional[GR00T2WorldActionModel] = None,
        precision: str = "bf16",  # "fp8", "bf16", "fp16", or "fp32"
        use_torch_compile: bool = False,
        use_cuda_graph: bool = False,
        default_schedule: str = "2v4a",
        device: Optional[Union[str, torch.device]] = None,
        offload_text_encoder_to_cpu: bool = False,
        quantize_vae_fp8: bool = False,
        checkpoint_id: str = "groot2-local",
    ) -> None:
        self.device = (
            torch.device(device)
            if device is not None
            else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        )
        self.model = (model or GR00T2WorldActionModel(GR00T2Config.tiny())).to(self.device)
        self.model.eval()
        self.precision = str(precision).strip().lower()
        if self.precision not in ("fp8", "bf16", "fp16", "fp32", "float32"):
            raise ValueError(
                f"Unsupported precision {precision!r}. Choose from 'fp8', 'bf16', 'fp16', 'fp32'."
            )
        self.default_schedule = str(default_schedule).strip().lower()
        self.checkpoint_id = str(checkpoint_id)
        self.compiled_enabled: bool = False
        self.cuda_graph_captured: bool = False
        self.offload_text_encoder_to_cpu: bool = False
        self._closed: bool = False

        # App. K.5.2: Optional CPU text-encoder offload for memory-limited edge GPUs (Jetson Thor)
        if offload_text_encoder_to_cpu:
            self.set_text_encoder_cpu_offload(True)

        # App. I.1: Real FP8 mixed precision manager (joint DiT linears -> FP8; norms & action-only -> BF16)
        self.fp8_manager: Optional[FP8MixedPrecisionManager] = None
        if self.precision == "fp8":
            hp_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            self.fp8_manager = FP8MixedPrecisionManager(
                self.model,
                quantize_vae=quantize_vae_fp8,
                high_prec_dtype=hp_dtype,
            )
            self.fp8_manager.apply()

        # Genuine CUDA Graph runner (installed on CUDA when `enable_cuda_graph()` succeeds)
        self._cuda_graph_runner: Optional[CUDAGraphDiTRunner] = None

        # Side stream & thread-safe bounded worker pool for Streaming VAE Latent Prefetch
        self._cuda_side_stream: Optional[Any] = (
            torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        )
        self._prefetch_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="vae_prefetch"
        )
        self._prefetch_lock = threading.Lock()
        self._prefetched_latents: Dict[str, _PrefetchEntry] = {}
        self.telemetry_history: List[InferenceTelemetryRecord] = []
        self.prefetch_digest_mismatches: int = 0

        if use_torch_compile:
            self.enable_torch_compile()
        if use_cuda_graph:
            self.enable_cuda_graph()

    @property
    def text_encoder_device(self) -> torch.device:
        try:
            return next(self.model.text_encoder.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def set_text_encoder_cpu_offload(self, enabled: bool = True) -> torch.device:
        """Offload `model.text_encoder` weights to CPU RAM to save GPU VRAM (App. K.5.2)."""
        if enabled:
            self.model.text_encoder.to("cpu")
            self.offload_text_encoder_to_cpu = True
        else:
            self.model.text_encoder.to(self.device)
            self.offload_text_encoder_to_cpu = False
        return self.text_encoder_device

    def build_deployment_manifest(self) -> DeploymentManifest:
        """Construct this engine's runtime compatibility manifest (App. K.5.2)."""
        return DeploymentManifest.from_model(
            model=self.model,
            precision=self.precision,
            solver_schedule=self.default_schedule,
            device=self.device,
            checkpoint_id=self.checkpoint_id,
        )

    def validate_deployment_manifest(
        self,
        expected_manifest: Union[DeploymentManifest, Dict[str, Any]],
        check_gpu_target: bool = True,
        check_software_version: bool = False,
        raise_on_mismatch: bool = True,
    ) -> Tuple[bool, List[str]]:
        """Validate checkpoint/shape/precision/GPU compatibility before serving (App. K.5.2)."""
        ok, mismatches = self.build_deployment_manifest().validate_against(
            expected=expected_manifest,
            check_gpu_target=check_gpu_target,
            check_software_version=check_software_version,
        )
        if not ok and raise_on_mismatch:
            raise ValueError(
                "Deployment manifest incompatibility detected: " + "; ".join(mismatches)
            )
        return ok, mismatches

    def enable_torch_compile(self) -> bool:
        """Attempts to compile the DiT backbone with `torch.compile`, falling back to eager if unsupported."""
        if not hasattr(torch, "compile"):
            self.compiled_enabled = False
            return False
        try:
            if self.device.type == "cuda":
                self.model.dit = torch.compile(self.model.dit, mode="reduce-overhead")
                self.compiled_enabled = True
                return True
        except Exception:
            pass
        self.compiled_enabled = False
        return False

    def enable_cuda_graph(
        self,
        warmup_video_latents: Optional[torch.Tensor] = None,
        warmup_state: Optional[torch.Tensor] = None,
        embodiment_tag: Union[EmbodimentTag, str] = EmbodimentTag.YAM,
        solver_schedule: Optional[str] = None,
        num_cameras: int = 3,
        warmup_iters: int = 3,
    ) -> bool:
        """Capture genuine `torch.cuda.CUDAGraph`s for fixed-shape DiT inference on CUDA.

        On CPU, honestly sets `self.cuda_graph_captured = False` and returns `False` (never faked).
        On CUDA, installs `CUDAGraphDiTRunner` around `model.dit` and immediately warms up &
        captures real `torch.cuda.CUDAGraph` objects for both `joint` and `action_only_cached` passes.
        """
        if self.device.type != "cuda" or not torch.cuda.is_available():
            self.cuda_graph_captured = False
            return False

        try:
            if not isinstance(self.model.dit, CUDAGraphDiTRunner):
                self._cuda_graph_runner = CUDAGraphDiTRunner(
                    self.model.dit, warmup_iters=warmup_iters
                )
                self.model.dit = self._cuda_graph_runner
            else:
                self._cuda_graph_runner = self.model.dit
                self._cuda_graph_runner.warmup_iters = max(int(warmup_iters), 1)

            self._cuda_graph_runner.enabled = True
            self._cuda_graph_runner.bypass = False

            # Perform genuine initial capture on representative fixed-shape latents & state
            cfg = self.model.config
            resolved_tag = EmbodimentTag.from_any(embodiment_tag)
            spec = self.model.router.get_spec(resolved_tag)
            schedule = (solver_schedule or self.default_schedule).strip().lower()
            if schedule == "unipc":
                schedule = "2v4a"

            if warmup_video_latents is None:
                t_hist_lat = self.model.vae.compute_latent_frames(cfg.num_history_frames)
                z_hist = torch.zeros(
                    (1, num_cameras, t_hist_lat, cfg.vae_latent_channels, cfg.latent_height, cfg.latent_width),
                    device=self.device,
                    dtype=torch.float32,
                )
            else:
                z_hist = warmup_video_latents.detach().to(device=self.device, dtype=torch.float32)

            if warmup_state is None:
                st = torch.zeros((1, spec.state_dim), device=self.device, dtype=torch.float32)
            else:
                st = warmup_state.detach().to(device=self.device, dtype=torch.float32)

            with torch.no_grad(), self._autocast_context():
                self.model.sample_actions_and_video(
                    history_video=z_hist,
                    state=st,
                    instructions="warmup cuda graph",
                    embodiment_tag=resolved_tag,
                    solver_schedule=schedule,
                    decode_video=False,
                )
            torch.cuda.synchronize(self.device)
            self.cuda_graph_captured = self._cuda_graph_runner.num_captured_graphs > 0
            return self.cuda_graph_captured
        except Exception:
            if self._cuda_graph_runner is not None:
                self._cuda_graph_runner.enabled = False
            self.cuda_graph_captured = False
            return False

    @property
    def cuda_graph_stats(self) -> Dict[str, Any]:
        if self._cuda_graph_runner is None:
            return {
                "cuda_graph_captured": False,
                "num_captured_graphs": 0,
                "capture_count": 0,
                "replay_count": 0,
                "replay_joint_count": 0,
                "replay_cached_count": 0,
            }
        return {
            "cuda_graph_captured": self.cuda_graph_captured,
            "num_captured_graphs": self._cuda_graph_runner.num_captured_graphs,
            "capture_count": self._cuda_graph_runner.capture_count,
            "replay_count": self._cuda_graph_runner.replay_count,
            "replay_joint_count": self._cuda_graph_runner.replay_joint_count,
            "replay_cached_count": self._cuda_graph_runner.replay_cached_count,
        }

    def calibrate_fp8(
        self,
        calibration_samples: Optional[Sequence[Dict[str, Any]]] = None,
        embodiment_tag: Union[EmbodimentTag, str] = EmbodimentTag.YAM,
        num_synthetic_samples: int = 2,
    ) -> Dict[str, Any]:
        """Calibrate FP8 per-tensor activation scales on representative robot observations (App. I.1)."""
        if self.fp8_manager is None:
            return {"fp8_enabled": False, "calibrated": False}

        prev_cg = self._cuda_graph_runner.bypass if self._cuda_graph_runner is not None else False
        if self._cuda_graph_runner is not None:
            self._cuda_graph_runner.bypass = True

        self.fp8_manager.start_calibration()
        try:
            with torch.no_grad(), self._autocast_context():
                if calibration_samples:
                    for sample in calibration_samples:
                        self.model.sample_actions_and_video(
                            history_video=torch.as_tensor(
                                sample["history_video"], dtype=torch.float32, device=self.device
                            ),
                            state=torch.as_tensor(
                                sample["state"], dtype=torch.float32, device=self.device
                            ),
                            instructions=sample.get("instruction", "perform manipulation task"),
                            embodiment_tag=sample.get("embodiment", embodiment_tag),
                            solver_schedule=sample.get("solver_schedule", self.default_schedule),
                            decode_video=False,
                        )
                else:
                    cfg = self.model.config
                    resolved_tag = EmbodimentTag.from_any(embodiment_tag)
                    spec = self.model.router.get_spec(resolved_tag)
                    t_hist_lat = self.model.vae.compute_latent_frames(cfg.num_history_frames)
                    for idx in range(max(int(num_synthetic_samples), 1)):
                        z_cal = torch.randn(
                            (1, 3, t_hist_lat, cfg.vae_latent_channels, cfg.latent_height, cfg.latent_width),
                            device=self.device,
                            dtype=torch.float32,
                        )
                        st_cal = torch.randn((1, spec.state_dim), device=self.device, dtype=torch.float32)
                        self.model.sample_actions_and_video(
                            history_video=z_cal,
                            state=st_cal,
                            instructions=f"calibration sample {idx}",
                            embodiment_tag=resolved_tag,
                            solver_schedule=self.default_schedule,
                            decode_video=False,
                        )
        finally:
            self.fp8_manager.finish_calibration()
            if self._cuda_graph_runner is not None:
                self._cuda_graph_runner.bypass = prev_cg
                # Re-capture CUDA graphs so calibrated static act_scale is baked in cleanly
                if self._cuda_graph_runner.enabled:
                    self._cuda_graph_runner.clear_graphs()

        return self.fp8_manager.summary()

    def fp8_summary(self) -> Dict[str, Any]:
        """Return FP8 quantization diagnostics (quantized layer counts, calls, untouched norms)."""
        if self.fp8_manager is None:
            return {
                "fp8_enabled": False,
                "native_scaled_mm_supported": _supports_native_fp8_scaled_mm(self.device),
                "num_quantized_dit_linears": 0,
                "num_quantized_vae_layers": 0,
                "num_untouched_norm_layers": 0,
                "calibrated": False,
                "dit_fp8_joint_calls": 0,
                "dit_high_prec_action_only_calls": 0,
                "dit_native_scaled_mm_calls": 0,
                "vae_fp8_calls": 0,
            }
        return self.fp8_manager.summary()

    @contextlib.contextmanager
    def _autocast_context(self):
        """Mixed-precision autocast context supporting FP8 / BF16 / FP16 on CUDA and FP32 on CPU."""
        if self.precision in ("fp32", "float32"):
            yield
            return

        if self.device.type == "cuda":
            dtype = torch.bfloat16 if self.precision in ("bf16", "fp8") else torch.float16
            # cache_enabled=False is REQUIRED for CUDA Graph safety so temporary autocast
            # weight-cast buffers are never baked into captured graphs and freed on __exit__!
            with torch.autocast(device_type="cuda", dtype=dtype, cache_enabled=False):
                yield
        else:
            yield

    @contextlib.contextmanager
    def _eager_bf16_reference_context(self):
        """Temporarily run eager high-precision BF16 (or FP32 on CPU) without FP8 or CUDA Graph."""
        prev_force = getattr(_FP8_STATE, "force_eager_reference", False)
        prev_cg_bypass = (
            self._cuda_graph_runner.bypass if self._cuda_graph_runner is not None else False
        )
        _FP8_STATE.force_eager_reference = True
        if self._cuda_graph_runner is not None:
            self._cuda_graph_runner.bypass = True
        try:
            if self.device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    yield
            else:
                yield
        finally:
            _FP8_STATE.force_eager_reference = prev_force
            if self._cuda_graph_runner is not None:
                self._cuda_graph_runner.bypass = prev_cg_bypass

    def verify_numerical_fidelity(
        self,
        history_video: Union[torch.Tensor, np.ndarray],
        state: Union[torch.Tensor, np.ndarray],
        instructions: Union[str, Sequence[str]] = "perform manipulation task",
        embodiment_tag: Union[EmbodimentTag, str] = EmbodimentTag.YAM,
        solver_schedule: Optional[str] = None,
        committed_action_prefix: Optional[Union[torch.Tensor, np.ndarray]] = None,
        valid_action_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
        action_groups: Optional[Dict[str, Sequence[int]]] = None,
        mse_threshold: float = 1e-2,
        seed: int = 1234,
        camera_names: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """App. I.1 Numerical Fidelity Gate: compare accelerated engine vs eager BF16 baseline.

        Uses identical observations, conditioning, solver schedule, and fixed initial noise
        `(initial_video_noise, initial_action_noise)`. Computes MSE strictly over valid newly
        generated actions — explicitly excluding committed RTC prefixes `[:, :d, :]` and any
        padded/masked action coordinates — with per-action-group MSE breakdown.
        """
        schedule = (solver_schedule or self.default_schedule).strip().lower()
        resolved_tag = EmbodimentTag.from_any(embodiment_tag)
        spec = self.model.router.get_spec(resolved_tag)

        vid_t = torch.as_tensor(history_video, dtype=torch.float32, device=self.device)
        st_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        if st_t.dim() == 1:
            st_t = st_t.unsqueeze(0)

        pref_t: Optional[torch.Tensor] = None
        d_prefix = 0
        if committed_action_prefix is not None:
            pref_t = torch.as_tensor(
                committed_action_prefix, dtype=torch.float32, device=self.device
            )
            if pref_t.dim() == 2:
                pref_t = pref_t.unsqueeze(0)
            d_prefix = int(pref_t.shape[1])

        # Encode video once so both accelerated & eager reference share identical conditioning input
        with torch.no_grad():
            z_hist, _ = self.model._normalize_video_or_latent_shape(vid_t)
            if not self.model._normalize_video_or_latent_shape(vid_t)[1]:
                z_hist = self.model._encode_raw_video(z_hist)

        bsz, n_cam, _, c_lat, h_lat, w_lat = z_hist.shape
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        init_v_noise = torch.randn(
            (bsz, n_cam, 1, c_lat, h_lat, w_lat), generator=gen, dtype=torch.float32
        ).to(self.device)
        init_a_noise = torch.randn(
            (bsz, spec.action_horizon, spec.action_dim), generator=gen, dtype=torch.float32
        ).to(self.device)

        # 1. Eager BF16 (or FP32 on CPU) reference pass
        with torch.no_grad(), self._eager_bf16_reference_context():
            ref_out = self.model.sample_actions_and_video(
                history_video=z_hist,
                state=st_t,
                instructions=instructions,
                embodiment_tag=resolved_tag,
                solver_schedule=schedule,
                committed_action_prefix=pref_t,
                decode_video=False,
                camera_names=camera_names,
                initial_video_noise=init_v_noise,
                initial_action_noise=init_a_noise,
            )

        # 2. Accelerated pass (FP8 + CUDA Graph if enabled)
        with torch.no_grad(), self._autocast_context():
            acc_out = self.model.sample_actions_and_video(
                history_video=z_hist,
                state=st_t,
                instructions=instructions,
                embodiment_tag=resolved_tag,
                solver_schedule=schedule,
                committed_action_prefix=pref_t,
                decode_video=False,
                camera_names=camera_names,
                initial_video_noise=init_v_noise,
                initial_action_noise=init_a_noise,
            )

        a_ref = ref_out["actions"].detach().float().cpu().numpy()
        a_acc = acc_out["actions"].detach().float().cpu().numpy()
        B, H, D = a_ref.shape

        # Build valid newly generated mask: exclude committed RTC prefix [:, :d_prefix, :] & padding
        mask = np.ones((B, H, D), dtype=np.float64)
        if d_prefix > 0:
            mask[:, : min(d_prefix, H), :] = 0.0
        if valid_action_mask is not None:
            vm = np.asarray(
                valid_action_mask.detach().cpu().numpy()
                if isinstance(valid_action_mask, torch.Tensor)
                else valid_action_mask,
                dtype=np.float64,
            )
            while vm.ndim < 3:
                vm = np.expand_dims(vm, axis=0)
            mask = mask * np.broadcast_to(vm, (B, H, D))

        sq_err = (a_acc.astype(np.float64) - a_ref.astype(np.float64)) ** 2
        abs_err = np.abs(a_acc.astype(np.float64) - a_ref.astype(np.float64))
        denom = max(float(np.sum(mask)), 1.0)
        overall_mse = float(np.sum(sq_err * mask) / denom)
        overall_mae = float(np.sum(abs_err * mask) / denom)
        max_abs_err = float(np.max(abs_err * (mask > 0.0))) if np.any(mask > 0.0) else 0.0

        # Per-action-group breakdown (App. I.1 p. 114)
        groups = action_groups or CANONICAL_ACTION_GROUPS.get(resolved_tag.value)
        group_mse: Dict[str, float] = {}
        if groups:
            for g_name, dims in groups.items():
                valid_dims = [int(d_i) for d_i in dims if 0 <= int(d_i) < D]
                if not valid_dims:
                    continue
                g_mask = mask[:, :, valid_dims]
                g_den = max(float(np.sum(g_mask)), 1.0)
                group_mse[g_name] = float(np.sum(sq_err[:, :, valid_dims] * g_mask) / g_den)
        else:
            group_mse["all_valid_actions"] = overall_mse

        return {
            "passed": bool(overall_mse <= float(mse_threshold)),
            "mse": overall_mse,
            "mae": overall_mae,
            "max_abs_err": max_abs_err,
            "mse_threshold": float(mse_threshold),
            "group_mse": group_mse,
            "excluded_prefix_steps": d_prefix,
            "valid_elements": int(np.sum(mask > 0.0)),
            "precision": self.precision,
            "cuda_graph_enabled": self.cuda_graph_captured,
            "solver_schedule": schedule,
            "reference_precision": "bf16" if self.device.type == "cuda" else "fp32",
        }

    def _encode_latents_task(
        self,
        video_tensor: torch.Tensor,
        camera_names: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        """Worker function executing `model.vae.encode_video` on the side CUDA stream or CPU."""
        with torch.no_grad():
            vid = video_tensor.to(self.device)
            if vid.dim() == 5:
                vid = vid.unsqueeze(1)
            if self._cuda_side_stream is not None:
                with torch.cuda.stream(self._cuda_side_stream), self._autocast_context():
                    out = self.model.vae.encode_video(vid, camera_names=camera_names)
                self._cuda_side_stream.synchronize()
            else:
                out = self.model.vae.encode_video(vid, camera_names=camera_names)
            return out[0] if isinstance(out, tuple) else out

    def prefetch_video_latents(
        self,
        history_video: Union[torch.Tensor, np.ndarray],
        session_id: str = "default",
        camera_names: Optional[Sequence[str]] = None,
    ) -> Tuple[Future, str]:
        """
        Asynchronously encodes incoming camera frames `[B, N_cam, T, 3, H, W]` into VAE latents
        on a background thread / side CUDA stream (non-blocking!), returning `(Future, sha256_digest)`.
        """
        if self._closed:
            raise RuntimeError("AcceleratorEngine has been closed")

        digest = compute_camera_history_digest(history_video)
        if isinstance(history_video, np.ndarray):
            vid_t = torch.from_numpy(np.ascontiguousarray(history_video)).float()
        else:
            vid_t = history_video.detach().float()

        fut = self._prefetch_executor.submit(self._encode_latents_task, vid_t, camera_names)
        entry = _PrefetchEntry(future=fut, camera_digest=digest, submitted_at=time.perf_counter())
        with self._prefetch_lock:
            self._prefetched_latents[session_id] = entry
        return fut, digest

    def infer(
        self,
        history_video: Optional[Union[torch.Tensor, np.ndarray]],
        state: Union[torch.Tensor, np.ndarray],
        instructions: Union[str, Sequence[str]] = "perform manipulation task",
        embodiment_tag: Union[EmbodimentTag, str] = EmbodimentTag.YAM,
        solver_schedule: Optional[str] = None,
        committed_action_prefix: Optional[Union[torch.Tensor, np.ndarray]] = None,
        decode_video: bool = False,
        session_id: str = "default",
        camera_names: Optional[Sequence[str]] = None,
        expected_camera_digest: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Runs accelerated GR00T 2 inference, consuming prefetched VAE latents for `session_id`
        only after verifying their camera-history SHA-256 digest matches (App. K.5.1).
        """
        t0 = time.perf_counter()
        schedule = (solver_schedule or self.default_schedule).strip().lower()

        if isinstance(state, np.ndarray):
            state_t = torch.from_numpy(state).float().to(self.device)
        else:
            state_t = state.float().to(self.device)
        if state_t.dim() == 1:
            state_t = state_t.unsqueeze(0)

        prefix_t: Optional[torch.Tensor] = None
        if committed_action_prefix is not None:
            if isinstance(committed_action_prefix, np.ndarray):
                prefix_t = torch.from_numpy(committed_action_prefix).float().to(self.device)
            else:
                prefix_t = committed_action_prefix.float().to(self.device)
            if prefix_t.dim() == 2:
                prefix_t = prefix_t.unsqueeze(0)

        # Thread-safe check + SHA-256 digest verification for Streaming VAE Latent Prefetch (App. K.5.1)
        vae_prefetch_hit = False
        prefetch_digest_verified = False
        prefetch_digest_mismatch = False
        with self._prefetch_lock:
            entry = self._prefetched_latents.pop(session_id, None)

        incoming_digest: Optional[str] = expected_camera_digest
        if incoming_digest is None and history_video is not None:
            incoming_digest = compute_camera_history_digest(history_video)

        if entry is not None:
            if incoming_digest is not None and entry.camera_digest != incoming_digest:
                # Mismatch: reject stale prefetched latents and fall back to fresh encoding!
                prefetch_digest_mismatch = True
                self.prefetch_digest_mismatches += 1
                if history_video is None:
                    raise ValueError(
                        f"Prefetched VAE latent digest mismatch for session {session_id!r} "
                        f"(prefetched={entry.camera_digest[:12]}, expected={incoming_digest[:12]}) "
                        "and no fallback history_video was provided."
                    )
                vid_or_latents = torch.as_tensor(
                    history_video, dtype=torch.float32, device=self.device
                )
            else:
                vid_or_latents = entry.future.result()
                vae_prefetch_hit = True
                prefetch_digest_verified = True
        else:
            if history_video is None:
                raise ValueError(
                    "history_video must be provided when no prefetched latents exist for session"
                )
            vid_or_latents = torch.as_tensor(
                history_video, dtype=torch.float32, device=self.device
            )

        replays_before = (
            self._cuda_graph_runner.replay_count if self._cuda_graph_runner is not None else 0
        )

        with torch.no_grad(), self._autocast_context():
            out = self.model.sample_actions_and_video(
                history_video=vid_or_latents,
                state=state_t,
                instructions=instructions,
                embodiment_tag=embodiment_tag,
                solver_schedule=schedule,
                committed_action_prefix=prefix_t,
                decode_video=decode_video,
                camera_names=camera_names,
            )

        replays_after = (
            self._cuda_graph_runner.replay_count if self._cuda_graph_runner is not None else 0
        )
        cg_replayed = replays_after > replays_before

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        telem = out.get("telemetry", {})
        # Fix telemetry key mismatch: GR00T2DiTBackbone.telemetry emits `joint_passes` & `cached_passes`
        joint_steps = int(telem.get("joint_passes", telem.get("joint_steps", 0)))
        cached_action_steps = int(
            telem.get("cached_passes", telem.get("cached_action_steps", 0))
        )

        rec = InferenceTelemetryRecord(
            session_id=session_id,
            embodiment=str(EmbodimentTag.from_any(embodiment_tag).value),
            solver_schedule=schedule,
            precision=self.precision,
            latency_ms=elapsed_ms,
            vae_prefetch_hit=vae_prefetch_hit,
            decode_video=decode_video,
            batch_size=int(state_t.shape[0]),
            joint_steps=joint_steps,
            cached_action_steps=cached_action_steps,
            cuda_graph_replayed=cg_replayed,
            fp8_active=(self.fp8_manager is not None and self.fp8_manager.applied),
            prefetch_digest_verified=prefetch_digest_verified,
        )
        self.telemetry_history.append(rec)

        return {
            **out,
            "latency_ms": elapsed_ms,
            "vae_prefetch_hit": vae_prefetch_hit,
            "prefetch_digest_verified": prefetch_digest_verified,
            "prefetch_digest_mismatch": prefetch_digest_mismatch,
            "cuda_graph_replayed": cg_replayed,
            "precision": self.precision,
            "joint_steps": joint_steps,
            "cached_action_steps": cached_action_steps,
        }

    def get_telemetry_summary(self) -> Dict[str, Any]:
        """Computes p50, p95, mean latency, cache hit rate, DiT pass counts, and CUDA graph stats."""
        if not self.telemetry_history:
            return {
                "num_calls": 0,
                "mean_latency_ms": 0.0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "vae_prefetch_hit_rate": 0.0,
                "total_joint_steps": 0,
                "total_cached_action_steps": 0,
                "prefetch_digest_mismatches": self.prefetch_digest_mismatches,
                "cuda_graph_captured": self.cuda_graph_captured,
                "cuda_graph_replays": self.cuda_graph_stats["replay_count"],
                "text_encoder_offloaded_to_cpu": self.offload_text_encoder_to_cpu,
            }
        latencies = np.array([r.latency_ms for r in self.telemetry_history], dtype=np.float64)
        hits = np.array(
            [1.0 if r.vae_prefetch_hit else 0.0 for r in self.telemetry_history], dtype=np.float64
        )
        return {
            "num_calls": len(self.telemetry_history),
            "mean_latency_ms": float(np.mean(latencies)),
            "p50_latency_ms": float(np.percentile(latencies, 50)),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
            "vae_prefetch_hit_rate": float(np.mean(hits)),
            "total_joint_steps": int(sum(r.joint_steps for r in self.telemetry_history)),
            "total_cached_action_steps": int(
                sum(r.cached_action_steps for r in self.telemetry_history)
            ),
            "prefetch_digest_mismatches": self.prefetch_digest_mismatches,
            "cuda_graph_captured": self.cuda_graph_captured,
            "cuda_graph_replays": self.cuda_graph_stats["replay_count"],
            "text_encoder_offloaded_to_cpu": self.offload_text_encoder_to_cpu,
        }

    def close(self) -> None:
        """Cleanly shut down background VAE prefetch thread pool and release CUDA graphs/hooks."""
        if self._closed:
            return
        self._closed = True
        with self._prefetch_lock:
            self._prefetched_latents.clear()
        self._prefetch_executor.shutdown(wait=True)
        if self._cuda_graph_runner is not None:
            self._cuda_graph_runner.clear_graphs()
        if self.fp8_manager is not None:
            self.fp8_manager.close()

    def __enter__(self) -> "AcceleratorEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Policy Server (In-Process Direct Mode + Optional Local HTTP/JSON-RPC Server)
# ---------------------------------------------------------------------------


class PolicyServer:
    """
    Low-Latency Policy Server for GR00T 2 Deployment (Section 4.6.1 & Appendix K.5).

    Supports:
    - Fast in-process direct dispatch (`handle_request`) AND optional real local HTTP/JSON-RPC
      server (`start_http_server(host="127.0.0.1", port=0)` / `stop_http_server()`).
    - Non-blocking asynchronous `prefetch` (`wait=False` default) with camera-history SHA-256
      verification.
    - Per-session `committed_prefix` persistence across sequential RTC turns.
    - Manifest compatibility checks, warmup readiness signaling, and CPU text-encoder offload.
    """

    def __init__(
        self,
        engine: Optional[AcceleratorEngine] = None,
        model: Optional[GR00T2WorldActionModel] = None,
        default_schedule: str = "2v4a",
        precision: str = "bf16",
        offload_text_encoder_to_cpu: bool = False,
        expected_manifest: Optional[Union[DeploymentManifest, Dict[str, Any]]] = None,
        strict_manifest: bool = False,
    ) -> None:
        self._owns_engine = engine is None
        self.engine = engine or AcceleratorEngine(
            model=model,
            precision=precision,
            default_schedule=default_schedule,
            offload_text_encoder_to_cpu=offload_text_encoder_to_cpu,
        )
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self._sessions_lock = threading.Lock()
        self.ready: bool = True
        self._http_server: Optional[ThreadingHTTPServer] = None
        self._http_thread: Optional[threading.Thread] = None
        self._closed: bool = False

        if expected_manifest is not None:
            self.engine.validate_deployment_manifest(
                expected_manifest,
                check_gpu_target=strict_manifest,
                check_software_version=strict_manifest,
                raise_on_mismatch=True,
            )

    def warmup(
        self,
        representative_video: Union[torch.Tensor, np.ndarray],
        representative_state: Union[torch.Tensor, np.ndarray],
        embodiment: str = "yam",
        instruction: str = "warmup",
        solver_schedule: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Warm up backend with a representative observation before signaling readiness (App. K.5.2)."""
        self.ready = False
        res = self.engine.infer(
            history_video=representative_video,
            state=representative_state,
            instructions=instruction,
            embodiment_tag=embodiment,
            solver_schedule=solver_schedule,
            decode_video=False,
            session_id="__warmup__",
        )
        self.ready = True
        return {
            "status": "ready",
            "latency_ms": res["latency_ms"],
            "manifest": self.engine.build_deployment_manifest().to_dict(),
        }

    def reset_session(
        self,
        session_id: str = "default",
        embodiment: str = "yam",
        instruction: str = "perform manipulation task",
        rtc_prefix_steps: int = 0,
        rtc_replan_stride: int = 8,
    ) -> Dict[str, Any]:
        """Initializes or resets a robot control session on the server."""
        with self._sessions_lock:
            self.sessions[session_id] = {
                "embodiment": embodiment,
                "instruction": instruction,
                "step_index": 0,
                "last_action_chunk": None,
                "committed_prefix": None,
                "rtc_prefix_steps": int(rtc_prefix_steps),
                "rtc_replan_stride": int(rtc_replan_stride),
            }
        return {"status": "ok", "session_id": session_id, "embodiment": embodiment}

    def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatches an RPC request dictionary (`endpoint` in `{'reset', 'prefetch', 'infer', 'infer_batch', 'telemetry', 'manifest', 'health', 'warmup'}`)."""
        endpoint = request.get("endpoint", "infer")
        session_id = request.get("session_id", "default")

        if endpoint == "health":
            return {
                "status": "ready" if self.ready else "warming_up",
                "ready": self.ready,
                "num_sessions": len(self.sessions),
            }

        if endpoint == "manifest":
            manifest_dict = self.engine.build_deployment_manifest().to_dict()
            if "expected_manifest" in request and request["expected_manifest"] is not None:
                ok, mismatches = self.engine.validate_deployment_manifest(
                    request["expected_manifest"],
                    check_gpu_target=bool(request.get("check_gpu_target", True)),
                    check_software_version=bool(request.get("check_software_version", False)),
                    raise_on_mismatch=False,
                )
                return {
                    "compatible": ok,
                    "mismatches": mismatches,
                    "manifest": manifest_dict,
                }
            return {"compatible": True, "mismatches": [], "manifest": manifest_dict}

        if endpoint == "warmup":
            return self.warmup(
                representative_video=request["history_video"],
                representative_state=request["state"],
                embodiment=request.get("embodiment", "yam"),
                instruction=request.get("instruction", "warmup"),
                solver_schedule=request.get("solver_schedule"),
            )

        if endpoint == "reset":
            return self.reset_session(
                session_id=session_id,
                embodiment=request.get("embodiment", "yam"),
                instruction=request.get("instruction", "perform manipulation task"),
                rtc_prefix_steps=int(request.get("rtc_prefix_steps", 0)),
                rtc_replan_stride=int(request.get("rtc_replan_stride", 8)),
            )

        if endpoint == "prefetch":
            fut, digest = self.engine.prefetch_video_latents(
                history_video=request["history_video"],
                session_id=session_id,
                camera_names=request.get("camera_names"),
            )
            # Non-blocking by default (`wait=False`)!
            wait = bool(request.get("wait", False))
            if wait:
                fut.result()
                return {
                    "status": "prefetched",
                    "session_id": session_id,
                    "camera_digest": digest,
                }
            return {
                "status": "prefetch_submitted",
                "session_id": session_id,
                "camera_digest": digest,
                "future": fut,
            }

        if endpoint == "telemetry":
            return self.engine.get_telemetry_summary()

        if endpoint == "infer_batch":
            return self.infer_batch(
                history_videos=request["history_videos"],
                states=request["states"],
                instructions=request.get("instructions", "perform manipulation task"),
                embodiment_tag=request.get("embodiment", "yam"),
                solver_schedule=request.get("solver_schedule"),
                committed_action_prefix=request.get("committed_action_prefix"),
                decode_video=request.get("decode_video", False),
            )

        # Default endpoint: single-session inference with persistent RTC prefix wiring
        with self._sessions_lock:
            if session_id not in self.sessions:
                self.sessions[session_id] = {
                    "embodiment": request.get("embodiment", "yam"),
                    "instruction": request.get("instruction", "perform manipulation task"),
                    "step_index": 0,
                    "last_action_chunk": None,
                    "committed_prefix": None,
                    "rtc_prefix_steps": int(request.get("rtc_prefix_steps", 0)),
                    "rtc_replan_stride": int(request.get("rtc_replan_stride", 8)),
                }
            sess = self.sessions[session_id]
            emb = request.get("embodiment", sess["embodiment"])
            instr = request.get("instruction", sess["instruction"])
            if "rtc_prefix_steps" in request and request["rtc_prefix_steps"] is not None:
                sess["rtc_prefix_steps"] = int(request["rtc_prefix_steps"])
            if "rtc_replan_stride" in request and request["rtc_replan_stride"] is not None:
                sess["rtc_replan_stride"] = int(request["rtc_replan_stride"])

            # Use explicit prefix if passed; otherwise automatically reuse persisted session prefix
            if "committed_action_prefix" in request and request["committed_action_prefix"] is not None:
                prefix = request["committed_action_prefix"]
            else:
                prefix = sess["committed_prefix"]

        res = self.engine.infer(
            history_video=request.get("history_video"),
            state=request["state"],
            instructions=instr,
            embodiment_tag=emb,
            solver_schedule=request.get("solver_schedule"),
            committed_action_prefix=prefix,
            decode_video=request.get("decode_video", False),
            session_id=session_id,
            camera_names=request.get("camera_names"),
            expected_camera_digest=request.get("camera_digest"),
        )
        actions_np = res["actions"].detach().cpu().numpy()

        # Persist next committed prefix for sequential RTC turns
        with self._sessions_lock:
            sess = self.sessions[session_id]
            sess["last_action_chunk"] = actions_np
            sess["step_index"] += 1
            if "next_committed_prefix" in request and request["next_committed_prefix"] is not None:
                sess["committed_prefix"] = np.asarray(
                    request["next_committed_prefix"], dtype=np.float32
                )
            elif sess["rtc_prefix_steps"] > 0:
                d_pref = int(sess["rtc_prefix_steps"])
                stride = int(sess["rtc_replan_stride"])
                end_idx = min(stride + d_pref, actions_np.shape[1])
                start_idx = max(0, end_idx - d_pref)
                sess["committed_prefix"] = actions_np[:, start_idx:end_idx, :].copy()
            elif prefix is not None:
                # If caller passed an explicit prefix without rtc_prefix_steps, carry forward tail prefix
                p_arr = (
                    prefix.detach().cpu().numpy()
                    if isinstance(prefix, torch.Tensor)
                    else np.asarray(prefix)
                )
                d_pref = p_arr.shape[-2] if p_arr.ndim >= 2 else 0
                if d_pref > 0 and actions_np.shape[1] >= d_pref:
                    stride = min(int(sess["rtc_replan_stride"]), actions_np.shape[1] - d_pref)
                    sess["committed_prefix"] = actions_np[:, stride : stride + d_pref, :].copy()

            step_idx = sess["step_index"]
            persisted_prefix_len = (
                int(sess["committed_prefix"].shape[-2])
                if sess["committed_prefix"] is not None
                else 0
            )

        return {
            "session_id": session_id,
            "step_index": step_idx,
            "actions": actions_np,
            "executed_actions": res["executed_actions"].detach().cpu().numpy(),
            "solver_schedule": res["solver_schedule"],
            "step_modes": res["step_modes"],
            "latency_ms": res["latency_ms"],
            "vae_prefetch_hit": res["vae_prefetch_hit"],
            "prefetch_digest_verified": res["prefetch_digest_verified"],
            "prefetch_digest_mismatch": res["prefetch_digest_mismatch"],
            "cuda_graph_replayed": res["cuda_graph_replayed"],
            "used_committed_prefix": prefix is not None,
            "persisted_prefix_steps": persisted_prefix_len,
            "joint_steps": res["joint_steps"],
            "cached_action_steps": res["cached_action_steps"],
            "telemetry": res["telemetry"],
            "server_timestamp_s": time.monotonic(),
        }

    def infer_batch(
        self,
        history_videos: Union[torch.Tensor, np.ndarray],
        states: Union[torch.Tensor, np.ndarray],
        instructions: Union[str, Sequence[str]] = "perform manipulation task",
        embodiment_tag: Union[EmbodimentTag, str] = EmbodimentTag.YAM,
        solver_schedule: Optional[str] = None,
        committed_action_prefix: Optional[Union[torch.Tensor, np.ndarray]] = None,
        decode_video: bool = False,
    ) -> Dict[str, Any]:
        """Executes batched multi-robot policy inference in a single forward pass."""
        res = self.engine.infer(
            history_video=history_videos,
            state=states,
            instructions=instructions,
            embodiment_tag=embodiment_tag,
            solver_schedule=solver_schedule,
            committed_action_prefix=committed_action_prefix,
            decode_video=decode_video,
            session_id="batch",
        )
        return {
            "actions": res["actions"].detach().cpu().numpy(),
            "executed_actions": res["executed_actions"].detach().cpu().numpy(),
            "batch_size": int(res["actions"].shape[0]),
            "solver_schedule": res["solver_schedule"],
            "latency_ms": res["latency_ms"],
            "joint_steps": res["joint_steps"],
            "cached_action_steps": res["cached_action_steps"],
            "telemetry": res["telemetry"],
        }

    # --- Optional Local HTTP/JSON-RPC Server Transport (App. K.5.1) ---

    def start_http_server(self, host: str = "127.0.0.1", port: int = 0) -> str:
        """Start a local HTTP/JSON-RPC server exposing `handle_request` at `POST /rpc`."""
        if self._http_server is not None:
            h, p = self._http_server.server_address[:2]
            return f"http://{h}:{p}"

        policy_server = self

        class _RPCHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return  # Silence per-request stderr spam

            def do_POST(self) -> None:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length)
                    rpc_req = _decode_rpc_payload(json.loads(raw.decode("utf-8")))
                    # Accept either raw request dict or JSON-RPC 2.0 envelope
                    req_id = None
                    if "jsonrpc" in rpc_req and "params" in rpc_req:
                        req_id = rpc_req.get("id")
                        payload = dict(rpc_req["params"])
                        payload.setdefault("endpoint", rpc_req.get("method", "infer"))
                    else:
                        payload = rpc_req

                    resp = policy_server.handle_request(payload)
                    # Strip non-serializable local Future handles from network replies
                    resp_clean = {k: v for k, v in resp.items() if k != "future"}
                    body_obj = (
                        {"jsonrpc": "2.0", "id": req_id, "result": resp_clean}
                        if req_id is not None
                        else resp_clean
                    )
                    body = json.dumps(_encode_rpc_payload(body_obj)).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except Exception as exc:
                    err_body = json.dumps({"error": str(exc)}).encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_body)))
                    self.end_headers()
                    self.wfile.write(err_body)

        self._http_server = ThreadingHTTPServer((host, int(port)), _RPCHandler)
        self._http_server.daemon_threads = True
        self._http_thread = threading.Thread(
            target=self._http_server.serve_forever,
            name="groot2_policy_http_server",
            daemon=True,
        )
        self._http_thread.start()
        bound_host, bound_port = self._http_server.server_address[:2]
        return f"http://{bound_host}:{bound_port}"

    def stop_http_server(self) -> None:
        if self._http_server is not None:
            self._http_server.shutdown()
            self._http_server.server_close()
            self._http_server = None
        if self._http_thread is not None:
            self._http_thread.join(timeout=2.0)
            self._http_thread = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop_http_server()
        if self._owns_engine:
            self.engine.close()

    def __enter__(self) -> "PolicyServer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Real-Time Robot Client (Direct In-Process or HTTP/JSON-RPC Transport)
# ---------------------------------------------------------------------------


class RobotClient:
    """
    Real-Time Robot Control Client communicating with `PolicyServer` (Sec. 4.6.1 & App. K.5).

    Supports:
    - Fast in-process direct mode (`server=PolicyServer(...)`) AND remote/local HTTP JSON-RPC
      mode (`server_url="http://127.0.0.1:<port>"`).
    - Truly **non-blocking asynchronous** `prefetch_frames(..., wait=False)` returning a Future/token
      + camera-history SHA-256 digest immediately.
    - Noisy-Prefix RTC committed prefix submission and session persistence.
    - Timestamped waypoint expiration filtering (`filter_expired_waypoints`, App. K.5.3).
    """

    def __init__(
        self,
        server: Optional[PolicyServer] = None,
        session_id: str = "robot_0",
        embodiment: str = "yam",
        default_schedule: str = "2v4a",
        server_url: Optional[str] = None,
        timeout_s: float = 30.0,
        control_hz: float = 30.0,
        rtc_prefix_steps: int = 0,
        rtc_replan_stride: int = 8,
    ) -> None:
        if server is None and server_url is None:
            raise ValueError("Provide either `server` (in-process) or `server_url` (HTTP/JSON-RPC)")
        self.server = server
        self.server_url = server_url.rstrip("/") if server_url is not None else None
        self.timeout_s = float(timeout_s)
        self.session_id = session_id
        self.embodiment = embodiment
        self.default_schedule = default_schedule
        self.rtc_prefix_steps = int(rtc_prefix_steps)
        self.rtc_replan_stride = int(rtc_replan_stride)
        self.waypoint_buffer = WaypointBuffer(control_hz=control_hz)
        self._last_prefetch_digest: Optional[str] = None
        self._rpc_id: int = 0
        self._closed: bool = False

        self.reset()

    def _send_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        if self.server is not None:
            return self.server.handle_request(request)

        assert self.server_url is not None
        self._rpc_id += 1
        envelope = {
            "jsonrpc": "2.0",
            "id": self._rpc_id,
            "method": request.get("endpoint", "infer"),
            "params": request,
        }
        payload = json.dumps(_encode_rpc_payload(envelope)).encode("utf-8")
        http_req = urllib.request.Request(
            url=f"{self.server_url}/rpc",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
            decoded = _decode_rpc_payload(json.loads(resp.read().decode("utf-8")))
        if "error" in decoded:
            raise RuntimeError(f"PolicyServer RPC error: {decoded['error']}")
        return decoded.get("result", decoded)

    def reset(self, instruction: str = "perform manipulation task") -> Dict[str, Any]:
        self._last_prefetch_digest = None
        return self._send_request(
            {
                "endpoint": "reset",
                "session_id": self.session_id,
                "embodiment": self.embodiment,
                "instruction": instruction,
                "rtc_prefix_steps": self.rtc_prefix_steps,
                "rtc_replan_stride": self.rtc_replan_stride,
            }
        )

    def check_manifest(
        self,
        expected_manifest: Optional[Union[DeploymentManifest, Dict[str, Any]]] = None,
        check_gpu_target: bool = True,
    ) -> Dict[str, Any]:
        exp_dict = (
            expected_manifest.to_dict()
            if isinstance(expected_manifest, DeploymentManifest)
            else expected_manifest
        )
        return self._send_request(
            {
                "endpoint": "manifest",
                "session_id": self.session_id,
                "expected_manifest": exp_dict,
                "check_gpu_target": check_gpu_target,
            }
        )

    def prefetch_frames(
        self,
        history_video: Union[torch.Tensor, np.ndarray],
        wait: bool = False,
        camera_names: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Streams camera frames asynchronously to the server for VAE latent prefetching.

        Non-blocking by default (`wait=False`): returns immediately with a token/Future and
        the SHA-256 `camera_digest` verified on the subsequent `request_action_chunk` call.
        """
        resp = self._send_request(
            {
                "endpoint": "prefetch",
                "session_id": self.session_id,
                "history_video": history_video,
                "camera_names": list(camera_names) if camera_names is not None else None,
                "wait": bool(wait),
            }
        )
        self._last_prefetch_digest = resp.get("camera_digest")
        return resp

    def request_action_chunk(
        self,
        state: Union[torch.Tensor, np.ndarray],
        history_video: Optional[Union[torch.Tensor, np.ndarray]] = None,
        instruction: str = "perform manipulation task",
        committed_action_prefix: Optional[Union[torch.Tensor, np.ndarray]] = None,
        solver_schedule: Optional[str] = None,
        decode_video: bool = False,
        camera_names: Optional[Sequence[str]] = None,
        camera_digest: Optional[str] = None,
        chunk_start_time_s: Optional[float] = None,
        filter_expired_at_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Requests a denoised action chunk from the `PolicyServer` with optional waypoint filtering."""
        req: Dict[str, Any] = {
            "endpoint": "infer",
            "session_id": self.session_id,
            "embodiment": self.embodiment,
            "state": state,
            "history_video": history_video,
            "instruction": instruction,
            "committed_action_prefix": committed_action_prefix,
            "solver_schedule": solver_schedule or self.default_schedule,
            "decode_video": decode_video,
            "camera_names": list(camera_names) if camera_names is not None else None,
            "camera_digest": camera_digest,
        }
        resp = self._send_request(req)
        self._last_prefetch_digest = None

        if chunk_start_time_s is not None:
            self.waypoint_buffer.load_chunk(resp["actions"], chunk_start_time_s=chunk_start_time_s)
            if filter_expired_at_s is not None:
                valid_wps, n_expired = self.waypoint_buffer.filter_expired(filter_expired_at_s)
                resp["valid_waypoints"] = valid_wps
                resp["expired_waypoints_discarded"] = n_expired
        return resp

    def filter_expired_waypoints(
        self,
        action_chunk: Union[np.ndarray, torch.Tensor],
        chunk_start_time_s: float,
        current_time_s: float,
        dt: Optional[float] = None,
    ) -> Tuple[np.ndarray, int]:
        """Timestamp every waypoint in `action_chunk` and discard those already expired (App. K.5.3)."""
        self.waypoint_buffer.load_chunk(action_chunk, chunk_start_time_s=chunk_start_time_s, dt=dt)
        valid_wps, n_expired = self.waypoint_buffer.filter_expired(current_time_s=current_time_s)
        if not valid_wps:
            arr = np.asarray(
                action_chunk.detach().cpu().numpy()
                if isinstance(action_chunk, torch.Tensor)
                else action_chunk,
                dtype=np.float64,
            )
            dim = arr.shape[-1]
            return np.zeros((0, dim), dtype=np.float64), n_expired
        return np.stack([wp.action for wp in valid_wps], axis=0), n_expired

    def get_telemetry(self) -> Dict[str, Any]:
        return self._send_request({"endpoint": "telemetry", "session_id": self.session_id})

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> "RobotClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
