"""Model and Embodiment Configuration for NVIDIA GR00T 2 & GR00T 2 Turbo."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, Union


class EmbodimentTag(str, Enum):
    """Canonical embodiment tags supported by the GR00T 2 World-Action Model."""

    YAM = "yam"
    DEXTER = "dexter"
    DEXUMI = "dexumi"
    G1 = "g1"
    DROID = "droid"
    HUMAN_1M = "human_1m"
    ROBOCASA = "robocasa"
    DREAMDOJO = "dreamdojo"

    @classmethod
    def from_any(cls, value: Union["EmbodimentTag", str]) -> "EmbodimentTag":
        if isinstance(value, cls):
            return value
        norm = str(value).strip().lower()
        alias_map = {
            "human": cls.HUMAN_1M,
            "human1m": cls.HUMAN_1M,
            "human_1m": cls.HUMAN_1M,
            "unitree_g1": cls.G1,
            "sharpa": cls.DEXTER,
            "tianji_sharpa": cls.DEXTER,
            "umi": cls.YAM,
        }
        if norm in alias_map:
            return alias_map[norm]
        for member in cls:
            if member.value == norm or member.name.lower() == norm:
                return member
        raise ValueError(f"Unknown EmbodimentTag: {value!r}")


@dataclass(frozen=True)
class EmbodimentSpec:
    """Hardware & action-space specification for a single robot/human embodiment."""

    tag: EmbodimentTag
    state_dim: int
    action_dim: int
    action_horizon: int
    control_hz: float
    num_cameras: int
    camera_names: Tuple[str, ...]
    executed_horizon: int = 30
    scene_camera: str = "top"
    description: str = ""

    @property
    def chunk_duration_sec(self) -> float:
        return float(self.action_horizon) / float(self.control_hz)


DEFAULT_EMBODIMENT_SPECS: Dict[EmbodimentTag, EmbodimentSpec] = {
    EmbodimentTag.YAM: EmbodimentSpec(
        tag=EmbodimentTag.YAM,
        state_dim=32,
        action_dim=32,
        action_horizon=48,
        control_hz=30.0,
        num_cameras=3,
        camera_names=("top", "left_wrist", "right_wrist"),
        executed_horizon=30,
        scene_camera="top",
        description="YAM Bimanual Parallel-Jaw Gripper Robot (20D EE pose+gripper + 12D joints)",
    ),
    EmbodimentTag.DEXTER: EmbodimentSpec(
        tag=EmbodimentTag.DEXTER,
        state_dim=62,
        action_dim=62,
        action_horizon=48,
        control_hz=30.0,
        num_cameras=3,
        camera_names=("head", "left_wrist", "right_wrist"),
        executed_horizon=30,
        scene_camera="head",
        description="Dexter Bimanual 7-DoF Tianji Arms + 2x22-DoF Sharpa Dexterous Hands",
    ),
    EmbodimentTag.DEXUMI: EmbodimentSpec(
        tag=EmbodimentTag.DEXUMI,
        state_dim=46,
        action_dim=46,
        action_horizon=40,
        control_hz=22.5,
        num_cameras=3,
        camera_names=("head", "left_wrist", "right_wrist"),
        executed_horizon=24,
        scene_camera="head",
        description="DexUMI Wearable Force-Compliant Exoskeleton / 16-DoF XHAND1 + Torques",
    ),
    EmbodimentTag.G1: EmbodimentSpec(
        tag=EmbodimentTag.G1,
        state_dim=64,
        action_dim=64,
        action_horizon=80,
        control_hz=50.0,
        num_cameras=3,
        camera_names=("head", "left_wrist", "right_wrist"),
        executed_horizon=50,
        scene_camera="head",
        description="Unitree G1 Humanoid Whole-Body Loco-Manipulation (SONIC Latents @ 50Hz)",
    ),
    EmbodimentTag.DROID: EmbodimentSpec(
        tag=EmbodimentTag.DROID,
        state_dim=8,
        action_dim=8,
        action_horizon=16,
        control_hz=15.0,
        num_cameras=3,
        camera_names=("ext1", "ext2", "wrist"),
        executed_horizon=10,
        scene_camera="ext1",
        description="Franka DROID Single-Arm Tabletop Manipulation",
    ),
    EmbodimentTag.HUMAN_1M: EmbodimentSpec(
        tag=EmbodimentTag.HUMAN_1M,
        state_dim=62,
        action_dim=62,
        action_horizon=48,
        control_hz=30.0,
        num_cameras=1,
        camera_names=("head",),
        executed_horizon=30,
        scene_camera="head",
        description="Egocentric Human-1M Video & 3D Hand/Head SLAM Tracking",
    ),
    EmbodimentTag.ROBOCASA: EmbodimentSpec(
        tag=EmbodimentTag.ROBOCASA,
        state_dim=32,
        action_dim=32,
        action_horizon=48,
        control_hz=20.0,
        num_cameras=3,
        camera_names=("head", "left_wrist", "right_wrist"),
        executed_horizon=24,
        scene_camera="head",
        description="RoboCasa365 Bimanual Kitchen Manipulation Benchmark",
    ),
    EmbodimentTag.DREAMDOJO: EmbodimentSpec(
        tag=EmbodimentTag.DREAMDOJO,
        state_dim=32,
        action_dim=32,
        action_horizon=48,
        control_hz=30.0,
        num_cameras=4,
        camera_names=("top", "left_wrist", "right_wrist", "bottom"),
        executed_horizon=30,
        scene_camera="top",
        description="DreamDojo Action-Conditioned Multi-View Neural World Simulator",
    ),
}


def get_embodiment_spec(tag: Union[EmbodimentTag, str]) -> EmbodimentSpec:
    """Look up the EmbodimentSpec for a given EmbodimentTag or string name."""
    resolved = EmbodimentTag.from_any(tag)
    return DEFAULT_EMBODIMENT_SPECS[resolved]


@dataclass
class GR00T2Config:
    """Master configuration for GR00T 2 (Wan 2.1 VAE) and GR00T 2 Turbo (Wan 2.2 VAE)."""

    variant: str = "standard"  # "standard" (Wan 2.1, 8x8 -> 280 tokens) or "turbo" (Wan 2.2, 16x16 -> 70 tokens)
    scale: str = "2B"  # "2B", "small", "tiny", "debug"

    # DiT Backbone (Cosmos-Predict2.5-2B architecture defaults)
    hidden_dim: int = 2048
    num_layers: int = 28
    num_heads: int = 16
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    layer_norm_eps: float = 1e-6

    # Video VAE & Tokenization specifications
    image_height: int = 224
    image_width: int = 320
    image_channels: int = 3
    num_history_frames: int = 5  # 0.8s history @ 5 fps
    num_future_frames: int = 4  # Future frames predicted per control step
    max_cameras: int = 4
    vae_latent_channels: int = 16
    vae_temporal_compression: int = 4
    vae_spatial_compression: int = 8  # 8 for Wan 2.1 Standard, 16 for Wan 2.2 Turbo
    patch_size: Tuple[int, int] = (2, 2)
    vae_base_channels: int = 32
    vae_checkpoint_path: Optional[str] = None

    # Cosmos-Reason1 Text Encoder specifications
    text_dim: int = 2048
    max_text_len: int = 64
    vocab_size: int = 32768
    text_encoder_layers: int = 2
    text_encoder_heads: int = 8
    hf_text_model_name: Optional[str] = None
    enable_instruction_cache: bool = True

    # Embodiment-Specific State/Action MLPs
    mlp_mid_dim: int = 1024
    max_action_horizon: int = 128
    embodiment_specs: Dict[EmbodimentTag, EmbodimentSpec] = field(
        default_factory=lambda: dict(DEFAULT_EMBODIMENT_SPECS)
    )

    # Flow Matching & Solver Schedules
    lambda_video: float = 1.0
    lambda_action: float = 1.0
    default_solver_schedule: str = "2v4a"  # "4v4a", "2v4a", "1v2a"
    rtc_noise_std: float = 0.1

    # LoRA Post-Training (Sec. A.3)
    lora_rank: int = 32
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0

    def __post_init__(self) -> None:
        self.variant = self.variant.strip().lower()
        if self.variant not in ("standard", "turbo"):
            raise ValueError(f"variant must be 'standard' or 'turbo', got {self.variant!r}")
        if self.variant == "turbo":
            self.vae_spatial_compression = 16
            if self.default_solver_schedule == "2v4a":
                self.default_solver_schedule = "1v2a"
        else:
            self.vae_spatial_compression = 8

        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})"
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_dim // self.num_heads

    @property
    def ffn_hidden_dim(self) -> int:
        return int(self.hidden_dim * self.mlp_ratio)

    @property
    def latent_height(self) -> int:
        return self.image_height // self.vae_spatial_compression

    @property
    def latent_width(self) -> int:
        return self.image_width // self.vae_spatial_compression

    @property
    def patch_grid_height(self) -> int:
        return self.latent_height // self.patch_size[0]

    @property
    def patch_grid_width(self) -> int:
        return self.latent_width // self.patch_size[1]

    @property
    def tokens_per_latent_frame_per_camera(self) -> int:
        """Returns 280 for GR00T 2 Standard (Wan 2.1) and 70 for GR00T 2 Turbo (Wan 2.2)."""
        return self.patch_grid_height * self.patch_grid_width

    @property
    def patch_dim(self) -> int:
        return self.vae_latent_channels * self.patch_size[0] * self.patch_size[1]

    @classmethod
    def from_preset(
        cls,
        preset: str = "2B",
        variant: str = "standard",
        **kwargs,
    ) -> "GR00T2Config":
        """Create a GR00T2Config from a scale preset ('2B', 'small', 'tiny', 'debug')."""
        norm = preset.strip().lower()
        if norm in ("turbo", "2b_turbo", "turbo_2b"):
            variant = "turbo"
            norm = "2b"
        elif norm in ("tiny_turbo", "turbo_tiny"):
            variant = "turbo"
            norm = "tiny"
        elif norm in ("debug_turbo", "turbo_debug"):
            variant = "turbo"
            norm = "debug"

        presets = {
            "2b": dict(
                scale="2B",
                hidden_dim=2048,
                num_layers=28,
                num_heads=16,
                mlp_mid_dim=1024,
                text_dim=2048,
                vae_base_channels=32,
            ),
            "small": dict(
                scale="small",
                hidden_dim=512,
                num_layers=8,
                num_heads=8,
                mlp_mid_dim=512,
                text_dim=512,
                vae_base_channels=16,
            ),
            "tiny": dict(
                scale="tiny",
                hidden_dim=256,
                num_layers=4,
                num_heads=8,
                mlp_mid_dim=256,
                text_dim=256,
                vae_base_channels=16,
            ),
            "debug": dict(
                scale="debug",
                hidden_dim=128,
                num_layers=2,
                num_heads=4,
                mlp_mid_dim=128,
                text_dim=128,
                vae_base_channels=8,
            ),
        }
        if norm not in presets:
            raise ValueError(f"Unknown preset {preset!r}. Choose from {list(presets.keys())}")
        params = dict(presets[norm])
        params["variant"] = variant
        params.update(kwargs)
        return cls(**params)

    @classmethod
    def standard_2b(cls, **kwargs) -> "GR00T2Config":
        return cls.from_preset("2B", variant="standard", **kwargs)

    @classmethod
    def turbo_2b(cls, **kwargs) -> "GR00T2Config":
        return cls.from_preset("2B", variant="turbo", **kwargs)

    @classmethod
    def tiny(cls, variant: str = "standard", **kwargs) -> "GR00T2Config":
        return cls.from_preset("tiny", variant=variant, **kwargs)

    @classmethod
    def debug(cls, variant: str = "standard", **kwargs) -> "GR00T2Config":
        return cls.from_preset("debug", variant=variant, **kwargs)
