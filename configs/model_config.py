"""Model and Embodiment Configuration for NVIDIA GR00T 2 & GR00T 2 Turbo.

Matches the GR00T 2 whitepaper (Sec. 2, Sec. 4.1, Sec. 4.6, App. A/B/C/E/F/I/K) and
NVIDIA Cosmos-Predict2.5-2B (`MinimalV1LVGDiT` + Wan 2.1 / Wan 2.2 Video VAE + Cosmos-Reason1-7B).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml


class EmbodimentTag(str, Enum):
    """Canonical embodiment tags supported by the GR00T 2 World-Action Model."""

    YAM = "yam"
    UMI_GRIPPER = "umi_gripper"
    DEXTER = "dexter"
    DEXUMI = "dexumi"
    WUJI = "wuji"
    G1 = "g1"
    UNITREE_G1 = "g1"  # Canonical Enum alias -> EmbodimentTag.G1
    DROID = "droid"
    FRANKA_DROID = "droid"  # Canonical Enum alias -> EmbodimentTag.DROID
    HUMAN_1M = "human_1m"
    ROBOCASA = "robocasa"
    DREAMDOJO = "dreamdojo"
    BRIDGE_WIDOWX = "bridge_widowx"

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
            "g1_sonic": cls.G1,
            "sharpa": cls.DEXTER,
            "tianji_sharpa": cls.DEXTER,
            "wuji": cls.WUJI,
            "tianji_wuji": cls.WUJI,
            "umi": cls.UMI_GRIPPER,
            "umi_gripper": cls.UMI_GRIPPER,
            "gripper_umi": cls.UMI_GRIPPER,
            "umi_yam": cls.YAM,
            "franka": cls.DROID,
            "franka_droid": cls.DROID,
            "franka_panda": cls.DROID,
            "xhand": cls.DEXUMI,
            "xhand1": cls.DEXUMI,
            "bridge": cls.BRIDGE_WIDOWX,
            "bridge_v2": cls.BRIDGE_WIDOWX,
            "bridgev2": cls.BRIDGE_WIDOWX,
            "widowx": cls.BRIDGE_WIDOWX,
            "bridge_widowx": cls.BRIDGE_WIDOWX,
        }
        if norm in alias_map:
            return alias_map[norm]
        for name, member in cls.__members__.items():
            if member.value == norm or name.lower() == norm:
                return member
        raise ValueError(f"Unknown EmbodimentTag: {value!r}")


@dataclass(frozen=True)
class EmbodimentSpec:
    """Hardware & canonical state/action schema specification for a single embodiment."""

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
    gripper_indices: Tuple[int, ...] = ()
    field_layout: Tuple[Tuple[str, int, int], ...] = ()
    dreamdojo_action_dim: Optional[int] = None
    shared_head_tag: Optional[str] = None

    @property
    def chunk_duration_sec(self) -> float:
        return float(self.action_horizon) / float(self.control_hz)

    def get_slice(self, field_name: str) -> slice:
        """Look up the canonical slice for a named state/action field."""
        for name, start, end in self.field_layout:
            if name == field_name:
                return slice(start, end)
        raise KeyError(f"Field {field_name!r} not found in {self.tag.value} layout: {self.field_layout}")


DEFAULT_EMBODIMENT_SPECS: Dict[EmbodimentTag, EmbodimentSpec] = {
    EmbodimentTag.YAM: EmbodimentSpec(
        tag=EmbodimentTag.YAM,
        state_dim=32,
        action_dim=32,
        action_horizon=48,
        control_hz=30.0,
        num_cameras=4,
        camera_names=("top", "bottom", "left_wrist", "right_wrist"),
        executed_horizon=30,
        scene_camera="top",
        gripper_indices=(9, 19),
        field_layout=(
            ("left_pos", 0, 3),
            ("left_rot6d", 3, 9),
            ("left_gripper", 9, 10),
            ("right_pos", 10, 13),
            ("right_rot6d", 13, 19),
            ("right_gripper", 19, 20),
            ("left_joints", 20, 26),
            ("right_joints", 26, 32),
        ),
        dreamdojo_action_dim=32,
        description=(
            "YAM Bimanual 6-DoF Arms + Parallel Grippers: "
            "32-D = [L_pos(3), L_rot6d(6), L_grip(1), R_pos(3), R_rot6d(6), R_grip(1), "
            "L_joints(6), R_joints(6)] (grippers at 9, 19; first 20 dims = bimanual EE+grip)"
        ),
    ),
    EmbodimentTag.UMI_GRIPPER: EmbodimentSpec(
        tag=EmbodimentTag.UMI_GRIPPER,
        state_dim=20,
        action_dim=20,
        action_horizon=48,
        control_hz=30.0,
        num_cameras=4,
        camera_names=("head", "bottom", "left_wrist", "right_wrist"),
        executed_horizon=30,
        scene_camera="head",
        gripper_indices=(9, 19),
        field_layout=(
            ("left_pos", 0, 3),
            ("left_rot6d", 3, 9),
            ("left_gripper", 9, 10),
            ("right_pos", 10, 13),
            ("right_rot6d", 13, 19),
            ("right_gripper", 19, 20),
        ),
        shared_head_tag="yam",
        description=(
            "GEAR Handheld Gripper UMI: 20-D matching first 20 dims of YAM "
            "[L_pos(3), L_rot6d(6), L_grip(1), R_pos(3), R_rot6d(6), R_grip(1)] (grippers at 9, 19)"
        ),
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
        field_layout=(
            ("left_wrist_pos", 0, 3),
            ("left_wrist_rot6d", 3, 9),
            ("right_wrist_pos", 9, 12),
            ("right_wrist_rot6d", 12, 18),
            ("left_sharpa_joints", 18, 40),
            ("right_sharpa_joints", 40, 62),
        ),
        description=(
            "Dexter (Tianji 7-DoF Arms + 2x22-DoF Sharpa Wave Hands, App. B.1.3): "
            "62-D = [L_wrist_pos(3), L_wrist_rot6d(6), R_wrist_pos(3), R_wrist_rot6d(6), "
            "L_sharpa(22), R_sharpa(22)] (no arm joints in policy schema)"
        ),
    ),
    EmbodimentTag.DEXUMI: EmbodimentSpec(
        tag=EmbodimentTag.DEXUMI,
        state_dim=34,
        action_dim=50,
        action_horizon=40,
        control_hz=22.5,
        num_cameras=3,
        camera_names=("head", "left_wrist", "right_wrist"),
        executed_horizon=24,
        scene_camera="head",
        field_layout=(
            ("left_wrist_pos", 0, 3),
            ("left_wrist_rot6d", 3, 9),
            ("right_wrist_pos", 9, 12),
            ("right_wrist_rot6d", 12, 18),
            ("xhand1_joints", 18, 34),
            ("xhand1_torques", 34, 50),
        ),
        description=(
            "DexUMI Exoskeleton / Tianji + 16-DoF XHAND1 Pro-U (App. B.3, E.4-E.5): "
            "state=34-D (18-D wrists + 16-D XHAND1 joints), "
            "action=50-D (18-D wrists + 16-D XHAND1 joints + 16-D joint torques)"
        ),
    ),
    EmbodimentTag.WUJI: EmbodimentSpec(
        tag=EmbodimentTag.WUJI,
        state_dim=58,
        action_dim=58,
        action_horizon=48,
        control_hz=30.0,
        num_cameras=3,
        camera_names=("head", "left_wrist", "right_wrist"),
        executed_horizon=30,
        scene_camera="head",
        field_layout=(
            ("left_wrist_pos", 0, 3),
            ("left_wrist_rot6d", 3, 9),
            ("right_wrist_pos", 9, 12),
            ("right_wrist_rot6d", 12, 18),
            ("left_wuji_joints", 18, 38),
            ("right_wuji_joints", 38, 58),
        ),
        description=(
            "Wuji (Tianji 7-DoF Arms + 2x20-DoF Wuji Dexterous Hands, Tab. 11): "
            "58-D = [18-D bimanual wrists + 2x20-D Wuji hands]"
        ),
    ),
    EmbodimentTag.G1: EmbodimentSpec(
        tag=EmbodimentTag.G1,
        state_dim=31,
        action_dim=66,
        action_horizon=80,
        control_hz=50.0,
        num_cameras=3,
        camera_names=("head", "left_wrist", "right_wrist"),
        executed_horizon=50,
        scene_camera="head",
        gripper_indices=(64, 65),
        field_layout=(
            ("sonic_latent", 0, 64),
            ("left_gripper", 64, 65),
            ("right_gripper", 65, 66),
        ),
        description=(
            "Unitree G1 Humanoid + SONIC Whole-Body Controller (App. H.1, I.1): "
            "state=31-D (29 body joints + 2 grippers), "
            "action=66-D (64-D SONIC latent + 2-D grippers bypassing SONIC) @ 50Hz"
        ),
    ),
    EmbodimentTag.DROID: EmbodimentSpec(
        tag=EmbodimentTag.DROID,
        state_dim=14,
        action_dim=14,
        action_horizon=48,
        control_hz=30.0,
        num_cameras=3,
        camera_names=("ext1", "ext2", "wrist"),
        executed_horizon=30,
        scene_camera="ext1",
        gripper_indices=(13,),
        field_layout=(
            ("ee_pos", 0, 3),
            ("ee_rot", 3, 6),
            ("arm_joints", 6, 13),
            ("gripper", 13, 14),
        ),
        dreamdojo_action_dim=8,
        description=(
            "Franka Panda DROID Tabletop Manipulation (Tab. 11, App. F.5): "
            "14-D state/action @ 30Hz (with 8-D DreamDojo neural-sim view)"
        ),
    ),
    EmbodimentTag.HUMAN_1M: EmbodimentSpec(
        tag=EmbodimentTag.HUMAN_1M,
        state_dim=132,
        action_dim=132,
        action_horizon=48,
        control_hz=30.0,
        num_cameras=1,
        camera_names=("head",),
        executed_horizon=30,
        scene_camera="head",
        field_layout=(
            ("left_hand_keypoints_3d", 0, 63),
            ("right_hand_keypoints_3d", 63, 126),
            ("head_slam_pose_6d", 126, 132),
        ),
        description=(
            "Egocentric Human-1M (Sec. 4.1 Stage 2, App. C.1): "
            "132-D = [2x21x3 = 126-D 3D hand keypoints + 6-D head SLAM pose]"
        ),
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
        gripper_indices=(9, 19),
        description="RoboCasa365 Bimanual Kitchen Manipulation Benchmark",
    ),
    EmbodimentTag.DREAMDOJO: EmbodimentSpec(
        tag=EmbodimentTag.DREAMDOJO,
        state_dim=32,
        action_dim=32,
        action_horizon=48,
        control_hz=30.0,
        num_cameras=4,
        camera_names=("top", "bottom", "left_wrist", "right_wrist"),
        executed_horizon=30,
        scene_camera="top",
        gripper_indices=(9, 19),
        dreamdojo_action_dim=32,
        description="DreamDojo Action-Conditioned Multi-View Neural World Simulator",
    ),
    EmbodimentTag.BRIDGE_WIDOWX: EmbodimentSpec(
        tag=EmbodimentTag.BRIDGE_WIDOWX,
        state_dim=7,
        action_dim=7,
        action_horizon=12,
        control_hz=5.0,
        num_cameras=1,
        camera_names=("primary",),
        executed_horizon=8,
        scene_camera="primary",
        gripper_indices=(6,),
        field_layout=(
            ("ee_pos", 0, 3),
            ("ee_rot", 3, 6),
            ("gripper", 6, 7),
        ),
        description=(
            "BridgeV2 WidowX-250 Single-View Manipulation (5Hz): "
            "7-D state/action = [ee_pos(3), ee_rot(3), gripper(1)] @ 5Hz"
        ),
    ),
}


def get_embodiment_spec(tag: Union[EmbodimentTag, str]) -> EmbodimentSpec:
    """Look up the canonical EmbodimentSpec for a given EmbodimentTag or string alias."""
    resolved = EmbodimentTag.from_any(tag)
    return DEFAULT_EMBODIMENT_SPECS[resolved]


def _default_vae_dims(
    scale: str, variant: str
) -> Tuple[int, int, Tuple[int, ...], int]:
    """Return (vae_base_channels, vae_dec_channels, vae_dim_mult, vae_num_res_blocks)."""
    norm_scale = scale.strip().lower()
    if norm_scale == "2b":
        if variant == "turbo":
            return 160, 256, (1, 2, 4, 4), 2
        return 96, 96, (1, 2, 4, 4), 2
    if norm_scale == "small":
        return 32, 32, (1, 2, 2, 2), 1
    if norm_scale == "tiny":
        return 16, 16, (1, 2, 2, 2), 1
    # debug
    return 8, 8, (1, 1, 2, 2), 1


@dataclass
class GR00T2Config:
    """Master configuration for GR00T 2 (Wan 2.1 VAE) and GR00T 2 Turbo (Wan 2.2 VAE).

    All variant-dependent fields default to ``None`` so explicit user overrides are NEVER
    silently overwritten during ``__post_init__``.
    """

    variant: str = "standard"  # "standard" (Wan 2.1, 8x8, 16ch -> 280 tok) or "turbo" (Wan 2.2, 16x16, 48ch -> 70 tok)
    scale: str = "2B"  # "2B", "small", "tiny", "debug"

    # Cosmos-Predict2.5-2B DiT Backbone defaults
    hidden_dim: int = 2048
    num_layers: int = 28
    num_heads: int = 16
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    layer_norm_eps: float = 1e-6
    adaln_lora_dim: int = 256
    use_adaln_lora: bool = True
    use_qk_norm: bool = True
    crossattn_emb_channels: int = 1024
    crossattn_proj_in_channels: int = 100352
    use_crossattn_projection: bool = True
    patch_spatial: int = 2
    patch_temporal: int = 1
    max_img_h: int = 240
    max_img_w: int = 240
    max_frames: int = 128
    concat_padding_mask: bool = True
    use_condition_mask: bool = True
    timestep_scale: float = 0.001
    rf_shift: float = 5.0
    rf_time_distribution: str = "logitnormal"
    decoupled_time_prob: float = 0.5
    rope_h_extrapolation_ratio: float = 3.0
    rope_w_extrapolation_ratio: float = 3.0
    rope_t_extrapolation_ratio: float = 1.0
    rope_enable_fps_modulation: bool = False
    use_wan_fp32_strategy: bool = True
    cosmos_checkpoint_path: Optional[str] = None

    # Video VAE & Tokenization specifications (None -> variant/scale canonical default)
    image_height: int = 224
    image_width: int = 320
    image_channels: int = 3
    num_history_frames: int = 5  # 0.8s history @ 5 fps -> 2 latent frames (1 + (5-1)//4)
    num_future_frames: int = 4  # Future pixel frames per control chunk (1+ latent frames)
    max_cameras: int = 4
    vae_type: Optional[str] = None  # "wan2.1" for standard, "wan2.2" for turbo
    vae_latent_channels: Optional[int] = None  # 16 for Wan 2.1, 48 for Wan 2.2 Turbo
    vae_temporal_compression: int = 4
    vae_spatial_compression: Optional[int] = None  # 8 for Wan 2.1, 16 for Wan 2.2 Turbo
    patch_size: Optional[Tuple[int, int]] = None  # Synced with (patch_spatial, patch_spatial)
    vae_base_channels: Optional[int] = None  # 96 (Wan 2.1) / 160 (Wan 2.2) at 2B; scaled down for tiny/debug
    vae_dec_channels: Optional[int] = None  # 96 (Wan 2.1) / 256 (Wan 2.2) at 2B
    vae_dim_mult: Optional[Tuple[int, ...]] = None  # (1, 2, 4, 4) at 2B
    vae_num_res_blocks: Optional[int] = None  # 2 at 2B, 1 at tiny/debug
    vae_checkpoint_path: Optional[str] = None

    # Cosmos-Reason1 Text Encoder specifications
    text_dim: int = 1024  # Offline fallback transformer dim (real Cosmos-Reason1-7B emits 28*3584=100352)
    max_text_len: int = 512  # 512 matching Cosmos-Predict2.5; smaller in tiny/debug presets
    vocab_size: int = 32768
    text_encoder_layers: int = 2
    text_encoder_heads: int = 8
    hf_text_model_name: Optional[str] = None
    enable_instruction_cache: bool = True
    instruction_cache_max_size: int = 1024

    # Embodiment-Specific State/Action MLPs
    mlp_mid_dim: int = 1024
    max_action_horizon: int = 128
    embodiment_specs: Dict[EmbodimentTag, EmbodimentSpec] = field(
        default_factory=lambda: dict(DEFAULT_EMBODIMENT_SPECS)
    )

    # Flow Matching & Solver Schedules
    lambda_video: float = 1.0
    lambda_action: float = 1.0
    default_solver_schedule: Optional[str] = None  # "2v4a" for standard, "1v2a" for turbo
    rtc_noise_std: float = 0.1

    # LoRA Post-Training (App. A.3)
    lora_rank: int = 32
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    lora_target_mode: str = "all_linear"  # "all_linear" (App. A.3) or "cosmos_default"

    def __post_init__(self) -> None:
        self.variant = str(self.variant).strip().lower()
        if self.variant not in ("standard", "turbo"):
            raise ValueError(f"variant must be 'standard' or 'turbo', got {self.variant!r}")

        is_turbo = self.variant == "turbo"

        if self.vae_type is None:
            self.vae_type = "wan2.2" if is_turbo else "wan2.1"
        else:
            self.vae_type = str(self.vae_type).strip().lower()

        if self.vae_spatial_compression is None:
            self.vae_spatial_compression = 16 if (is_turbo or self.vae_type == "wan2.2") else 8

        if self.vae_latent_channels is None:
            self.vae_latent_channels = 48 if (is_turbo or self.vae_type == "wan2.2") else 16

        if self.default_solver_schedule is None:
            self.default_solver_schedule = "1v2a" if is_turbo else "2v4a"
        else:
            self.default_solver_schedule = str(self.default_solver_schedule).strip().lower()

        def_base, def_dec, def_mult, def_res = _default_vae_dims(self.scale, self.variant)
        if self.vae_base_channels is None:
            self.vae_base_channels = def_base
        if self.vae_dec_channels is None:
            self.vae_dec_channels = def_dec if self.vae_base_channels == def_base else self.vae_base_channels
        if self.vae_dim_mult is None:
            self.vae_dim_mult = def_mult
        elif isinstance(self.vae_dim_mult, list):
            self.vae_dim_mult = tuple(int(m) for m in self.vae_dim_mult)
        if self.vae_num_res_blocks is None:
            self.vae_num_res_blocks = def_res

        if self.patch_size is None:
            self.patch_size = (int(self.patch_spatial), int(self.patch_spatial))
        else:
            self.patch_size = (int(self.patch_size[0]), int(self.patch_size[1]))
            self.patch_spatial = int(self.patch_size[0])

        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})"
            )

        # Normalize embodiment_specs keys to canonical EmbodimentTag instances
        if self.embodiment_specs:
            normalized_specs: Dict[EmbodimentTag, EmbodimentSpec] = {}
            for k, v in self.embodiment_specs.items():
                normalized_specs[EmbodimentTag.from_any(k)] = v
            self.embodiment_specs = normalized_specs

    @property
    def head_dim(self) -> int:
        return self.hidden_dim // self.num_heads

    @property
    def ffn_hidden_dim(self) -> int:
        return int(self.hidden_dim * self.mlp_ratio)

    @property
    def latent_height(self) -> int:
        return self.image_height // int(self.vae_spatial_compression)

    @property
    def latent_width(self) -> int:
        return self.image_width // int(self.vae_spatial_compression)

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
        return int(self.vae_latent_channels) * self.patch_size[0] * self.patch_size[1]

    @property
    def dit_in_channels(self) -> int:
        """Total channels fed to Cosmos-Predict2.5 PatchEmbed: z_dim + cond_mask + pad_mask."""
        return (
            int(self.vae_latent_channels)
            + (1 if self.use_condition_mask else 0)
            + (1 if self.concat_padding_mask else 0)
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize GR00T2Config to a plain YAML/JSON-compatible dictionary."""
        data: Dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if f.name == "embodiment_specs":
                specs_dict: Dict[str, Any] = {}
                for tag, spec in val.items():
                    specs_dict[tag.value] = {
                        "tag": spec.tag.value,
                        "state_dim": spec.state_dim,
                        "action_dim": spec.action_dim,
                        "action_horizon": spec.action_horizon,
                        "control_hz": spec.control_hz,
                        "num_cameras": spec.num_cameras,
                        "camera_names": list(spec.camera_names),
                        "executed_horizon": spec.executed_horizon,
                        "scene_camera": spec.scene_camera,
                        "description": spec.description,
                        "gripper_indices": list(spec.gripper_indices),
                        "field_layout": [list(item) for item in spec.field_layout],
                        "dreamdojo_action_dim": spec.dreamdojo_action_dim,
                        "shared_head_tag": spec.shared_head_tag,
                    }
                data[f.name] = specs_dict
            elif isinstance(val, tuple):
                data[f.name] = list(val)
            else:
                data[f.name] = val
        return data

    def to_yaml(self, path: Union[str, Path]) -> Path:
        """Write GR00T2Config to a YAML file for reproducible round-trip loading."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)
        return out_path

    @classmethod
    def from_yaml(
        cls,
        path: Union[str, Path],
        preset: Optional[str] = None,
        **overrides: Any,
    ) -> "GR00T2Config":
        """Load GR00T2Config from either a dumped flat YAML (`to_yaml`) or master `default.yaml`.

        Args:
            path: Path to YAML config file.
            preset: Preset name inside `model_presets` when loading master `default.yaml`
                (defaults to `"2B"` if `model_presets` section is present).
            **overrides: Explicit keyword overrides taking highest precedence.
        """
        cfg_path = Path(path)
        with cfg_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(raw).__name__}")

        valid_fields = {f.name for f in fields(cls)}

        # Case 1: Master structured config (`configs/default.yaml`)
        if "model_presets" in raw:
            presets_map = raw["model_presets"]
            chosen = preset or "2B"
            if chosen not in presets_map:
                # Case-insensitive fallback
                lower_map = {k.lower(): k for k in presets_map}
                if chosen.lower() in lower_map:
                    chosen = lower_map[chosen.lower()]
                else:
                    raise ValueError(
                        f"Preset {chosen!r} not found in {cfg_path}. Available: {list(presets_map.keys())}"
                    )
            p = dict(presets_map[chosen])

            # Start from matching code preset scale/variant
            scale = p.get("scale", "2B" if chosen.lower() in ("2b", "turbo", "turbo_2b") else chosen)
            variant = p.get("variant", "turbo" if "turbo" in chosen.lower() or p.get("vae_type") == "wan2.2" else "standard")
            base_cfg = cls.from_preset(scale, variant=variant)
            kwargs: Dict[str, Any] = {
                f.name: getattr(base_cfg, f.name) for f in fields(cls) if f.name != "embodiment_specs"
            }

            # Map master YAML preset keys -> GR00T2Config fields
            preset_key_map = {
                "variant": "variant",
                "scale": "scale",
                "vae_type": "vae_type",
                "spatial_compression": "vae_spatial_compression",
                "vae_spatial_compression": "vae_spatial_compression",
                "temporal_compression": "vae_temporal_compression",
                "vae_temporal_compression": "vae_temporal_compression",
                "vae_latent_channels": "vae_latent_channels",
                "vae_base_channels": "vae_base_channels",
                "vae_dec_channels": "vae_dec_channels",
                "vae_dim_mult": "vae_dim_mult",
                "vae_num_res_blocks": "vae_num_res_blocks",
                "hidden_dim": "hidden_dim",
                "num_layers": "num_layers",
                "num_heads": "num_heads",
                "mlp_ratio": "mlp_ratio",
                "adaln_lora_dim": "adaln_lora_dim",
                "use_adaln_lora": "use_adaln_lora",
                "use_qk_norm": "use_qk_norm",
                "crossattn_emb_channels": "crossattn_emb_channels",
                "crossattn_proj_in_channels": "crossattn_proj_in_channels",
                "use_crossattn_projection": "use_crossattn_projection",
                "patch_spatial": "patch_spatial",
                "patch_temporal": "patch_temporal",
                "concat_padding_mask": "concat_padding_mask",
                "use_condition_mask": "use_condition_mask",
                "timestep_scale": "timestep_scale",
                "rf_shift": "rf_shift",
                "rf_time_distribution": "rf_time_distribution",
                "decoupled_time_prob": "decoupled_time_prob",
                "rope_h_extrapolation_ratio": "rope_h_extrapolation_ratio",
                "rope_w_extrapolation_ratio": "rope_w_extrapolation_ratio",
                "rope_t_extrapolation_ratio": "rope_t_extrapolation_ratio",
                "rope_enable_fps_modulation": "rope_enable_fps_modulation",
                "use_wan_fp32_strategy": "use_wan_fp32_strategy",
                "cosmos_checkpoint_path": "cosmos_checkpoint_path",
                "hf_text_model_name": "hf_text_model_name",
                "text_dim": "text_dim",
                "max_text_len": "max_text_len",
                "instruction_cache_enabled": "enable_instruction_cache",
                "enable_instruction_cache": "enable_instruction_cache",
                "solver_schedule": "default_solver_schedule",
                "default_solver_schedule": "default_solver_schedule",
            }
            for src_key, dst_key in preset_key_map.items():
                if src_key in p:
                    kwargs[dst_key] = p[src_key]
            if "patch_spatial" in p and "patch_size" not in p:
                kwargs["patch_size"] = (int(p["patch_spatial"]), int(p["patch_spatial"]))

            # Data & preprocessing section
            dp = raw.get("data_and_preprocessing", {}) or {}
            if "image_height" in dp:
                kwargs["image_height"] = int(dp["image_height"])
            if "image_width" in dp:
                kwargs["image_width"] = int(dp["image_width"])
            if "history_frames" in dp:
                kwargs["num_history_frames"] = int(dp["history_frames"])
            if "future_frames" in dp:
                kwargs["num_future_frames"] = int(dp["future_frames"])

            # LoRA & RTC sections
            lora_sec = (raw.get("post_training", {}) or {}).get("lora", {}) or {}
            if "rank" in lora_sec:
                kwargs["lora_rank"] = int(lora_sec["rank"])
            if "alpha" in lora_sec:
                kwargs["lora_alpha"] = float(lora_sec["alpha"])
            if "dropout" in lora_sec:
                kwargs["lora_dropout"] = float(lora_sec["dropout"])
            if "target_mode" in lora_sec:
                kwargs["lora_target_mode"] = str(lora_sec["target_mode"])

            rtc_sec = (raw.get("deployment_and_eval", {}) or {}).get("rtc", {}) or {}
            if "noise_sigma_train" in rtc_sec:
                kwargs["rtc_noise_std"] = float(rtc_sec["noise_sigma_train"])

            # Embodiments section (merge on top of DEFAULT_EMBODIMENT_SPECS)
            specs = dict(DEFAULT_EMBODIMENT_SPECS)
            emb_raw = raw.get("embodiments", {}) or {}
            for emb_key, emb_val in emb_raw.items():
                tag = EmbodimentTag.from_any(emb_val.get("tag", emb_key))
                base_spec = specs.get(tag)
                specs[tag] = EmbodimentSpec(
                    tag=tag,
                    state_dim=int(emb_val["state_dim"]),
                    action_dim=int(emb_val["action_dim"]),
                    action_horizon=int(emb_val["action_horizon"]),
                    control_hz=float(emb_val["control_hz"]),
                    num_cameras=int(emb_val["num_cameras"]),
                    camera_names=tuple(emb_val["camera_names"]),
                    executed_horizon=int(
                        emb_val.get(
                            "executed_horizon",
                            base_spec.executed_horizon if base_spec else 30,
                        )
                    ),
                    scene_camera=str(
                        emb_val.get(
                            "scene_camera",
                            base_spec.scene_camera if base_spec else emb_val["camera_names"][0],
                        )
                    ),
                    description=str(
                        emb_val.get("description", base_spec.description if base_spec else "")
                    ),
                    gripper_indices=tuple(
                        int(i)
                        for i in emb_val.get(
                            "gripper_indices",
                            base_spec.gripper_indices if base_spec else (),
                        )
                    ),
                    field_layout=tuple(
                        (str(x[0]), int(x[1]), int(x[2]))
                        for x in emb_val.get(
                            "field_layout",
                            base_spec.field_layout if base_spec else (),
                        )
                    ),
                    dreamdojo_action_dim=emb_val.get(
                        "dreamdojo_action_dim",
                        base_spec.dreamdojo_action_dim if base_spec else None,
                    ),
                    shared_head_tag=emb_val.get(
                        "shared_head_tag",
                        base_spec.shared_head_tag if base_spec else None,
                    ),
                )
            kwargs["embodiment_specs"] = specs
            kwargs.update(overrides)
            return cls(**kwargs)

        # Case 2: Flat serialized GR00T2Config YAML (produced by `to_yaml`)
        kwargs = {}
        for k, v in raw.items():
            if k not in valid_fields:
                continue
            if k == "embodiment_specs" and isinstance(v, dict):
                specs = {}
                for emb_key, emb_val in v.items():
                    tag = EmbodimentTag.from_any(emb_val.get("tag", emb_key))
                    specs[tag] = EmbodimentSpec(
                        tag=tag,
                        state_dim=int(emb_val["state_dim"]),
                        action_dim=int(emb_val["action_dim"]),
                        action_horizon=int(emb_val["action_horizon"]),
                        control_hz=float(emb_val["control_hz"]),
                        num_cameras=int(emb_val["num_cameras"]),
                        camera_names=tuple(emb_val["camera_names"]),
                        executed_horizon=int(emb_val.get("executed_horizon", 30)),
                        scene_camera=str(emb_val.get("scene_camera", "top")),
                        description=str(emb_val.get("description", "")),
                        gripper_indices=tuple(int(i) for i in emb_val.get("gripper_indices", ())),
                        field_layout=tuple(
                            (str(x[0]), int(x[1]), int(x[2]))
                            for x in emb_val.get("field_layout", ())
                        ),
                        dreamdojo_action_dim=emb_val.get("dreamdojo_action_dim"),
                        shared_head_tag=emb_val.get("shared_head_tag"),
                    )
                kwargs[k] = specs
            elif k == "patch_size" and isinstance(v, list):
                kwargs[k] = (int(v[0]), int(v[1]))
            elif k == "vae_dim_mult" and isinstance(v, list):
                kwargs[k] = tuple(int(m) for m in v)
            else:
                kwargs[k] = v

        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def from_preset(
        cls,
        preset: str = "2B",
        variant: str = "standard",
        **kwargs: Any,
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
        elif norm in ("small_turbo", "turbo_small"):
            variant = "turbo"
            norm = "small"

        presets: Dict[str, Dict[str, Any]] = {
            "2b": dict(
                scale="2B",
                hidden_dim=2048,
                num_layers=28,
                num_heads=16,
                mlp_ratio=4.0,
                adaln_lora_dim=256,
                use_adaln_lora=True,
                use_qk_norm=True,
                crossattn_emb_channels=1024,
                crossattn_proj_in_channels=100352,
                use_crossattn_projection=True,
                mlp_mid_dim=1024,
                text_dim=1024,
                max_text_len=512,
                text_encoder_heads=8,
            ),
            "small": dict(
                scale="small",
                hidden_dim=512,
                num_layers=8,
                num_heads=8,
                mlp_ratio=4.0,
                adaln_lora_dim=128,
                use_adaln_lora=True,
                use_qk_norm=True,
                crossattn_emb_channels=512,
                crossattn_proj_in_channels=512,
                use_crossattn_projection=True,
                mlp_mid_dim=512,
                text_dim=512,
                max_text_len=64,
                text_encoder_heads=8,
            ),
            "tiny": dict(
                scale="tiny",
                hidden_dim=256,
                num_layers=4,
                num_heads=8,
                mlp_ratio=4.0,
                adaln_lora_dim=64,
                use_adaln_lora=True,
                use_qk_norm=True,
                crossattn_emb_channels=256,
                crossattn_proj_in_channels=256,
                use_crossattn_projection=True,
                mlp_mid_dim=256,
                text_dim=256,
                max_text_len=64,
                text_encoder_heads=8,
            ),
            "debug": dict(
                scale="debug",
                hidden_dim=128,
                num_layers=2,
                num_heads=4,
                mlp_ratio=4.0,
                adaln_lora_dim=32,
                use_adaln_lora=True,
                use_qk_norm=True,
                crossattn_emb_channels=128,
                crossattn_proj_in_channels=128,
                use_crossattn_projection=True,
                mlp_mid_dim=128,
                text_dim=128,
                max_text_len=64,
                text_encoder_heads=4,
            ),
        }
        if norm not in presets:
            raise ValueError(f"Unknown preset {preset!r}. Choose from {list(presets.keys())}")
        params = dict(presets[norm])
        params["variant"] = variant
        params.update(kwargs)
        return cls(**params)

    @classmethod
    def standard_2b(cls, **kwargs: Any) -> "GR00T2Config":
        return cls.from_preset("2B", variant="standard", **kwargs)

    @classmethod
    def turbo_2b(cls, **kwargs: Any) -> "GR00T2Config":
        return cls.from_preset("2B", variant="turbo", **kwargs)

    @classmethod
    def tiny(cls, variant: str = "standard", **kwargs: Any) -> "GR00T2Config":
        return cls.from_preset("tiny", variant=variant, **kwargs)

    @classmethod
    def debug(cls, variant: str = "standard", **kwargs: Any) -> "GR00T2Config":
        return cls.from_preset("debug", variant=variant, **kwargs)
