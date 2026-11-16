"""Configuration package for GR00T 2."""

from groot2.configs.model_config import (
    DEFAULT_EMBODIMENT_SPECS,
    EmbodimentSpec,
    EmbodimentTag,
    GR00T2Config,
    get_embodiment_spec,
)

__all__ = [
    "EmbodimentTag",
    "EmbodimentSpec",
    "DEFAULT_EMBODIMENT_SPECS",
    "get_embodiment_spec",
    "GR00T2Config",
]
