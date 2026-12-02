# Derived from SpatialClaw. Copyright (c) 2026-Present, NVIDIA Corporation & affiliates.
# Modifications Copyright (c) 2026, the SpatialPaw authors.
# For non-commercial scientific research use only; license terms in core/LICENSE.
"""Configuration read by the benchmark loaders."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class SpatialAgentConfig:
    # --- Tools ---
    reconstruct_backend: str = "da3"
    reconstruct_max_frames: int = 32  # same limit as SAM3 video (uniform subsample above it)
    sam3_max_video_frames: int = 32  # max frames for SAM3 video tracking (uniform subsample above it)

    # --- Video ---
    video_max_fps: Optional[float] = None
    video_frame_resize_short_edge: Optional[int] = None
    image_max_long_edge: Optional[int] = 768  # None = no resize


# ---------------------------------------------------------------------------
# Global singleton
# ---------------------------------------------------------------------------

_config: Optional[SpatialAgentConfig] = None


def get_config() -> SpatialAgentConfig:
    """Return the global config singleton, creating it if needed."""
    global _config
    if _config is None:
        _config = SpatialAgentConfig()
    return _config


def set_config(config: SpatialAgentConfig) -> None:
    """Replace the global config singleton."""
    global _config
    _config = config
