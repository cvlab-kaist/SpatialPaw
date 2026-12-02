# Derived from SpatialClaw. Copyright (c) 2026-Present, NVIDIA Corporation & affiliates.
# Modifications Copyright (c) 2026, the SpatialPaw authors.
# For non-commercial scientific research use only; license terms in core/LICENSE.
"""GPU model classes for spatial_agent.

Output types are in ``types.py`` (lightweight, no torch dependency).
Model classes are in individual files (heavy, import torch on demand).
"""

# Optional models stay lazy: client-side imports must not load torch or weights.
def __getattr__(name):
    if name == "OrientAnythingModel":
        from .orient_anything_model import OrientAnythingModel
        return OrientAnythingModel
    raise AttributeError(name)

from .types import (
    AgentContext,
    AgentToolOutput,
    DA3ReconstructionOutput,
    SAM3ImageDetectionOutput,
)
