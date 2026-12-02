# Derived from SpatialClaw. Copyright (c) 2026-Present, NVIDIA Corporation & affiliates.
# Modifications Copyright (c) 2026, the SpatialPaw authors.
# For non-commercial scientific research use only; license terms in core/LICENSE.
"""InputImages: the frames of one QA, each carrying its video frame index."""

from typing import List, Optional

import numpy as np

from spatial_agent.kernel_types.frame_image import FrameImage


class InputImages(list):
    """List of input images (video frames or static images).

    Subclasses ``list`` so it passes ``isinstance(obj, list)`` checks
    in downstream tools (e.g. Reconstruct) and can be used directly
    as ``tools.Reconstruct.reconstruct(InputImages, ...)``.

    Each element is a ``FrameImage`` — a PIL-compatible wrapper that
    carries a ``.frame_index`` attribute.  This means ``InputImages[i]``
    returns a ``FrameImage`` and downstream tools can auto-extract frame
    indices without the caller passing them explicitly.

    Extra attribute:
        frame_indices: absolute video frame indices for each image.
    """

    def __init__(
        self,
        images: List,
        frame_indices: Optional[List[int]] = None,
        max_edge: Optional[int] = None,
        backend: str = "pi3",
    ):
        if not frame_indices:
            frame_indices = list(range(len(images)))
        wrapped = [
            img if isinstance(img, FrameImage)
            else FrameImage(img, idx, max_edge=max_edge, backend=backend)
            for img, idx in zip(images, frame_indices)
        ]
        super().__init__(wrapped)

    @property
    def frame_indices(self) -> List[int]:
        return [fi.frame_index for fi in self]

    def __getitem__(self, key):
        # A list of positions (numpy-style), e.g. InputImages[[0, 10, 20]] -> InputImages of those items.
        if isinstance(key, (list, tuple)) or (hasattr(key, "ndim") and getattr(key, "ndim", 0) == 1):
            idx = list(key)
            if not all(isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_)) for i in idx):
                raise TypeError(f"InputImages[...] with a list needs integer positions, got {idx[:8]!r}")
            idx = [int(i) for i in idx]
            new = InputImages.__new__(InputImages)
            list.__init__(new, [super(InputImages, self).__getitem__(i) for i in idx])
            return new
        result = super().__getitem__(key)
        if isinstance(key, slice):
            new = InputImages.__new__(InputImages)
            list.__init__(new, result)
            return new
        return result  # FrameImage for int key

    def __repr__(self) -> str:
        fi = self.frame_indices
        if len(fi) > 6:
            fi_str = f"[{fi[0]}, {fi[1]}, ..., {fi[-2]}, {fi[-1]}]"
        else:
            fi_str = str(fi)
        return f"InputImages({len(self)} images, frame_indices={fi_str})"
