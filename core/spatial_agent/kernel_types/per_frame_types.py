# Derived from SpatialClaw. Copyright (c) 2026-Present, NVIDIA Corporation & affiliates.
# Modifications Copyright (c) 2026, the SpatialPaw authors.
# For non-commercial scientific research use only; license terms in core/LICENSE.
"""Per-frame typed data classes.

ALL array fields are ``numpy.ndarray`` (never ``torch.Tensor``).
Tools convert tensors to numpy internally before returning.

Every class carries ``frame_indices`` and enforces alignment via
``validate_alignment()``.
"""

from typing import List, Optional

import numpy as np


class PerFrameData:
    """Base class for all per-frame data."""

    def __init__(self, frame_indices: List[int]):
        self._frame_indices = list(frame_indices)

    @property
    def frame_indices(self) -> List[int]:
        return self._frame_indices

    @property
    def num_frames(self) -> int:
        return len(self._frame_indices)

    def validate_alignment(self, other: "PerFrameData", strict: bool = True) -> None:
        """Check that frame indices match between two PerFrameData objects.

        Raises ``ValueError`` with a clear message on mismatch.
        """
        if strict and self._frame_indices != other._frame_indices:
            raise ValueError(
                f"Frame index mismatch: {self._frame_indices} vs "
                f"{other._frame_indices}. Inputs must have identical "
                f"frame_indices for alignment."
            )

    def __iter__(self):
        raise TypeError(
            f"Cannot iterate over {self.__class__.__name__} directly. "
            "Access per-frame arrays by integer position k, e.g. recon.depth[k]; iterate over range(recon.num_frames)."
        )

    def __len__(self):
        return self.num_frames

    def _position(self, k) -> int:
        """Position k in this object's frames (0..N-1; negative counts from the end, like numpy)."""
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
            raise TypeError("Index with an integer position k (0 <= k < len); floats, booleans and other types are not supported. " + f"(got {type(k).__name__}: {k!r})")
        n = len(self._frame_indices)
        if not -n <= k < n:
            raise IndexError(
                "Frame position k is out of range. Use 0 <= k < len, or -len <= k < 0 to count from the end. Use recon.frame_indices to map video-frame numbers to positions. "
                + f"(k={k}, len={n}, video frames {self._frame_indices[0]}..{self._frame_indices[-1]})"
            )
        return int(k) % n

    def __repr__(self) -> str:
        fi = self._frame_indices
        if len(fi) > 6:
            fi_str = f"[{fi[0]}, {fi[1]}, ..., {fi[-2]}, {fi[-1]}]"
        else:
            fi_str = str(fi)
        return f"{self.__class__.__name__}(num_frames={self.num_frames}, frames={fi_str})"


class PerFrameDepth(PerFrameData):
    """Per-frame depth maps.

    Attributes:
        depth: ``np.ndarray`` of shape ``(N, H, W)`` float32.
        confidence: ``np.ndarray`` of shape ``(N, H, W)`` float32 in [0, 1].
    """

    def __init__(
        self,
        depth: np.ndarray,
        confidence: np.ndarray,
        frame_indices: List[int],
    ):
        super().__init__(frame_indices)
        assert depth.shape[0] == len(frame_indices), (
            f"depth has {depth.shape[0]} frames but frame_indices has {len(frame_indices)}"
        )
        self.depth = np.asarray(depth, dtype=np.float32)
        self.confidence = np.asarray(confidence, dtype=np.float32)

    def __getitem__(self, frame_idx: int) -> np.ndarray:
        """Get ``(H, W)`` depth map of frame k (position in this reconstruction)."""
        local = self._position(frame_idx)
        return self.depth[local]

    def __repr__(self) -> str:
        fi = self._frame_indices
        if len(fi) > 6:
            fi_str = f"[{fi[0]}, {fi[1]}, ..., {fi[-2]}, {fi[-1]}]"
        else:
            fi_str = str(fi)
        return (
            f"PerFrameDepth(frames={fi_str}, shape={self.depth.shape})\n"
            "  Use: recon.depth[k] -> (H, W) depth; k is the position in the reconstructed frames."
        )


class PerFramePointMap(PerFrameData):
    """Per-frame 3D point maps.

    Attributes:
        points: ``np.ndarray`` of shape ``(N, H, W, 3)`` float32 (XYZ world).
        confidence: ``np.ndarray`` of shape ``(N, H, W)`` float32.
    """

    def __init__(
        self,
        points: np.ndarray,
        confidence: np.ndarray,
        frame_indices: List[int],
    ):
        super().__init__(frame_indices)
        assert points.shape[0] == len(frame_indices)
        self.points = np.asarray(points, dtype=np.float32)
        self.confidence = np.asarray(confidence, dtype=np.float32)

    def __getitem__(self, frame_idx: int) -> np.ndarray:
        """Get ``(H, W, 3)`` point map of frame k (position in this reconstruction)."""
        local = self._position(frame_idx)
        return self.points[local]

    def __repr__(self) -> str:
        base = super().__repr__()
        return f"{base[:-1]}, shape={self.points.shape})"


class PerFrameIntrinsics(PerFrameData):
    """Per-frame camera intrinsics.

    Attributes:
        fx, fy, cx, cy: ``np.ndarray`` each of shape ``(N,)`` float64.
    """

    def __init__(
        self,
        fx: np.ndarray,
        fy: np.ndarray,
        cx: np.ndarray,
        cy: np.ndarray,
        frame_indices: List[int],
    ):
        super().__init__(frame_indices)
        self.fx = np.asarray(fx, dtype=np.float64)
        self.fy = np.asarray(fy, dtype=np.float64)
        self.cx = np.asarray(cx, dtype=np.float64)
        self.cy = np.asarray(cy, dtype=np.float64)

    def __getitem__(self, frame_idx: int) -> dict:
        """Get intrinsics dict of frame k (position in this reconstruction).

        Returns:
            ``dict(fx=float, fy=float, cx=float, cy=float)``
        """
        local = self._position(frame_idx)
        return dict(
            fx=float(self.fx[local]),
            fy=float(self.fy[local]),
            cx=float(self.cx[local]),
            cy=float(self.cy[local]),
        )


class PerFrameExtrinsics(PerFrameData):
    """Per-frame camera extrinsics (camera-to-world SE(3)).

    Attributes:
        camera_poses: ``np.ndarray`` of shape ``(N, 4, 4)`` float64.
    """

    def __init__(
        self,
        camera_poses: np.ndarray,
        frame_indices: List[int],
    ):
        super().__init__(frame_indices)
        assert camera_poses.shape[0] == len(frame_indices)
        self.camera_poses = np.asarray(camera_poses, dtype=np.float64)

    def __getitem__(self, frame_idx: int) -> np.ndarray:
        """Get ``(4, 4)`` camera-to-world pose of frame k (position in this reconstruction)."""
        local = self._position(frame_idx)
        return self.camera_poses[local]


class Reconstruction(PerFrameData):
    """Complete reconstruction output, gravity-aligned.

    All arrays are numpy.  Contains per-frame depth, intrinsics, extrinsics,
    and point maps.
    """

    def __init__(
        self,
        points: PerFramePointMap,
        depth: PerFrameDepth,
        intrinsics: PerFrameIntrinsics,
        extrinsics: PerFrameExtrinsics,
        metric_scale: float,
        gravity_direction: np.ndarray,
        rgb: Optional[np.ndarray] = None,
        frame_indices: Optional[List[int]] = None,
        segmenter=None,
        input_images=None,
        is_video: bool = True,
        fps: Optional[float] = None,
    ):
        fi = frame_indices or points.frame_indices
        super().__init__(fi)
        self.points = points
        self.depth = depth
        self.intrinsics = intrinsics
        self.extrinsics = extrinsics
        self.metric_scale = metric_scale
        # Stores the "up" direction [0,1,0].  +Y = up in the aligned frame.
        # First camera forward is aligned to -Z.
        self.gravity_direction = np.asarray(gravity_direction, dtype=np.float64)
        self._rgb = rgb  # (N, H, W, 3) uint8 — from input frames
        self._segmenter = segmenter    # duck-typed SAM3Tool (no import needed)
        self._is_video = is_video
        self._fps = fps
        self._input_images = input_images  # PIL images for single-view / prompts

    # ------------------------------------------------------------------
    # Object 3D position from SAM3 masks (numpy)
    # ------------------------------------------------------------------

    def _object_mask(self, masks, frame: int, object: int):
        """(k, (H, W) bool mask) of ``object`` in frame k from SAM3 masks of the same frames.

        masks: (T, n, H, W) video masks -> masks[k, object];
               (n, H, W) image masks of frame k's image -> masks[object];
               (H, W) one mask -> as-is (object ignored).
        """
        m = np.asarray(masks).astype(bool)
        k = self._position(frame)
        if m.ndim == 4:
            if m.shape[0] != self.num_frames:
                raise ValueError("Video masks must have one entry per reconstructed frame. Use masks and reconstruction from the same frames in the same order. " + f"(masks has {m.shape[0]} frames, recon has {self.num_frames})")
            m = m[k, object]
        elif m.ndim == 3:
            m = m[object]
        elif m.ndim != 2:
            raise ValueError("Expected masks shaped (T, N, H, W) for video, (N, H, W) for an image, or (H, W) for one mask. " + f"(got shape {m.shape})")
        if m.shape != self.points.points.shape[1:3]:
            raise ValueError("Mask height and width must match the reconstruction point map. Use SAM3 masks at the same image resolution as the reconstructed frames. " + f"(mask {m.shape}, recon {self.points.points.shape[1:3]})")
        return k, m

    def get_masked_points(self, masks, frame: int, object: int = 0, conf_threshold: float = 0.3) -> np.ndarray:
        """``(K, 3)`` world points of ``object``'s pixels in frame k (position).

        Points with confidence > ``conf_threshold`` are kept; if none pass, all
        masked points are returned. Empty mask -> ``(0, 3)`` with a warning.
        """
        k, m = self._object_mask(masks, frame, object)
        pts = self.points.points[k][m]
        if len(pts) == 0:
            print("[WARNING] The selected mask is empty. get_masked_points returns an empty (0, 3) array; get_centroid_3d returns [nan, nan, nan]. " + f"(frame {frame}, object {object})")
            return np.zeros((0, 3), dtype=np.float32)
        valid = self.points.confidence[k][m] > conf_threshold
        return pts[valid] if valid.any() else pts

    def get_centroid_3d(self, masks, frame: int, object: int = 0, conf_threshold: float = 0.3) -> np.ndarray:
        """``(3,)`` median world position of ``object`` in frame k (position).

        Same computation as the former ``seg.get_centroid_3d``. Empty mask ->
        ``[nan, nan, nan]`` with a warning.
        """
        pts = self.get_masked_points(masks, frame, object, conf_threshold)
        if len(pts) == 0:
            return np.full(3, np.nan, dtype=np.float32)
        return np.median(pts, axis=0)

    def __repr__(self) -> str:
        fi = self._frame_indices
        if len(fi) > 6:
            fi_str = f"[{fi[0]}, {fi[1]}, ..., {fi[-2]}, {fi[-1]}]"
        else:
            fi_str = str(fi)
        return (
            f"Reconstruction(frames={fi_str}, num_frames={self.num_frames}, "
            f"metric_scale={self.metric_scale:.4f})\n"
            "  Use: recon.points[k] -> (H, W, 3), recon.extrinsics[k] -> (4, 4), recon.frame_indices[k] -> video-frame number; k is the position in the reconstructed frames."
        )
