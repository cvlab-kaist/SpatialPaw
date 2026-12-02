# Derived from SpatialClaw. Copyright (c) 2026-Present, NVIDIA Corporation & affiliates.
# Modifications Copyright (c) 2026, the SpatialPaw authors.
# For non-commercial scientific research use only; license terms in core/LICENSE.
"""SAM3 GPU tool: text detection and point-prompted video tracking.

Wraps SAM3Model on the GPU server and converts outputs to
spatial_agent per-frame numpy types.
"""

from typing import Any, Dict, List, Optional

import numpy as np

from spatial_agent.tools.base import GPUTool


class SAM3Tool(GPUTool):
    """Client wrapper for the SAM3 GPU server.

    The server reads frames from a video file path (str), not from PIL images.
    """

    def __init__(self, video_source: Optional[str] = None, input_images=None,
                 gpu_tool_max_retries: int = 3, sam3_max_video_frames: int = 200,
                 total_video_frames: int = 0, num_videos: int = 1,
                 input_images_list: Optional[List] = None,
                 video_sources_list: Optional[List[str]] = None):
        super().__init__(deployment_name="spatial_SAM3",
                         gpu_tool_max_retries=gpu_tool_max_retries)
        self._video_source = video_source
        self._input_images = input_images  # InputImages instance for frame lookup
        self._max_video_frames = sam3_max_video_frames
        self._total_video_frames = total_video_frames
        # Multi-video state. ``video_sources_list`` and ``input_images_list``
        # are 0-indexed lists with one entry per backing video; agent code
        # selects a video via the 1-indexed ``video_index`` kwarg on
        # segment_video_*. Single-video samples leave both as ``None``.
        self._num_videos = num_videos
        self._input_images_list = input_images_list
        self._video_sources_list = video_sources_list

    def _build_per_frame_mask(
        self, result, labels: List[str], frame_indices: Optional[List[int]],
        input_images=None,
    ) -> np.ndarray:
        """Shared post-processing for segment_video_by_* → ``(T, N, H, W)`` bool,
        T in the order of the frames actually tracked.

        ``input_images`` selects which video's frames to use for mask resize
        and the frames_dict (visualization). Multi-video callers pass the
        ``InputImages_<N>`` matching the ``video_index`` they tracked in;
        single-video callers can omit it (we fall back to ``self._input_images``).
        """
        ii = input_images if input_images is not None else self._input_images

        masks_np = self._to_numpy(result.masks)  # (T, N_detected, H_vid, W_vid)
        result_fi = (
            list(result.frame_indices)
            if hasattr(result, "frame_indices")
            else frame_indices
        )

        # Resize masks to the resolved video's resolution
        if ii is not None and len(ii) > 0:
            target_h, target_w = ii[0].height, ii[0].width
            H_mask, W_mask = masks_np.shape[2], masks_np.shape[3]
            if (H_mask, W_mask) != (target_h, target_w):
                from scipy.ndimage import zoom
                sy, sx = target_h / H_mask, target_w / W_mask
                masks_np = zoom(masks_np.astype(np.float32), (1, 1, sy, sx), order=0) > 0.5

        # Pad/truncate to match labels
        n_returned = masks_np.shape[1]
        n_labels = len(labels)
        if n_returned < n_labels:
            T, _, H, W = masks_np.shape
            padding = np.zeros((T, n_labels - n_returned, H, W), dtype=masks_np.dtype)
            masks_np = np.concatenate([masks_np, padding], axis=1)
        elif n_returned > n_labels:
            masks_np = masks_np[:, :n_labels]

        return masks_np.astype(bool)

    @staticmethod
    def _to_numpy(arr) -> np.ndarray:
        """Ensure input is a numpy array."""
        return np.asarray(arr)

    # ------------------------------------------------------------------------------------------------
    # Client calls of the SpatialPaw pipeline: the two handlers added to SAM3Model.
    # `frame_indices` are the video frames that make up the session; frame positions below are 0-based
    # positions in that list. Errors are never swallowed here: a server failure raises.
    # ------------------------------------------------------------------------------------------------
    def detect_batch(self, video_source: str, frame_indices: Optional[List[int]], pairs: List[Any]) -> Dict[str, Any]:
        """Text detection for [(frame position, prompt), ...] in one session, one request.
        -> {"results": [{frame, prompt, scores, boxes_xywh, pixels, top, mask}], "num_frames", "time_s"};
        `top` = index of the best usable instance (-1 = nothing detected), `mask` = its (H, W) mask at video size."""
        raw = self._call_remote(
            "detect_batch", video_source=video_source,
            frame_indices=None if frame_indices is None else [int(f) for f in frame_indices],
            pairs=[[int(k), str(p)] for k, p in pairs],
        )
        if hasattr(raw, "err") and raw.err:
            raise RuntimeError(f"SAM3 detect_batch failed: {raw.err['msg']}")
        result = raw.result if hasattr(raw, "result") else raw
        if len(result["results"]) != len(pairs):
            raise RuntimeError("SAM3 detect_batch returned a different number of results than pairs.")
        return result

    def track_instances(self, video_source: str, frame_indices: Optional[List[int]],
                        objects: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Register objects [{"frame": position, "mask": (H, W) bool}] with point prompts in one session and
        propagate once. -> the server dict, with "masks" (T, N, H, W) bool resized to the InputImages size."""
        raw = self._call_remote(
            "track_instances", video_source=video_source,
            frame_indices=None if frame_indices is None else [int(f) for f in frame_indices],
            objects=[{"frame": int(o["frame"]), "mask": np.asarray(o["mask"], dtype=bool)} for o in objects],
        )
        if hasattr(raw, "err") and raw.err:
            raise RuntimeError(f"SAM3 track_instances failed: {raw.err['msg']}")
        result = dict(raw.result if hasattr(raw, "result") else raw)
        masks = self._to_numpy(result["masks"])
        if masks.ndim != 4 or masks.shape[1] != len(objects):
            raise RuntimeError(f"SAM3 track_instances returned masks of shape {masks.shape} for {len(objects)} objects.")
        if frame_indices is not None and masks.shape[0] != len(frame_indices):
            raise RuntimeError(f"SAM3 track_instances returned {masks.shape[0]} frames, requested {len(frame_indices)}.")
        from types import SimpleNamespace
        result["masks"] = self._build_per_frame_mask(
            SimpleNamespace(masks=masks), [str(j) for j in range(len(objects))], frame_indices)
        return result
