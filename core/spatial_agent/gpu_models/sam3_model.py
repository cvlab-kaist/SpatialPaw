# Derived from SpatialClaw. Copyright (c) 2026-Present, NVIDIA Corporation & affiliates.
# Modifications Copyright (c) 2026, the SpatialPaw authors.
# For non-commercial scientific research use only; license terms in core/LICENSE.
import asyncio
from contextlib import contextmanager
import os
import shutil
import sys
import tempfile
import threading
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image
import torch

from spatial_agent.gpu_models.base import AgentTool, AgentToolOutput, gpu_inference_lock
from spatial_agent.gpu_models.types import SAM3ImageDetectionOutput  # noqa: F811
ImageLoader = None  # stub: not used (PIL images passed directly)

__all__ = ['SAM3Model', 'SAM3ImageDetectionOutput']

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
_SAM3_PATH = os.environ.get('SPATIALPAW_SAM3_DIR') or os.path.join(_PROJECT_ROOT, 'tools', 'third_party', 'sam3')
_SAM3_WEIGHTS = os.environ.get('SPATIALPAW_SAM3_WEIGHTS') or os.path.join(_SAM3_PATH, 'weights')
if _SAM3_PATH not in sys.path:
    sys.path.insert(0, _SAM3_PATH)


# SAM3ImageDetectionOutput is imported from types.py (lightweight, no torch dep for client-side deserialization)


class SAM3Model(AgentTool):
    CPU_CONSUMED = 0.5
    VRAM_CONSUMED = 12.0  # SAM3.1 multiplex: ~3.3GB weights + inference overhead
    AUTOSCALING_MIN_REPLICAS = 1
    AUTOSCALING_MAX_REPLICAS = 2

    DEVICE = 'cuda'

    def __init__(self, image_loader: ImageLoader) -> None:
        super().__init__()

        if _SAM3_PATH not in sys.path:
            sys.path.insert(0, _SAM3_PATH)

        checkpoint_31 = os.path.join(_SAM3_WEIGHTS, 'sam3.1_multiplex.pt')
        bpe_path = os.path.join(_SAM3_WEIGHTS, 'bpe_simple_vocab_16e6.txt.gz')

        if not os.path.exists(checkpoint_31):
            raise FileNotFoundError(
                f'SAM 3.1 checkpoint not found: {checkpoint_31}\n'
                'Set SPATIALPAW_SAM3_WEIGHTS to the directory that holds sam3.1_multiplex.pt.'
            )
        print("[SAM3] Loading SAM 3.1 multiplex checkpoint")
        from sam3.model_builder import build_sam3_predictor
        self.predictor = build_sam3_predictor(
            checkpoint_path=checkpoint_31,
            bpe_path=bpe_path if os.path.exists(bpe_path) else None,
            version="sam3.1",
            compile=False,
            warm_up=False,
            use_fa3=False,  # FA3 requires flash-attn-3 package
        )

        # SAM3's design: sam3_tracking_predictor.py enters a bfloat16 autocast
        # context in __init__ (self.bf16_context.__enter__()) so that ALL tracker
        # computations run in bfloat16.  However, autocast is thread-local.  Since
        # we call handle_request / handle_stream_request from asyncio.to_thread
        # worker threads, the autocast from __init__ is NOT active during inference.
        # SAM3.1's build_sam3_predictor already enters bf16 autocast in __init__,
        # but the same thread-local issue applies.
        # Fix: store the autocast context and enter it on every worker call via the
        # _bf16_autocast helper below. No model weight modifications needed.

        self.image_loader = image_loader
        self.session_lock = threading.Lock()

    def _extract_frames_to_dir(
        self,
        video_source: str,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
        frame_indices: Optional[List[int]] = None,
    ) -> tuple:
        """Extract video frames to a temp directory as JPEGs for SAM3.

        If ``frame_indices`` is given, only those absolute frames are written
        (as consecutive local files) and the second return value is the list
        ``local_to_abs`` instead of an int offset.

        Args:
            video_source: Path to the video file.
            start_frame: First frame to extract (inclusive). None = 0.
            end_frame: Last frame to extract (exclusive). None = end of video.

        Returns:
            Tuple of (tmp_dir, frame_offset) where frame_offset is the
            absolute index of the first extracted frame (i.e. start_frame or 0).

        Applies ``video_frame_resize_short_edge`` from the global config if set,
        so that SAM3 processes frames at the same resolution as Pi3 / the agent.
        Dense frame extraction (all frames in range) is preserved for propagation quality.
        """
        # Read optional resize setting from config (graceful fallback if unavailable)
        resize_short_edge: Optional[int] = None
        try:
            from workflow.config import get_config
            resize_short_edge = get_config().video_frame_resize_short_edge
        except Exception:
            pass

        if frame_indices is not None:
            wanted = [int(f) for f in frame_indices]
            if not wanted:
                raise ValueError('frame_indices is empty.')
            if any(b <= a for a, b in zip(wanted, wanted[1:])):
                raise ValueError('frame_indices must be strictly increasing (no re-sorting, no duplicates).')

        tmp_dir = tempfile.mkdtemp(prefix='sam3_frames_')
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            cap.release()
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise RuntimeError(f'Failed to open video: {video_source}')

        frame_offset = start_frame or 0

        if frame_indices is not None:
            wanted_set, last = set(wanted), wanted[-1]
            local_to_abs: List[int] = []
            ok = False
            try:
                # Read sequentially (per-frame seeking is codec-dependent and can be inexact).
                abs_idx = 0
                while abs_idx <= last:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if abs_idx in wanted_set:
                        pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        if resize_short_edge is not None:
                            w, h = pil_image.size
                            if min(w, h) > resize_short_edge:
                                sc = resize_short_edge / min(w, h)
                                pil_image = pil_image.resize((int(round(w * sc)), int(round(h * sc))), Image.LANCZOS)
                        pil_image.save(os.path.join(tmp_dir, f'{len(local_to_abs):06d}.jpg'), 'JPEG', quality=95)
                        local_to_abs.append(abs_idx)
                    abs_idx += 1
                if local_to_abs != wanted:
                    missing = [f for f in wanted if f not in set(local_to_abs)]
                    raise RuntimeError(
                        f'Could not read {len(missing)} of {len(wanted)} requested video frames '
                        f'(e.g. {missing[:5]}); the video may be shorter than its metadata or truncated.'
                    )
                ok = True
            finally:
                cap.release()
                if not ok:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
            return tmp_dir, local_to_abs

        try:
            # Seek to start_frame if specified
            if start_frame is not None and start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            local_idx = 0
            abs_idx = frame_offset
            while True:
                if end_frame is not None and abs_idx >= end_frame:
                    break
                ret, frame = cap.read()
                if not ret:
                    break
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)

                if resize_short_edge is not None:
                    w, h = pil_image.size
                    short_side = min(w, h)
                    if short_side > resize_short_edge:
                        scale = resize_short_edge / short_side
                        new_w = int(round(w * scale))
                        new_h = int(round(h * scale))
                        pil_image = pil_image.resize((new_w, new_h), Image.LANCZOS)

                frame_path = os.path.join(tmp_dir, f'{local_idx:06d}.jpg')
                pil_image.save(frame_path, 'JPEG', quality=95)
                local_idx += 1
                abs_idx += 1
        finally:
            cap.release()
        return tmp_dir, frame_offset

    def _save_image_to_dir(self, image: Image.Image) -> str:
        """Save a PIL image to a temp directory as a single-frame video source."""
        tmp_dir = tempfile.mkdtemp(prefix='sam3_img_')
        frame_path = os.path.join(tmp_dir, '000000.jpg')
        image.convert('RGB').save(frame_path, 'JPEG', quality=95)
        return tmp_dir

    def _run_detect(
        self,
        image: Image.Image,
        prompt: str = None,
        points: Optional[List[List[float]]] = None,
        point_labels: Optional[List[int]] = None,
        obj_id: Optional[int] = None,
        bounding_boxes: Optional[List[List[float]]] = None,
        bounding_box_labels: Optional[List[int]] = None,
    ) -> SAM3ImageDetectionOutput:
        """Run SAM3 detection on a single image.

        Supports three prompt types (mutually exclusive):
        - **text**: ``prompt`` string (default, detector path)
        - **points**: ``points`` + ``point_labels`` + ``obj_id`` (tracker path, normalized 0-1)
        - **boxes**: ``bounding_boxes`` + ``bounding_box_labels`` (detector path, normalized xywh)

        IMPORTANT: ``close_session`` MUST be in a ``finally`` block.  SAM3's
        predictor caches frame features, grounding state, and tracker memory
        per session.  If ``add_prompt`` or inference raises and the session is
        not closed, that VRAM is leaked permanently, causing OOM under
        concurrent load.  (Unlike Reconstruct/Pi3, which is a stateless
        single forward pass with no session lifecycle.)
        """
        img_dir = self._save_image_to_dir(image)
        orig_w, orig_h = image.size

        # Acquire per-GPU file lock to prevent concurrent inference with
        # co-located actors (e.g. Reconstruct) that share the same physical GPU.
        try:
            with gpu_inference_lock():
                # SAM3's tracker is designed to run under bfloat16 autocast at all times
                # (sam3_tracking_predictor.py __init__ calls self.bf16_context.__enter__()).
                # That context is thread-local and is NOT inherited by asyncio.to_thread
                # worker threads.  Multiple tracker layers (maskmem_backbone.pix_feat_proj,
                # sam_mask_decoder.conv_s0, etc.) receive explicitly-cast bfloat16 tensors
                # and need matching autocast to avoid dtype mismatches.  We re-enter it here.
                autocast_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16)
                autocast_ctx.__enter__()
                outputs = None
                try:
                    with self.session_lock:
                        result = self.predictor.handle_request({
                            'type': 'start_session',
                            'resource_path': img_dir,
                        })
                        session_id = result['session_id']

                        try:
                            # Build prompt request based on input type.
                            # NOTE: Point prompts use the tracker path which requires
                            # a prior propagate_in_video pass (cached frame outputs).
                            # For single images this cache doesn't exist, so we convert
                            # foreground points to small boxes and use the detector path.
                            # Default output_prob_thresh=0.5 in SAM3 binarizes the
                            # mask after prob threshold, which silently zeroes
                            # out detections whose mask logits don't clear that
                            # bar -- even when the object was actually detected
                            # (out_obj_ids non-empty).  Lower it for image-level
                            # detection so legitimate masks are not lost.
                            prompt_req = {
                                'type': 'add_prompt',
                                'session_id': session_id,
                                'frame_index': 0,
                                'output_prob_thresh': 0.05,
                            }
                            if points is not None:
                                # Convert foreground points to small boxes (detector path)
                                box_size = 0.05  # 5% of image in each direction
                                boxes = []
                                for pt, lbl in zip(points, point_labels):
                                    if lbl == 1:  # foreground only
                                        cx, cy = pt
                                        xmin = max(0.0, cx - box_size)
                                        ymin = max(0.0, cy - box_size)
                                        w = min(box_size * 2, 1.0 - xmin)
                                        h = min(box_size * 2, 1.0 - ymin)
                                        boxes.append([xmin, ymin, w, h])
                                if boxes:
                                    prompt_req['bounding_boxes'] = boxes
                                    prompt_req['bounding_box_labels'] = [1] * len(boxes)
                                else:
                                    prompt_req['text'] = 'object'
                            elif bounding_boxes is not None:
                                prompt_req['bounding_boxes'] = bounding_boxes
                                prompt_req['bounding_box_labels'] = bounding_box_labels
                            else:
                                prompt_req['text'] = prompt

                            prompt_result = self.predictor.handle_request(prompt_req)

                            outputs = prompt_result['outputs']
                        finally:
                            self.predictor.handle_request({
                                'type': 'close_session',
                                'session_id': session_id,
                            })
                finally:
                    autocast_ctx.__exit__(None, None, None)
                    torch.cuda.empty_cache()
        finally:
            # Clean up temp dir outside GPU lock to minimize lock hold time
            import shutil
            shutil.rmtree(img_dir, ignore_errors=True)

        if outputs is None or len(outputs.get('out_obj_ids', [])) == 0:
            return SAM3ImageDetectionOutput(
                boxes=np.zeros((0, 4), dtype=np.float32),
                scores=np.zeros(0, dtype=np.float32),
                masks=np.zeros((0, orig_h, orig_w), dtype=bool),
                labels=[],
            )

        binary_masks = np.array(outputs['out_binary_masks'], dtype=bool)  # (N, H, W)

        # Convert xywh normalized boxes to xyxy pixel
        boxes_xywh = np.array(outputs['out_boxes_xywh'], dtype=np.float32)
        boxes_xyxy = np.zeros_like(boxes_xywh)
        boxes_xyxy[:, 0] = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2) * orig_w
        boxes_xyxy[:, 1] = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2) * orig_h
        boxes_xyxy[:, 2] = (boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2) * orig_w
        boxes_xyxy[:, 3] = (boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2) * orig_h

        scores = np.array(outputs['out_probs'], dtype=np.float32)
        n = binary_masks.shape[0]

        return SAM3ImageDetectionOutput(
            boxes=boxes_xyxy,
            scores=scores,
            masks=binary_masks,
            labels=[prompt] * n,
        )

    @AgentTool.document_output_class(SAM3ImageDetectionOutput)
    async def detect(
        self,
        image_source: str | Image.Image,
        prompt: str = None,
        points: Optional[List[List[float]]] = None,
        point_labels: Optional[List[int]] = None,
        obj_id: Optional[int] = None,
        bounding_boxes: Optional[List[List[float]]] = None,
        bounding_box_labels: Optional[List[int]] = None,
    ) -> AgentToolOutput:
        """
        Detects and segments objects in a single image using text, point, or box prompts.
        Args:
            image_source (str | Image.Image): Path to the image file or a PIL Image object.
            prompt (str): Text description of the object to detect (e.g., "dog", "red cup").
            points (List[List[float]]): Normalized 0-1 point coordinates [[x, y], ...] (tracker path).
            point_labels (List[int]): Per-point labels: 1=foreground, 0=background.
            obj_id (int): Object ID for point prompts (required when using points).
            bounding_boxes (List[List[float]]): Normalized xywh boxes [[xmin, ymin, w, h], ...].
            bounding_box_labels (List[int]): Per-box labels (1=foreground).
        """
        if isinstance(image_source, str):
            image_result = await self.image_loader.load_image.remote(image_source)
            if image_result.err:
                return image_result
            image = image_result.result
        else:
            image = image_source

        output = await asyncio.to_thread(
            self._run_detect,
            image,
            prompt=prompt,
            points=points,
            point_labels=point_labels,
            obj_id=obj_id,
            bounding_boxes=bounding_boxes,
            bounding_box_labels=bounding_box_labels,
        )
        return self.success(result=output)

    # ------------------------------------------------------------------------------------------------
    # Handlers of the SpatialPaw pipeline (not part of SpatialClaw):
    #   detect_batch    : ONE session, image-mode text detection for (frame, prompt) pairs.
    #   track_instances : ONE session, one obj_id per object registered with point prompts on its own
    #                     reference frame, then ONE propagation.
    # ------------------------------------------------------------------------------------------------
    MIN_PIXELS = 16      # a detection smaller than this is ignored
    REG_MIN_IOU = 0.7    # registration mask vs detection mask; below this a corrective click is added
    REG_MAX_ROUNDS = 4

    @contextmanager
    def _session(self, frames_dir: str):
        """Open one predictor session on a directory of JPEG frames -> (session_id, number of frames).
        Same locking / autocast / cleanup as _run_detect; the directory is removed at the end."""
        n = len([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])
        try:
            with gpu_inference_lock():
                autocast_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16)
                autocast_ctx.__enter__()
                try:
                    with self.session_lock:
                        session_id = self.predictor.handle_request(
                            {'type': 'start_session', 'resource_path': frames_dir})['session_id']
                        try:
                            yield session_id, n
                        finally:
                            self.predictor.handle_request({'type': 'close_session', 'session_id': session_id})
                finally:
                    autocast_ctx.__exit__(None, None, None)
                    torch.cuda.empty_cache()
        finally:
            shutil.rmtree(frames_dir, ignore_errors=True)

    @staticmethod
    def _instances(out) -> list:
        """Predictor outputs of one frame -> [(obj_id, mask (H, W) bool, score, box_xywh normalised)]."""
        def to_np(x):
            return x.detach().float().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
        if out is None:
            return []
        ids = to_np(out.get('out_obj_ids', [])).astype(int).tolist()
        if not ids:
            return []
        masks = to_np(out['out_binary_masks']).astype(bool)
        probs = to_np(out['out_probs']) if out.get('out_probs') is not None else np.ones(len(ids))
        boxes = to_np(out['out_boxes_xywh']) if out.get('out_boxes_xywh') is not None else np.zeros((len(ids), 4))
        return [(ids[j], masks[j], float(probs[j]) if j < len(probs) else 1.0,
                 [float(v) for v in boxes[j]] if j < len(boxes) else [0.0] * 4) for j in range(len(ids))]

    @staticmethod
    def _inner_point(mask: np.ndarray) -> tuple:
        """Innermost pixel of a mask (largest distance to its border) -> (x, y) in pixels."""
        dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(int(dt.argmax()), dt.shape)
        return int(x), int(y)

    @staticmethod
    def _fit(mask: np.ndarray, hw: tuple) -> np.ndarray:
        if mask.shape == tuple(hw):
            return mask.astype(bool)
        return cv2.resize(mask.astype(np.uint8), (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST).astype(bool)

    def _detect_pairs(self, session_id: str, n: int, pairs: list) -> list:
        results = []
        for frame, prompt in pairs:
            frame = int(frame)
            if not 0 <= frame < n:
                raise ValueError(f'detect_batch: frame {frame} is outside 0..{n - 1}')
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f'detect_batch: empty prompt {prompt!r}')
            out = self.predictor.handle_request({
                'type': 'add_prompt', 'session_id': session_id, 'frame_index': frame,
                'text': prompt, 'output_prob_thresh': 0.05,   # same threshold as _run_detect
            })['outputs']
            inst = self._instances(out)
            self.predictor.handle_request({'type': 'reset_session', 'session_id': session_id})
            usable = [j for j, (_, m, _, _) in enumerate(inst) if int(m.sum()) >= self.MIN_PIXELS]
            top = max(usable, key=lambda j: inst[j][2]) if usable else -1
            results.append({
                'frame': frame, 'prompt': prompt,
                'scores': np.asarray([p for _, _, p, _ in inst], dtype=np.float32),
                'boxes_xywh': np.asarray([b for _, _, _, b in inst], dtype=np.float32).reshape(-1, 4),
                'pixels': [int(m.sum()) for _, m, _, _ in inst],
                'top': top,                                    # index of the best usable instance, -1 = none
                'mask': inst[top][1] if top >= 0 else np.zeros((0, 0), dtype=bool),
            })
        return results

    def _register(self, session_id: str, obj_id: int, frame: int, det_mask: np.ndarray) -> tuple:
        """Point prompt (innermost point of the detected mask) for obj_id on its reference frame; corrective
        clicks while the returned mask differs from the detected one. -> (info, registration mask)."""
        H, W = det_mask.shape
        points, labels, history = [self._inner_point(det_mask)], [1], []
        got = np.zeros_like(det_mask)
        for rnd in range(self.REG_MAX_ROUNDS):
            out = self.predictor.handle_request({
                'type': 'add_prompt', 'session_id': session_id, 'frame_index': int(frame), 'obj_id': int(obj_id),
                'points': [[x / W, y / H] for x, y in points], 'point_labels': labels, 'clear_old_points': True,
            })['outputs']
            mine = [m for i, m, _, _ in self._instances(out) if i == obj_id]
            got = self._fit(mine[0], (H, W)) if mine else np.zeros_like(det_mask)
            union = np.logical_or(got, det_mask).sum()
            history.append(round(float(np.logical_and(got, det_mask).sum() / union) if union else 1.0, 3))
            if history[-1] >= self.REG_MIN_IOU or rnd == self.REG_MAX_ROUNDS - 1:
                break
            missed, extra = det_mask & ~got, got & ~det_mask
            if missed.sum() >= extra.sum() and missed.sum() > 0:
                points.append(self._inner_point(missed))
                labels.append(1)
            elif extra.sum() > 0:
                points.append(self._inner_point(extra))
                labels.append(0)
            else:
                break
        return {'reg_iou': history, 'clicks': len(points)}, got

    def _track_registered(self, session_id: str, n: int, objects: list) -> dict:
        """objects: [{'frame': reference frame, 'mask': (H, W) bool detection mask}], obj_id = position.
        -> {'masks': (n, len(objects), H, W) bool, 'registration': [...], 'start', 'direction', 'n_yields'}."""
        import time
        if not objects:
            raise ValueError('track_instances: no objects')
        dets = [np.asarray(o['mask']).astype(bool) for o in objects]
        frames = [int(o['frame']) for o in objects]
        hw = dets[0].shape
        for k, d in zip(frames, dets):
            if not 0 <= k < n:
                raise ValueError(f'track_instances: frame {k} is outside 0..{n - 1}')
            if d.ndim != 2 or d.shape != hw or not d.any():
                raise ValueError('track_instances: every object needs a non-empty (H, W) mask of the same size')
        # Point prompts alone output only the prompt frame: _build_sam2_output() returns {} for frames with no
        # entry in cached_frame_outputs (entries are otherwise made by a text propagation). Fill it first.
        self.predictor._get_session(session_id)['state']['cached_frame_outputs'] = {f: {} for f in range(n)}
        t0 = time.time()
        masks = np.zeros((n, len(objects)) + hw, dtype=bool)
        registration, reg_masks = [], []
        for oid, (k, d) in enumerate(zip(frames, dets)):
            info, rm = self._register(session_id, oid, k, d)
            registration.append(info)
            reg_masks.append(rm)
        t1 = time.time()
        start, direction, n_yields = min(frames), None, 0
        if n > 1:
            # 'both' started on the LAST frame outputs only that frame -> go backward only.
            direction = 'backward' if start == n - 1 else 'both'
            for item in self.predictor.handle_stream_request({
                    'type': 'propagate_in_video', 'session_id': session_id, 'propagation_direction': direction,
                    'start_frame_index': start, 'max_frame_num_to_track': None}):
                f = int(item['frame_index'])
                n_yields += 1
                for oid, m, _, _ in self._instances(item['outputs']):
                    if 0 <= oid < len(objects) and 0 <= f < n:
                        m = self._fit(m, hw)
                        if m.any() or not masks[f, oid].any():
                            masks[f, oid] = m
            if n_yields == 0:
                raise RuntimeError('track_instances: the propagation returned no frames')
        for oid, k in enumerate(frames):          # reference frame: keep the registration mask if nothing came out
            if not masks[k, oid].any():
                masks[k, oid] = reg_masks[oid]
        return {'masks': masks, 'registration': registration, 'start': start, 'direction': direction,
                'n_yields': n_yields, 'time_s': {'register': round(t1 - t0, 3), 'propagate': round(time.time() - t1, 3)}}

    def _run_detect_batch(self, video_source: str, frame_indices: Optional[List[int]], pairs: list) -> dict:
        import time
        t0 = time.time()
        frames_dir, _ = self._extract_frames_to_dir(video_source, frame_indices=frame_indices)
        with self._session(frames_dir) as (session_id, n):
            t1 = time.time()
            results = self._detect_pairs(session_id, n, pairs)
            torch.cuda.synchronize()
        return {'results': results, 'num_frames': n,
                'time_s': {'open': round(t1 - t0, 3), 'detect': round(time.time() - t1, 3)}}

    def _run_track_instances(self, video_source: str, frame_indices: Optional[List[int]], objects: list) -> dict:
        import time
        t0 = time.time()
        frames_dir, _ = self._extract_frames_to_dir(video_source, frame_indices=frame_indices)
        with self._session(frames_dir) as (session_id, n):
            t1 = time.time()
            out = self._track_registered(session_id, n, objects)
            torch.cuda.synchronize()
        out['num_frames'] = n
        out['time_s']['open'] = round(t1 - t0, 3)
        return out

    async def detect_batch(self, video_source: str, frame_indices: Optional[List[int]] = None,
                           pairs: Optional[list] = None) -> AgentToolOutput:
        """
        Image-mode text detection for several (frame, prompt) pairs in ONE session of the given frames.
        Args:
            video_source (str): Path to the video file.
            frame_indices (Optional[List[int]]): Video frames that make up the session (strictly increasing). None = all.
            pairs (list): [[k, prompt], ...]; k = position in the session frames (0-based).
        Returns a dict: results (one per pair: frame, prompt, scores, boxes_xywh, pixels, top, mask of the top
        instance), num_frames, time_s.
        """
        return self.success(result=await asyncio.to_thread(
            self._run_detect_batch, video_source, frame_indices, list(pairs or [])))

    async def track_instances(self, video_source: str, frame_indices: Optional[List[int]] = None,
                              objects: Optional[list] = None) -> AgentToolOutput:
        """
        Track several objects in ONE session with ONE propagation. Object j gets obj_id j and is registered with
        point prompts on its own reference frame (the innermost point of its detection mask, plus corrective clicks).
        Args:
            video_source (str): Path to the video file.
            frame_indices (Optional[List[int]]): Video frames that make up the session. None = all.
            objects (list): [{"frame": k, "mask": (H, W) bool}, ...]; k = position in the session frames.
        Returns a dict: masks (T, N, H, W) bool, registration, start, direction, n_yields, num_frames, time_s.
        A single-frame session is not propagated (the registration masks are returned).
        """
        return self.success(result=await asyncio.to_thread(
            self._run_track_instances, video_source, frame_indices, list(objects or [])))

    def warm_up(self) -> None:
        """The first predictor calls after loading are slow (about 16 s). Run both handlers once on two synthetic
        frames. Called by launch_gpu_server after the models are loaded; a failure is only printed."""
        import time
        t0 = time.time()
        try:
            frames_dir = tempfile.mkdtemp(prefix='sam3_warm_')
            frame = np.full((256, 256, 3), 40, dtype=np.uint8)
            frame[80:180, 90:170] = (220, 60, 60)
            for k in range(2):
                Image.fromarray(frame).save(os.path.join(frames_dir, f'{k:06d}.jpg'), 'JPEG', quality=95)
            box = np.zeros((256, 256), dtype=bool)
            box[80:180, 90:170] = True
            with self._session(frames_dir) as (session_id, n):
                self._detect_pairs(session_id, n, [[0, 'red box']])
                self._track_registered(session_id, n, [{'frame': 0, 'mask': box}])
            print(f'[SAM3] warm-up done in {time.time() - t0:.1f}s', flush=True)
        except Exception as exc:
            print(f'[SAM3] warm-up failed ({type(exc).__name__}: {exc}); the first call will be slow', flush=True)
