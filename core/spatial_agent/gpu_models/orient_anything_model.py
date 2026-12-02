# Copyright (c) 2026, the SpatialPaw authors. Written for the spatial_agent package, which is derived from SpatialClaw (NVIDIA).
# For non-commercial scientific research use only; license terms in LICENSE (the same terms as core/LICENSE).
"""Optional Orient Anything GPU endpoint used only by TextGraph object views."""

import os
from pathlib import Path

import numpy as np
from PIL import Image

from spatial_agent.gpu_models.base import AgentTool, gpu_inference_lock


def make_oa_input(image, mask, pad_ratio=0.10):
    """Verified mask crop: white background, 10% bounding-box margin."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != rgb.shape[:2]:
        raise ValueError("Orient Anything mask/image dimensions differ.")
    ys, xs = np.nonzero(mask)
    if len(xs) < 400:
        return None
    h, w = mask.shape
    px, py = int((xs.max() - xs.min()) * pad_ratio), int((ys.max() - ys.min()) * pad_ratio)
    box = (max(0, int(xs.min()) - px), max(0, int(ys.min()) - py),
           min(w, int(xs.max()) + px + 1), min(h, int(ys.max()) + py + 1))
    canvas = rgb.copy()
    canvas[~mask] = 255
    return Image.fromarray(canvas).crop(box), box


class OrientAnythingModel(AgentTool):
    CPU_CONSUMED = 0.5
    VRAM_CONSUMED = 1.3

    def __init__(self, image_loader=None, *, checkpoint_dir=None, device=None):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoImageProcessor
        from third_party.orient_anything.vision_tower import DINOv2_MLP

        self.device = device or os.environ.get("SPATIAL_AGENT_OA_DEVICE", "cuda")
        # Hugging Face cache directory that holds Viglong/Orient-Anything and facebook/dinov2-large
        # (unset = the default Hugging Face cache). Both are loaded offline.
        cache = checkpoint_dir or os.environ.get("SPATIAL_AGENT_OA_CHECKPOINT_DIR")
        cache = str(Path(cache)) if cache else None
        self.model = DINOv2_MLP("large", 1024, 722, True, False, False, cache_dir=cache)
        self.checkpoint = hf_hub_download("Viglong/Orient-Anything", "croplargeEX2/dino_weight.pt", cache_dir=cache, local_files_only=True)
        self.model.load_state_dict(torch.load(self.checkpoint, map_location="cpu", weights_only=True))
        self.model.eval().to(self.device)
        self.processor = AutoImageProcessor.from_pretrained("facebook/dinov2-large", cache_dir=cache, local_files_only=True)

    def estimate_facing(self, image, mask):
        """Return azimuth_deg/polar_deg/confidence or a semantic mask error.

        az=0 toward camera, az=90 image-left. Confidence never gates the result.
        Inference/runtime failures propagate instead of fabricating a direction.
        """
        import torch

        mask = np.asarray(mask, dtype=bool)
        crop_result = make_oa_input(image, mask)
        if crop_result is None:
            return {"error": "mask absent" if not mask.any() else "mask too small"}
        crop, box = crop_result
        w, h = crop.size
        crop = crop.resize((max(1, round(w * 512 / max(w, h))), max(1, round(h * 512 / max(w, h)))), Image.Resampling.LANCZOS)
        # Shared with SAM/DA3 in the server, so simultaneous tools cannot overlap.
        with gpu_inference_lock(), torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
            pixels = self.processor(images=crop, return_tensors="pt")["pixel_values"].to(self.device)
            pred = self.model({"pixel_values": pixels})
            if tuple(pred.shape) != (1, 722):
                raise ValueError(f"Unexpected Orient Anything output shape: {pred.shape}")
            return {"azimuth_deg": float(pred[0, :360].argmax()),
                    "polar_deg": float(pred[0, 360:540].argmax()) - 90,
                    "confidence": float(pred[0, -2:].softmax(-1)[0]),
                    "crop_bbox": list(box), "input_mode": "mask_crop"}
