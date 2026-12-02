# Derived from SpatialClaw. Copyright (c) 2026-Present, NVIDIA Corporation & affiliates.
# Modifications Copyright (c) 2026, the SpatialPaw authors.
# For non-commercial scientific research use only; license terms in core/LICENSE.
"""CoT baseline: single VLM call per sample, no agent loop or tools.

Usage::

    python -m spatial_agent.entrypoints.cot_baseline \
        --dataset spatial_agent/config/dataset/erqa.json \
        --model spatial_agent/config/model/qwen3.5-122b-a10b.json \
        --concurrency 32
"""

import os
from typing import List, Optional

from PIL import Image


# ── prompt ──────────────────────────────────────────────────────────────────

COT_SYSTEM_PROMPT = """\
You are an expert visual spatial reasoning assistant.

You will be given one or more images (video frames) and a multiple-choice question about spatial relationships, motion, geometry, or scene understanding.

**Instructions:**
1. Carefully examine ALL provided images.
2. Reason step-by-step about the spatial relationships, motion, distances, orientations, or other relevant aspects.
3. After your reasoning, output your final answer as a single uppercase letter inside \\boxed{}, e.g. \\boxed{A}.

Important:
- Consider temporal ordering of frames (earlier frames come first).
- Pay attention to camera motion, object motion, and spatial layout.
- If frames show a video sequence, reason about how objects and the scene change over time.
"""

# ── helpers ─────────────────────────────────────────────────────────────────

def _select_key_frames(
    image_paths: List[str], max_frames: int = 8
) -> List[str]:
    """Uniformly sample up to *max_frames* from *image_paths*."""
    n = len(image_paths)
    if n <= max_frames:
        return image_paths
    step = n / max_frames
    indices = [int(i * step) for i in range(max_frames)]
    return [image_paths[i] for i in indices]


def _load_images(
    paths: List[str], max_long_edge: Optional[int] = 768
) -> List[Image.Image]:
    """Load PIL images from disk, resizing onto the Pi3 grid if requested."""
    from spatial_agent.gpu_models.image_resize import resize_for_input_images

    imgs: List[Image.Image] = []
    for p in paths:
        if not os.path.exists(p):
            continue
        img = Image.open(p).convert("RGB")
        if max_long_edge:
            img = resize_for_input_images(img, max_long_edge)
        imgs.append(img)
    return imgs


def _extract_boxed(text: str) -> str:
    """Strip \\boxed{...} wrapper from LLM output, returning the inner content."""
    import re
    m = re.search(r"\\boxed\{(.+)\}", text, re.DOTALL)
    return m.group(1).strip() if m else text


def _build_question(sample, benchmark, prompt_style: str = "cot") -> str:
    """Assemble the user-facing question text (question + choices)."""
    parts = [sample.question]

    if prompt_style == "cot":
        parts.append("")
        parts.append(benchmark.data_specific_prompt)

    # Append choices
    if hasattr(sample, "choices") and sample.choices:
        parts.append("")
        if isinstance(sample.choices, dict):
            for letter, text in sample.choices.items():
                parts.append(f"{letter}. {text}")
        elif isinstance(sample.choices, list):
            for i, text in enumerate(sample.choices):
                parts.append(f"{chr(65 + i)}. {text}")

    parts.append("")
    if prompt_style == "cot":
        parts.append("Think step-by-step, then provide your final answer inside \\boxed{}.")
    else:
        parts.append("Answer with a single letter.")
    return "\n".join(parts)
