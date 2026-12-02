"""Media preparation: frame selection, SAM video paths, frame-sequence videos."""
import os
import re

import numpy as np

import cache
from common import DATA_ROOT, IMAGE_BENCHES, MAX_FRAMES, SAM_VIDEO_ROOT, VLM4D_ROOT, read, save


def sam_video_path(video):
    """Path of a benchmark video as the tool server sees it."""
    real = os.path.realpath(video)
    for sub in ("DSI-Bench", "OSI-Bench"):
        target = os.path.realpath(DATA_ROOT / sub)
        if real.startswith(target + "/"):
            return SAM_VIDEO_ROOT + "/" + sub + real[len(target):]
    if real.startswith(os.path.realpath(VLM4D_ROOT) + "/"):
        return video
    raise ValueError(f"video outside DSI/OSI/VLM4D data roots: {video}")


def prepare_media(name, bench, sample):
    """Frames of one QA (at most 32, uniformly sampled) and what the later stages need -> cache/<key>/media.json."""
    from spatial_agent.entrypoints.cot_baseline import _select_key_frames
    d = cache.qa_dir(name, sample.sample_id)
    path = cache.media(d)
    if path.exists():
        return read(path)
    if name in IMAGE_BENCHES or name == "mmsivideo":
        media = prepare_media_images(name, bench, sample)
        save(path, media)
        return media
    sample.ensure_frames_loaded()
    n = len(sample.images)
    if n == 0:
        raise RuntimeError("no frames extracted")
    keys = _select_key_frames(sample.images, MAX_FRAMES)
    pos = list(range(n)) if n <= MAX_FRAMES else [int(i * (n / MAX_FRAMES)) for i in range(MAX_FRAMES)]
    if [sample.images[p] for p in pos] != keys:
        raise RuntimeError("frame selection mismatch vs cot_baseline")
    fi = [int(sample.frame_indices[p]) for p in pos]
    media = {"benchmark": name, "id": str(sample.sample_id), "video": sample.video,
             "sam_video": sam_video_path(sample.video), "frames": keys, "positions": pos,
             "frame_indices": fi, "fps": float(sample.fps), "total_frames": int(sample.total_video_frames),
             "n_extracted": n, "timestamps_s": [i / float(sample.fps) for i in fi],
             "question": sample.question, "choices": getattr(sample, "choices", None),
             "data_specific_prompt": bench.data_specific_prompt}
    save(path, media)
    return media


MMSI_NAME = re.compile(r"^(\d+):(\d+(?:\.\d+)?)_frame_")


def _group(frames, question, choices, **kw):
    n = len(frames)
    g = {"frames": frames, "frame_indices": list(range(n)), "fps": 1.0, "total_frames": n,
         "timestamps_s": [float(i) for i in range(n)], "sam_video": None, "time_source": "sequence_1fps",
         "question": question, "choices": choices, "planner_labels": "plain", "video_label": None}
    g.update(kw)
    return g


def prepare_media_images(name, bench, sample):
    """Image benchmarks (images = 1 fps frame sequence) and MMSI-Video (one group per video)."""
    from spatial_agent.entrypoints.cot_baseline import _select_key_frames
    allp = list(sample.images)
    if not allp:
        raise RuntimeError("no images")
    keys = _select_key_frames(allp, MAX_FRAMES)
    pos = list(range(len(allp))) if len(allp) <= MAX_FRAMES else [int(i * (len(allp) / MAX_FRAMES)) for i in range(MAX_FRAMES)]
    if [allp[p] for p in pos] != keys:
        raise RuntimeError("frame selection mismatch vs cot_baseline")
    choices = getattr(sample, "choices", None)
    media = {"benchmark": name, "id": str(sample.sample_id), "frames": keys, "positions": pos,
             "n_extracted": len(allp), "question": sample.question, "choices": choices,
             "data_specific_prompt": bench.data_specific_prompt,
             "kind": "mmsi" if name == "mmsivideo" else "images"}
    if name != "mmsivideo":
        media["groups"] = [_group(keys, sample.question, choices)]
        return media
    ig = getattr(sample, "image_groups", None) or [allp]
    bounds, start = [], 0
    for g in ig:
        bounds.append((start, start + len(g)))
        start += len(g)
    groups = []
    for vi, (a, b) in enumerate(bounds):
        sel = [i for i, p in enumerate(pos) if a <= p < b]
        frames = [keys[i] for i in sel]
        g = _group(frames, sample.question, choices, planner_labels="t",
                   video_label=f"{vi + 1} of {len(bounds)}", image_range=[sel[0] + 1, sel[-1] + 1] if sel else None)
        times = []
        for f in frames:
            m = MMSI_NAME.match(os.path.basename(f))
            times.append(int(m.group(1)) * 60 + float(m.group(2)) if m else None)
        idx = [int(round(t * 100)) for t in times if t is not None]
        if frames and len(idx) == len(frames) and all(y > x for x, y in zip(idx, idx[1:])):
            g.update(frame_indices=idx, fps=100.0, total_frames=idx[-1] + 1,
                     timestamps_s=[i / 100.0 for i in idx], time_source="filename_timestamp")
        groups.append(g)
    media["groups"] = groups
    return media


def seq_video(d, imgs):
    """Non-video inputs (images / MMSI frames): write the frame sequence as a 1-frame-per-frame mp4
    (cot-resized images, all resized to the first image's size) so SAM3 video tracking sees the same
    frames the answerer / DA3 see. Frame k of the mp4 = frame k of the sequence."""
    import cv2
    path = cache.seq_video(d)
    if path.exists():
        return str(path)
    w, h = imgs[0].size
    tmp = cache.seq_video_partial(d)
    tmp.parent.mkdir(parents=True, exist_ok=True)      # MMSI: d is the per-video dir (v1, v2, ...), not created yet on a fresh cache
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 1.0, (w, h))
    for im in imgs:
        vw.write(cv2.cvtColor(np.asarray(im.convert("RGB").resize((w, h))), cv2.COLOR_RGB2BGR))
    vw.release()
    os.replace(tmp, path)
    return str(path)
