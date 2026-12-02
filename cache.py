"""Cache layout: where each file of a QA lives and what it is called. Other modules ask here instead of building paths.

QA level     cache/<key(bench, sample_id)>/   one directory per QA; `d` below is that directory.
             MMSI-Video keeps one sub-directory per video (v1, v2, ...) with the same files inside, and `d` is then
             that sub-directory.
Scene level  cache/scenes/<scene_key>/     reconstruction and SAM masks shared by the QAs with the same frames; SceneStore.
"""
import hashlib
import os
import re
import threading
from collections import OrderedDict
from concurrent.futures import Future
from pathlib import Path

from common import IMAGE_MAX_LONG_EDGE, ROOT, digest, key

CACHE = Path(os.environ.get("SPATIALPAW_CACHE_DIR") or ROOT / "cache")


# ------------------------------------------------------------- QA level ----
def qa_dir(bench, sample_id):
    return CACHE / key(bench, sample_id)


def video_dir(d, i):
    """Sub-directory of video i (0-based) of an MMSI-Video QA."""
    return d / f"v{i + 1}"


# media stage
def media(d):
    return d / "media.json"


def seq_video(d):
    """Frame sequence written as an mp4 for SAM3 (image benches, MMSI frames)."""
    return d / "seq.mp4"


def seq_video_partial(d):
    return d / "seq.partial.mp4"


# planner
def plan(d):
    return d / "plan.json"


def plan_attempts(d):
    return d / "plan_attempts.json"


# SAM 3.1 masks: one mask file and one audit file per planned object, named by the object's sam_prompt.
# Only the final masks of a QA are stored (segment.save_masks); attempts of the planner retry loop are not.
# Name rule: mask_<slug>-<hash>, slug = sam_prompt lowercased, whitespace -> "_", other characters dropped (max 40),
# hash = first 8 hex digits of sha256(exact sam_prompt). If another object of the same plan has the same sam_prompt,
# the object's name is appended the same way: ...--<slug>-<hash>.
def _slug(text):
    return re.sub(r"[^a-z0-9_]", "", re.sub(r"\s+", "_", text.strip().lower()))[:40] or "obj"


def _tag(text):
    return f"{_slug(text)}-{hashlib.sha256(text.encode()).hexdigest()[:8]}"


def mask_key(obj, plan):
    """File-name key of one planned object; `plan` is needed to see whether its sam_prompt is shared."""
    shared = sum(o["sam_prompt"] == obj["sam_prompt"] for o in plan["objects"]) > 1
    return _tag(obj["sam_prompt"]) + (f"--{_tag(obj['name'])}" if shared else "")


def mask(d, obj, plan):
    return d / f"mask_{mask_key(obj, plan)}.npz"


def mask_partial(d, obj, plan):
    return d / f"mask_{mask_key(obj, plan)}.partial"


def mask_audit(d, obj, plan):
    return d / f"mask_{mask_key(obj, plan)}_audit.json"


# TextGraph and the geometry stage's bookkeeping
def tg(d):
    return d / "tg.json"


def geometry_lock(d):
    return d / ".geometry.lock"


# ---------------------------------------------------------- scene level ----
# A scene = the sampled frames of one QA (one video of an MMSI QA). The DA3 reconstruction and the SAM 3.1 masks
# depend only on those frames (and the mask on its sam_prompt), not on the question, so QAs with the same frames share
# them. Layout: cache/scenes/<scene_key>/recon.npz (optional, reconstruct.DISK) and one mask + audit file per tracked
# sam_prompt and SAM policy version.
def scene_key(media):
    """`media` = the media dict (or the group of an image / MMSI QA) whose frames are reconstructed."""
    return digest([media["frames"], media["frame_indices"], IMAGE_MAX_LONG_EDGE, "da3"])[:16]


def scene_dir(skey):
    return CACHE / "scenes" / skey


def scene_recon(skey):
    return scene_dir(skey) / "recon.npz"


def scene_mask(skey, sam_prompt, version):
    return scene_dir(skey) / f"mask_{_tag(sam_prompt)}__{version}.npz"


def scene_mask_audit(skey, sam_prompt, version):
    return scene_dir(skey) / f"mask_{_tag(sam_prompt)}__{version}_audit.json"


_scene_locks, _scene_locks_guard = {}, threading.Lock()


def scene_lock(skey):
    """In-process lock of one scene: QAs of the same scene track one after another, so the later one sees the masks
    of the earlier one instead of tracking the same label twice."""
    with _scene_locks_guard:
        return _scene_locks.setdefault(skey, threading.Lock())


class SceneStore:
    """In-memory store of the most recently used `size` scenes (LRU). get(key, compute): the first caller computes,
    callers that ask for the same key meanwhile wait for that result; a failure is raised to all of them and is not
    kept, so the next call computes again."""

    def __init__(self, size):
        self.size, self._lock, self._items = size, threading.Lock(), OrderedDict()   # key -> Future

    def has(self, key):
        with self._lock:
            return key in self._items

    def get(self, key, compute):
        with self._lock:
            fut = self._items.get(key)
            owner = fut is None
            if owner:
                fut = self._items[key] = Future()
                while len(self._items) > self.size:
                    self._items.popitem(last=False)          # waiters of an evicted entry still hold its Future
            else:
                self._items.move_to_end(key)
        if owner:
            try:
                fut.set_result(compute())
            except BaseException as exc:
                with self._lock:
                    if self._items.get(key) is fut:
                        del self._items[key]
                fut.set_exception(exc)
        return fut.result()
