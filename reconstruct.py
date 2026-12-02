"""DA3 reconstruction of the sampled frames (depends only on the frames, not on the question or the plan).
It is cached per scene (cache.scene_key): in memory in STORE, and on disk only when SCENE_DISK=1."""
import os

import numpy as np

import cache
from common import IMAGE_MAX_LONG_EDGE

# A 32-frame reconstruction is about 230-290 MB. The QAs of one scene run next to each other (planning.by_scene),
# so a few entries are enough; raise it when more geometry workers than this run at once.
STORE = cache.SceneStore(int(os.environ.get("SCENE_STORE_SIZE", "4")))
# Disk copy (cache/scenes/<key>/recon.npz, uncompressed, same size as in memory): off by default because 7 x 400 QAs
# would need several hundred GB. Turn on for small runs that must survive a restart.
DISK = os.environ.get("SCENE_DISK", "") == "1"


def input_images(media):
    from spatial_agent.kernel_types.input_images import InputImages
    return InputImages(media["frames"], media["frame_indices"], max_edge=IMAGE_MAX_LONG_EDGE, backend="da3")


def _arrays(recon):
    return {"points": recon.points.points, "points_conf": recon.points.confidence, "depth": recon.depth.depth,
            "depth_conf": recon.depth.confidence, "fx": recon.intrinsics.fx, "fy": recon.intrinsics.fy,
            "cx": recon.intrinsics.cx, "cy": recon.intrinsics.cy, "poses": recon.extrinsics.camera_poses,
            "gravity": recon.gravity_direction, "rgb": recon._rgb}


def freeze(recon):
    """The reconstruction is shared by the QAs of a scene: make its arrays read-only, so that code that writes
    into them fails loudly instead of changing the next QA's geometry."""
    for a in _arrays(recon).values():
        if isinstance(a, np.ndarray):
            a.flags.writeable = False
    return recon


def save(recon, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, **_arrays(recon), frame_indices=np.asarray(recon.frame_indices, dtype=np.int64),
                 metric_scale=np.float64(recon.metric_scale), is_video=np.bool_(recon._is_video),
                 fps=np.float64(np.nan if recon._fps is None else recon._fps))
    tmp.replace(path)


def load(path, tools, images):
    """Rebuild the Reconstruction saved by save() (all of its data are local numpy arrays)."""
    from spatial_agent.kernel_types.per_frame_types import (PerFrameDepth, PerFrameExtrinsics, PerFrameIntrinsics,
                                                            PerFramePointMap, Reconstruction)
    with np.load(path, allow_pickle=False) as z:
        fi = [int(x) for x in z["frame_indices"]]
        fps = float(z["fps"])
        return Reconstruction(
            points=PerFramePointMap(z["points"], z["points_conf"], fi), depth=PerFrameDepth(z["depth"], z["depth_conf"], fi),
            intrinsics=PerFrameIntrinsics(z["fx"], z["fy"], z["cx"], z["cy"], fi),
            extrinsics=PerFrameExtrinsics(z["poses"], fi), metric_scale=float(z["metric_scale"]),
            gravity_direction=z["gravity"], rgb=z["rgb"], frame_indices=fi, segmenter=tools.SAM3,
            input_images=[getattr(f, "image", f) for f in images], is_video=bool(z["is_video"]),
            fps=None if np.isnan(fps) else fps)


def run(tools, images, media):
    """Reconstruction of the scene of `media`: from STORE if another QA of the scene already made it (a QA that asks
    while it is being made waits for it), else from disk (SCENE_DISK=1), else DA3. A failure is not cached."""
    skey = cache.scene_key(media)

    def compute():
        path = cache.scene_recon(skey)
        if DISK and path.exists():
            recon = load(path, tools, images)
        else:
            recon = tools.Reconstruct.reconstruct(images)
            if DISK:
                save(recon, path)
        if [int(x) for x in recon.frame_indices] != media["frame_indices"]:
            raise ValueError("Reconstruction changed the sampled frames")
        return freeze(recon)
    return STORE.get(skey, compute)
