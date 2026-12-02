"""SAM 3.1: detect and track the planned objects; save / load the final masks of a QA."""
import time

import numpy as np

import cache
from common import read, save


# Detection on candidate frames -> point prompts -> one propagation (track_objects).
ALL_FRAMES_MAX = 12        # with at most this many frames, every frame is a candidate
POLICY = {"version": "detect_points_v1", "all_frames_max": ALL_FRAMES_MAX}


def policy():
    """Policy record (stored in every audit; a saved mask is reused only if it matches)."""
    return POLICY


def candidates(obj, n):
    """Frames where an object is looked for: every frame when there are few (n <= ALL_FRAMES_MAX), otherwise the
    planner's candidate frames ("anchors")."""
    if n <= ALL_FRAMES_MAX:
        return list(range(n))
    return list(obj["anchors"])


def track_objects(tools, images, row, plan, memo=None, stats=None):
    """Track every planned object. Writes nothing: the caller saves once, when the plan is final (save_masks).
    -> (objects: {name: masks (T, 1, H, W) bool}, statuses: {name: status}, audits: {name: audit}).
    Objects SAM3 did not detect on any candidate frame have status "missing" and are not in `objects`.

    One path for every benchmark (SAM 3.1, POLICY "detect_points_v1"), two server calls per plan:
      1. detect_batch: text detection of each object's sam_prompt on its candidate frames (one session). The frame
         with the highest detection score becomes the object's reference frame (ties: the earlier candidate).
      2. track_instances: the detected objects are registered with point prompts on their own reference frames
         and propagated once (one session). A single frame is not propagated.
    A server failure raises; it is never turned into "missing".

    `memo` (a dict kept by the caller over the planner attempts of one QA, or shared by the QAs of one scene)
    holds the result per sam_prompt: a tracked object is never tracked again (whatever its candidate frames); a
    missing one is looked for again only on candidate frames that were not looked at before.
    `stats` (optional dict) accumulates detect_s / track_s / detect_calls / track_calls / pairs."""
    n = len(images)
    memo = {} if memo is None else memo
    stats = {} if stats is None else stats
    todo = {}                                                    # sam_prompt -> candidate frames still to look at
    for obj in plan["objects"]:
        prev = memo.get(obj["sam_prompt"])
        if prev is not None and prev[0] is not None:             # already tracked: reused whatever the candidates
            continue
        looked = prev[1]["candidates"] if prev else {}           # missing so far: only frames not looked at yet
        cands = todo.setdefault(obj["sam_prompt"], [])
        cands += [k for k in candidates(obj, n) if str(k) not in looked and k not in cands]
    todo = {prompt: cands for prompt, cands in todo.items() if cands}
    if todo:
        for prompt, (masks, audit) in _detect_and_track(tools.SAM3, row, todo, stats).items():
            if prompt in memo:
                audit["candidates"] = {**memo[prompt][1]["candidates"], **audit["candidates"]}
            memo[prompt] = (masks, audit)
    objects, statuses, audits = {}, {}, {}
    for obj in plan["objects"]:
        masks, audit = memo[obj["sam_prompt"]]
        audits[obj["name"]] = {**audit, "planner_anchors": list(obj["anchors"])}
        statuses[obj["name"]] = audit["status"]
        if masks is not None:
            objects[obj["name"]] = masks
    return objects, statuses, audits


def _add(stats, **kw):
    for k, v in kw.items():
        stats[k] = stats.get(k, 0) + v


def _detect_and_track(sam3, row, todo, stats):
    """todo: {sam_prompt: candidate frames} -> {sam_prompt: (masks or None, audit)}. Two server calls at most."""
    pairs = [(k, prompt) for prompt, cands in todo.items() for k in cands]
    t = time.monotonic()
    det = sam3.detect_batch(row["video"], row["frame_indices"], pairs)
    detect_s = time.monotonic() - t
    _add(stats, detect_s=detect_s, detect_calls=1, pairs=len(pairs))
    best, seen = {}, {prompt: {} for prompt in todo}
    for (k, prompt), r in zip(pairs, det["results"]):
        score = float(r["scores"][r["top"]]) if r["top"] >= 0 else None
        seen[prompt][str(k)] = {"instances": len(r["scores"]), "top_score": score}
        if score is not None and (prompt not in best or score > best[prompt][1]):
            best[prompt] = (k, score, np.asarray(r["mask"], dtype=bool))
    out = {prompt: (None, {"policy": POLICY, "status": "missing", "candidates": seen[prompt],
                           "time_s": {"detect": detect_s}})
           for prompt in todo if prompt not in best}
    if best:
        found = list(best)
        t = time.monotonic()
        tr = sam3.track_instances(row["video"], row["frame_indices"],
                                  [{"frame": best[p][0], "mask": best[p][2]} for p in found])
        track_s = time.monotonic() - t
        _add(stats, track_s=track_s, track_calls=1)
        for j, prompt in enumerate(found):
            masks = tr["masks"][:, j:j + 1]
            visible = [int(f) for f in np.flatnonzero(masks.reshape(len(masks), -1).any(axis=1))]
            out[prompt] = (masks, {
                "policy": POLICY, "status": "tracked", "ref_frame": best[prompt][0], "score": best[prompt][1],
                "candidates": seen[prompt], "registration": tr["registration"][j], "visible_frames": len(visible),
                "start": tr["start"], "direction": tr["direction"],
                "time_s": {"detect": detect_s, "track": track_s, "server_detect": det["time_s"], "server_track": tr["time_s"]}})
    return out


def load_scene_masks(skey, plan, memo):
    """Put into `memo` the masks that earlier QAs of this scene saved for the plan's sam_prompts.
    Reuse rule: same scene, same sam_prompt, same policy -> reused, whatever the candidate frames were."""
    version = policy()["version"]
    for prompt in {o["sam_prompt"] for o in plan["objects"]} - set(memo):
        mpath, apath = cache.scene_mask(skey, prompt, version), cache.scene_mask_audit(skey, prompt, version)
        if mpath.exists() and apath.exists():
            audit = read(apath)
            if audit.get("policy") == policy():
                with np.load(mpath, allow_pickle=False) as z:
                    memo[prompt] = (z["masks"], {**audit, "scene_reuse": True})


def save_scene_masks(skey, plan, memo):
    """Save the tracked masks of the plan's sam_prompts for later QAs of the scene (missing ones are not saved:
    a later QA looks for them again, on its own candidate frames)."""
    version = policy()["version"]
    for prompt in {o["sam_prompt"] for o in plan["objects"]}:
        masks, audit = memo.get(prompt, (None, None))
        mpath = cache.scene_mask(skey, prompt, version)
        if masks is None or audit.get("scene_reuse") or mpath.exists():
            continue
        mpath.parent.mkdir(parents=True, exist_ok=True)
        save(cache.scene_mask_audit(skey, prompt, version), audit)
        partial = mpath.with_suffix(".partial")
        with partial.open("wb") as f:
            np.savez_compressed(f, masks=masks)
        partial.replace(mpath)


def save_masks(d, plan, objects, audits):
    """Write the final masks and audits of a QA, one pair of files per planned object (named by sam_prompt)."""
    d.mkdir(parents=True, exist_ok=True)
    for obj in plan["objects"]:
        name = obj["name"]
        save(cache.mask_audit(d, obj, plan), audits[name])
        partial = cache.mask_partial(d, obj, plan)
        with partial.open("wb") as f:
            np.savez_compressed(f, **({name: objects[name]} if name in objects else {}))
        partial.replace(cache.mask(d, obj, plan))


def load_masks(d, plan):
    """Saved masks of a QA (no SAM3 call) -> (objects, statuses, complete).
    complete = every planned object has its mask file and an audit of the current policy (then nothing is re-tracked)."""
    objects, statuses, complete = {}, {}, True
    for obj in plan["objects"]:
        mpath, apath = cache.mask(d, obj, plan), cache.mask_audit(d, obj, plan)
        if mpath.exists():
            with np.load(mpath, allow_pickle=False) as z:
                objects.update({nm: z[nm] for nm in z.files})
        if mpath.exists() and apath.exists() and read(apath).get("policy") == policy():
            statuses[obj["name"]] = read(apath).get("status")
        else:
            complete = False
    return objects, statuses, complete
