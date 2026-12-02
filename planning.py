"""Geometry of one QA: from its sampled frames to the TextGraph.

QAGeometry.run(): two branches side by side, (1) planning = planner LLM (<=4 objects with candidate frames + view)
and SAM 3.1 detection + tracking (segment.track_objects), repeated with feedback while the planner output is invalid
or SAM 3.1 misses an object (planner.plan_and_track), (2) Reconstruct (DA3, cached per scene); then
TextGraphTool.build -> compact text -> cache/<key>/tg.json.
One planner session (up to PLANNER_ATTEMPTS calls) and one TextGraph per QA (per video for MMSI-Video). A QA whose
tg.json exists is not computed again.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import cache
import reconstruct
import segment
import textgraph
from common import MAX_FRAMES, load_cot_images, read, save
from media import seq_video
from planner import plan_and_track
from servers import _tl


def make_tools(media, images, video_source):
    from spatial_agent.tools import ToolsModule
    meta = SimpleNamespace(is_video=True, fps=media["fps"], total_frames=media["total_frames"],
                           video_source=video_source, num_videos=1)
    tc = SimpleNamespace(gpu_tool_max_retries=3, reconstruct_max_frames=MAX_FRAMES,
                         sam3_max_video_frames=MAX_FRAMES)
    return ToolsModule(tc, meta, input_images=images)


class QAGeometry:
    """One QA (one video of an MMSI QA): planning (planner + SAM 3.1) and DA3 side by side, then the TextGraph."""

    def __init__(self, media, d):
        self.media, self.d = media, d
        self.t0 = time.monotonic()
        self.images = reconstruct.input_images(media)
        self.plan_imgs = load_cot_images(media["frames"])  # same images the answerer sees
        if len(self.plan_imgs) != len(media["frames"]) or not self.plan_imgs:
            raise ValueError("frames missing/empty")
        self.scene = cache.scene_key(media)   # QAs with the same frames share the reconstruction and the SAM masks
        self._tools = None
        self._memo = {}      # SAM3 result per sam_prompt over the planner attempts of this QA (segment.track_objects)
        self.sam_s = 0.0     # time spent in SAM3 tracking, inside planning()
        self.sam_stats = {}  # detect_s / track_s / detect_calls / track_calls / pairs, summed over the attempts

    @property
    def tools(self):
        if self._tools is None:
            self._tools = make_tools(self.media, self.images, self.sam_video)
        return self._tools

    def track(self, plan):
        """SAM 3.1 masks of one plan -> (objects, statuses, audits). Saves nothing in the QA directory (see
        planning). Labels that an earlier QA of the same scene tracked are taken from the scene directory, and only
        the others are tracked (and then saved there)."""
        row = {"video": self.sam_video,
               "frame_indices": list(range(len(self.plan_imgs))) if not self.media["sam_video"] else self.media["frame_indices"]}
        with cache.scene_lock(self.scene):
            segment.load_scene_masks(self.scene, plan, self._memo)
            out = self._track(row, plan)
            segment.save_scene_masks(self.scene, plan, self._memo)
        return out

    def _track(self, row, plan):
        t = time.monotonic()
        try:
            return segment.track_objects(self.tools, self.images, row, plan, memo=self._memo, stats=self.sam_stats)
        finally:
            self.sam_s += time.monotonic() - t

    def planning(self):
        """Planner + SAM 3.1: the branch that does not need the reconstruction.
        New QA: planner.plan_and_track asks the planner, tracks, and asks again with feedback while the answer is
        invalid or SAM3 misses an object; the attempts track without saving. Resumed QA (plan.json exists): the
        saved masks are loaded and only an incomplete set is tracked again. Either way the masks are saved once,
        for the final plan."""
        self.sam_video = self.media["sam_video"] or seq_video(self.d, self.plan_imgs)
        audits = None
        if cache.plan(self.d).exists():
            self.plan = read(cache.plan(self.d))["plan"]
            self.objects, self.statuses, complete = segment.load_masks(self.d, self.plan)
            if not complete:
                self.objects, self.statuses, audits = self.track(self.plan)
        else:
            self.plan, self.objects, self.statuses, audits = plan_and_track(self.d, self.media, self.plan_imgs, self.track)
        if audits is not None:
            segment.save_masks(self.d, self.plan, self.objects, audits)
        return self.plan, self.objects, self.statuses

    def reconstruct(self):
        """DA3 branch. It has its own ToolsModule (the floor detection inside Reconstruct calls SAM3 while the
        planning branch is using the other one) and does not need seq.mp4."""
        self.recon_cached = reconstruct.STORE.has(self.scene)   # another QA of the scene made (or is making) it
        tools = make_tools(self.media, self.images, self.media.get("sam_video"))
        self.recon = reconstruct.run(tools, self.images, self.media)
        return self.recon

    def timing(self):
        """plan = planning() without the SAM3 tracking (frame loading, seq.mp4, planner calls); sam3 = the tracking;
        reconstruct = the DA3 branch; branches_wall = both branches side by side; textgraph = the build so far."""
        b = self.branch_s
        return {"plan": b["planning"] - self.sam_s, "reconstruct": b["reconstruct"], "sam3": self.sam_s,
                "total": time.monotonic() - self.t0, "sam3_calls": dict(self.sam_stats),
                "reconstruct_cached": self.recon_cached, "planning_branch": b["planning"],
                "branches_wall": self.t_join - self.t_start, "textgraph": time.monotonic() - self.t_join}

    def run(self):
        """planning() and reconstruct() side by side, then the TextGraph. The tool-server pin of this thread
        (servers._tl) is copied into both branch threads. Both branches are always waited for; then the error of the
        planning branch (or else of the reconstruct branch) is raised."""
        server = getattr(_tl, "server", None)
        self.branch_s, self.t_start = {}, time.monotonic()

        def branch(fn):
            _tl.server = server
            t = time.monotonic()
            try:
                return fn()
            finally:
                self.branch_s[fn.__name__] = time.monotonic() - t
        with ThreadPoolExecutor(2, thread_name_prefix="qa-branch") as pool:
            futures = [pool.submit(branch, self.planning), pool.submit(branch, self.reconstruct)]
        self.t_join = time.monotonic()
        errors = [f.exception() for f in futures if f.exception() is not None]
        if errors:
            if len(errors) == 2:
                errors[0].add_note(f"the reconstruct branch also failed: {type(errors[1]).__name__}: {errors[1]}")
            raise errors[0]
        return textgraph.build(self.tools, self.recon, self.objects, self.statuses, self.plan, self.d, self.timing)


def geometry(media, d):
    tg_path = cache.tg(d)
    if tg_path.exists():
        return read(tg_path)
    return QAGeometry(media, d).run()


def geometry_qa(media, d):
    """DSI/OSI/VLM4D: one TextGraph from media itself. Image benches: one group (images as a 1-fps sequence).
    MMSI-Video: one TextGraph per video (all must succeed), concatenated as "Video i"."""
    groups = media.get("groups")
    if not groups:
        return geometry(media, d)
    if media["kind"] == "images":
        return geometry(groups[0], d)
    tg_path = cache.tg(d)
    if tg_path.exists():
        return read(tg_path)
    parts = [geometry(g, cache.video_dir(d, i)) for i, g in enumerate(groups)]
    texts = []
    for i, (g, t) in enumerate(zip(groups, parts)):
        r = g.get("image_range")
        if t["text"]:   # compact form: an empty per-video TextGraph is left out
            texts.append(f"Video {i + 1} (images {r[0]}-{r[1]} above):\n{t['text']}")
    text = "\n\n".join(texts)
    out = {"text": text, "chars": len(text), "per_video": [{k: t[k] for k in ("chars", "ref_used", "ref_fallback", "object_status", "objects_in_tg", "timing_s")} for t in parts],
           "ref_fallback": [t["ref_fallback"] for t in parts if t["ref_fallback"]] or None,
           "objects_in_tg": [f"v{i + 1}:{o}" for i, t in enumerate(parts) for o in t["objects_in_tg"]],
           "object_status": {f"v{i + 1}:{k}": v for i, t in enumerate(parts) for k, v in t["object_status"].items()},
           "plan": {"objects": [o for t in parts for o in t["plan"]["objects"]]},
           "timing_s": {"total": sum(t["timing_s"]["total"] for t in parts)}}
    save(tg_path, out)
    return out


def by_scene(rows):
    """Same QAs, with the QAs of one scene next to each other (a scene stays where its first QA was), so the scene's
    reconstruction and masks are reused while they are in the SceneStore. The scene is read from media.json; QAs
    without one (media stage not run yet) keep their place as scenes of their own."""
    groups = {}
    for i, r in enumerate(rows):
        path = cache.media(cache.qa_dir(r[0], r[2].sample_id))
        skey = i
        if path.exists():
            media = read(path)
            skey = cache.scene_key((media.get("groups") or [media])[0])
        groups.setdefault(skey, []).append(r)
    return [r for g in groups.values() for r in g]
