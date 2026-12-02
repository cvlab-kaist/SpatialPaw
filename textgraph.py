"""Combine step: reference fallback, TextGraph.build -> compact text -> tg.json."""
import re

import cache
from common import save
from servers import _tl


# ------------------------------------------------------------ compact form ----
# The pipeline's TextGraph text is the COMPACT form: same geometry as the TextGraph tool's text, with the parts an
# answering VLM does not need removed:
#   1. drop the agent-tool note (Reconstruct / recon.points / tg.data conversion) and the "Shown: ... print(tg.frame(k))" footer;
#   2. no planned objects AND a single frame (the TG would only say "camera at origin") -> empty text = no TextGraph in the prompt;
#   3. drop the repeated " vs camera 0" (the header defines heading relative to camera 0).
TG_FORM = "compact-v1"
_AGENT_LINE = re.compile(r"^The reference origin and heading can differ from Reconstruct")


def compact(text):
    lines = text.split("\n")
    objs = next((l for l in lines if l.startswith("[Objects]")), None)
    frames = next((l for l in lines if l.startswith("[Detailed frames]")), "")
    if objs is not None and not objs[len("[Objects]"):].strip() and frames.count("t=") <= 1:
        return ""
    out = [l for l in lines if not _AGENT_LINE.match(l) and not l.startswith("Shown:")]
    return "\n".join(out).replace(" vs camera 0", "")


def build(tools, recon, objects, statuses, plan, d, timing):
    """TextGraph of one QA from the reconstruction and the SAM3 masks; saved as d/tg.json.
    `timing()` returns timing_s; it is called when the TextGraph is built, so "total" covers the build."""
    r = plan["reference"]
    ref = ("camera", r["frame"]) if r["kind"] == "camera" else ("object", r["object"], r["frame"])
    fallback = None
    try:
        if ref[0] == "object" and ref[1] not in objects:
            raise ValueError(f'reference object "{ref[1]}" has no SAM3 track ({statuses.get(ref[1])})')
        tg = tools.TextGraph.build(recon, objects, ref=ref)
    except ValueError as exc:
        if ref[0] != "object":
            raise
        # Object viewpoint unusable (not tracked / not visible / OA failed):
        # fall back to the camera at the same frame instead of dropping the TG.
        fallback = {"from": list(ref), "error": str(exc)}
        ref = ("camera", r["frame"])
        tg = tools.TextGraph.build(recon, objects, ref=ref)
    text_full = str(tg)
    text_compact = compact(text_full)   # the pipeline's TextGraph form (see compact()); the tool's full text is kept as text_full
    text = text_compact
    out = {"text": text, "chars": len(text), "tg_form": TG_FORM,
           "text_compact": text_compact, "text_full": text_full, "ref_used": list(ref), "ref_fallback": fallback,
           "object_status": statuses, "objects_in_tg": list(tg.data["objects"]),
           "plan": plan, "data": tg.data, "server": getattr(_tl, "server", None),
           "timing_s": timing()}
    save(cache.tg(d), out)
    return out
