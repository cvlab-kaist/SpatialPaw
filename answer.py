"""Answer stage: the answer request, its prefix warm-up, n drafts and the vote.

The answer request is [system: COT] -> [frames] -> [question, options, TextGraph, "Think step-by-step..."]: the
no-tool chain-of-thought prompt of SpatialClaw's cot_baseline with the QA's TextGraph inserted after the
question / options, before the final line. An empty TextGraph leaves the prompt without it.

Warm-up: everything before the TextGraph is known when a QA starts, so while DA3 / SAM 3.1 run that prefix is sent
once with max_tokens=1 to the QA's pinned answer endpoint. The server's prefix cache then holds the frames (and the
question head), and the answer request only prefills the TextGraph and the final line. The prompts are unchanged.
"""
import json
import re
import statistics
import threading
import time
import urllib.request
from collections import Counter

from common import HTTP_TIMEOUT_S, MODEL, SAMPLING, call, endpoint_for, image_url, load_cot_images, setup_spatial

TG_INTRO = ("A TextGraph is provided as additional spatial evidence. It was predicted by DA3 and SAM3 "
            "from the {n} uniformly sampled frames above (TextGraph frame k = the k-th image above, counting from 0).")
IMAGE_INTRO = ("A TextGraph is provided as additional spatial evidence. It was predicted by DA3 and SAM3 "
               "from the {n} image(s) above (TextGraph frame k = the k-th image above, counting from 0). "
               "The TextGraph frames are the input images in the given order, not a video; its timestamps are only frame numbers at 1 fps.")
MMSI_INTRO = ("A TextGraph is provided for each video as additional spatial evidence. Each was predicted by DA3 and SAM3 "
              "from the frames of that video among the {n} uniformly sampled images above "
              "(frame k of a video's TextGraph = the k-th image of that video, counting from 0; reference images are not part of it).")


def system_prompt():
    from spatial_agent.entrypoints.cot_baseline import COT_SYSTEM_PROMPT
    return COT_SYSTEM_PROMPT


def build_text(bench, sample, tg_text, n, kind="video"):
    from spatial_agent.entrypoints.cot_baseline import _build_question
    question = _build_question(sample, bench, prompt_style="cot")
    if not tg_text:
        return question
    head, sep, last = question.rpartition("\n\n")
    if not last.startswith("Think step-by-step"):
        raise RuntimeError("unexpected cot question layout")
    return head + "\n\n" + {"video": TG_INTRO, "images": IMAGE_INTRO, "mmsi": MMSI_INTRO}[kind].format(n=n) + "\n" + tg_text + sep + last


def extract(text):
    from spatial_agent.entrypoints.cot_baseline import _extract_boxed
    return _extract_boxed(text)


def answer_messages(text, images):
    """The answer request: [system: COT] -> [frames] -> [text]. The only place that builds it: the end-to-end
    entry (e2e.py) and the warm-up prefix (answer.prefix_messages, which passes the text cut before the
    TextGraph) both call this, so the warm-up stays a token-identical prefix."""
    content = [{"type": "image_url", "image_url": {"url": image_url(img)}} for img in images]
    content.append({"type": "text", "text": text})
    return [{"role": "system", "content": system_prompt()}, {"role": "user", "content": content}]


# ------------------------------------------------------- prefix warm-up ----
_SENTINEL = "\x00TEXTGRAPH\x00"


def prefix_text(bench, sample, media, n):
    """The user text up to (not including) the TextGraph, built by build_text itself so it cannot drift."""
    return build_text(bench, sample, _SENTINEL, n, media.get("kind", "video")).split(_SENTINEL)[0]


def prefix_messages(bench, sample, media, images=None):
    """The answer request, cut before the TextGraph."""
    setup_spatial()
    images = images if images is not None else load_cot_images(media["frames"])
    return answer_messages(prefix_text(bench, sample, media, len(images)), images)


def warm(k, bench, sample, media, images=None):
    """Fill the prefix cache of the QA's answer endpoint. Never raises: a failed warm-up only costs the saving."""
    try:
        r = call(prefix_messages(bench, sample, media, images), endpoint=endpoint_for(k), retries=1,
                 extra={"max_tokens": 1})
        return {"ok": True, "latency_s": r["latency_s"], "endpoint": r["endpoint"],
                "usage": r["response"].get("usage")}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def warm_async(k, bench, sample, media, images=None):
    """Start warm() in a daemon thread and return it (join() is optional; the result is in thread.result)."""
    def run():
        t.result = warm(k, bench, sample, media, images)
    t = threading.Thread(target=run, name=f"warm-{k}", daemon=True)
    t.result = None
    t.start()
    return t


# ------------------------------------------------------- n drafts + vote ----
# One request with `n` samples (the prompt is uploaded and prefilled once) on the QA's pinned endpoint, streamed.
# Multiple choice: as soon as one answer has a strict majority (> n/2) the vote cannot change, so the stream is closed
# and the server aborts the remaining drafts. Numeric items (OSI MRA) use the median, so all drafts are read.
# Vote rule: plurality, ties -> lowest draft index; numeric -> median.
def _num(x):
    m = re.search(r"-?\d+(\.\d+)?", str(x or ""))
    return float(m.group()) if m else None


def is_numeric(bench_name, sample):
    if bench_name != "osibench":
        return False
    setup_spatial()
    from spatial_agent.evals.osibench import NUMERICAL_CATEGORIES
    return sample.category in NUMERICAL_CATEGORIES


def vote(extracted, numeric):
    """extracted: {draft index: answer string} of the finished drafts -> (answer, index of the draft it came from or None)."""
    if not extracted:
        return "", None
    idx = sorted(extracted)
    if numeric:
        v = [x for x in (_num(extracted[i]) for i in idx) if x is not None]
        return (str(statistics.median(v)), None) if v else ("", None)
    a = {i: str(extracted[i] or "").strip().upper() for i in idx}
    c = Counter(a.values())
    top = max(c.values())
    win = next(i for i in idx if c[a[i]] == top)        # ties -> lowest index
    return extracted[win], win


def _majority(extracted, n):
    c = Counter(str(v or "").strip().upper() for v in extracted.values())
    return bool(c) and max(c.values()) > n / 2


def stream_n(messages, endpoint, n, seed=None, extra=None, on_finish=None):
    """POST one streamed chat completion with n samples. on_finish(index, text, finish_reason) is called when a draft
    ends; if it returns True the stream is closed (the server aborts the rest). Returns per-draft texts and timings."""
    payload = {"model": MODEL, "messages": messages, **SAMPLING, "n": n, "stream": True,
               "stream_options": {"include_usage": True}, **({"seed": seed} if seed is not None else {}), **(extra or {})}
    req = urllib.request.Request(endpoint + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    out = {"text": {i: "" for i in range(n)}, "finish_reason": {}, "t_finish": {}, "t_first": None,
           "usage": None, "stopped_early": False, "endpoint": endpoint}
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                out["usage"] = ev["usage"]
            stop = False
            for ch in ev.get("choices") or []:
                i = ch["index"]
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    if out["t_first"] is None:
                        out["t_first"] = time.monotonic() - t0
                    out["text"][i] += piece
                if ch.get("finish_reason"):
                    out["finish_reason"][i] = ch["finish_reason"]
                    out["t_finish"][i] = time.monotonic() - t0
                    stop = bool(on_finish and on_finish(i, out["text"][i], ch["finish_reason"])) or stop
            if stop:
                out["stopped_early"] = len(out["finish_reason"]) < n
                break                                   # leaving the `with` closes the connection -> server aborts
    out["wall_s"] = time.monotonic() - t0
    return out


def answer_vote(k, bench_name, bench, sample, messages, n=5, seed=1, early_stop=True):
    """n drafts of one answer prompt -> voted answer. `messages` is the full answer request (answer_messages).
    Returns a dict with the vote, the drafts that finished, timings and whether the stream was cut early."""
    numeric = is_numeric(bench_name, sample)
    got = {}

    def on_finish(i, text, reason):
        got[i] = extract(text)
        return early_stop and not numeric and _majority(got, n)

    s = stream_n(messages, endpoint_for(k), n, seed=seed, on_finish=on_finish)
    answer, src = vote(got, numeric)
    return {"answer": answer, "score": bench.evaluate_single(sample, answer), "from_draft": src, "n": n, "seed": seed,
            "numeric": numeric, "drafts": {i: {"extracted": got[i], "score": bench.evaluate_single(sample, got[i]), "output": s["text"][i],
                                               "finish_reason": s["finish_reason"][i], "t_finish_s": s["t_finish"][i]}
                                           for i in sorted(got)},
            "n_finished": len(got), "stopped_early": s["stopped_early"], "t_first_s": s["t_first"],
            "wall_s": s["wall_s"], "usage": s["usage"], "endpoint": s["endpoint"]}
