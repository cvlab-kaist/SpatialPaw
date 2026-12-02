"""Planner LLM: prompt, parser, validation, fallback feedback, retry loop."""
import json
import re

import cache
from common import call, image_url, read, sampling_record, save


PLAN_PROMPT = '''Read the question and look at the video. Fill in 2 fields of one JSON object.

1. "objects": the physical objects the question asks about, including objects used as a spatial reference. Write each name as a short noun phrase of 1-3 words with at most one color or material word. After each name, write the numbers of the 1 to 4 images that show that object most clearly. At most 4 objects. Use {} if the question is only about the camera.
2. "view": whose viewpoint the question takes. Write "camera", or copy one name from "objects" when the question takes that object's viewpoint.

{numbering sentence}

Do not answer the question.

Examples:
Question: Is the yellow ball to the left of the wooden desk?
{"objects":{"yellow ball":[3,17],"wooden desk":[5]},"view":"camera"}
Question: From the red car's point of view, where is the pillow?
{"objects":{"red car":[2,9,15,28],"pillow":[10]},"view":"red car"}
Question: How far is the white sofa from the camera?
{"objects":{"white sofa":[11]},"view":"camera"}
Question: Did the camera turn left or right?
{"objects":{},"view":"camera"}

Return only the JSON object on one line.'''


PLANNER_ATTEMPTS = 3


class PlanError(ValueError):
    """Planner output problem; the message is sent back to the model as feedback."""


def fb_json():
    return 'Your answer was not valid JSON. Return only one JSON object with the keys "objects" and "view".'


def fb_frames(name, wrote, n):
    return (f'The frame numbers for "{name}" were {wrote}. The images are Frame 0 to Frame {n-1}. '
            f'Choose only numbers from 0 to {n-1}.')


def fb_view(view, names):
    allowed = ", ".join(['"camera"'] + [f'"{x}"' for x in names])
    return f'"view" was "{view}". It must be exactly one of: {allowed}.'


def fb_name(name):
    return f'The object name "{name}" must be a plain name without "#" or "@v". Rename it.'


def fb_sam(missing):
    return (f'The detector could not find: {", ".join(missing)}. Rename each of them to a plain noun of '
            f'1-2 words with no color, material or other adjective. Keep the other objects the same.')


def _scale_examples(prompt, n):
    """The examples are written for 32 images (frame numbers up to 28). With fewer images they would show numbers
    that do not exist, so the numbers in the example JSON lines are scaled to 0..n-1 (repeats dropped). The text of
    the examples and the rest of the prompt are not changed; for n >= 32 nothing changes."""
    if n >= 32:
        return prompt

    def scale(m):
        fr = dict.fromkeys(round(int(f) * (n - 1) / 31) for f in m.group(1).split(","))
        return "[" + ",".join(map(str, fr)) + "]"
    return "\n".join(re.sub(r"\[(\d+(?:,\d+)*)\]", scale, line) if line.startswith('{"objects"') else line
                     for line in prompt.split("\n"))


def plan_prompt(n):
    sentence = f'The images are labeled Frame 0 to Frame {n-1}. Use only these numbers.'
    return _scale_examples(PLAN_PROMPT, n).replace("{numbering sentence}", sentence)


def validate_plan(plan, n):
    """Schema check of the plan built by parse_plan_response. What the model can fix is turned into PlanError
    feedback there, before this is called; a ValueError here means a bug in the parser."""
    if set(plan) != {"objects", "reference"} or not isinstance(plan["objects"], list):
        raise ValueError("Invalid plan schema")
    names = []
    for obj in plan["objects"]:
        if not isinstance(obj, dict) or not {"name", "sam_prompt", "anchors"} <= set(obj) or set(obj) - {"name", "sam_prompt", "anchors", "noun"}:
            raise ValueError("Invalid object schema")
        if "noun" in obj and not isinstance(obj["noun"], str):
            raise ValueError("noun must be a string when provided")
        if any(not isinstance(obj[k], str) or not obj[k].strip() for k in ("name", "sam_prompt")):
            raise ValueError("Empty object name/prompt")
        if obj["name"] == "camera" or "#" in obj["name"] or "@v" in obj["name"]:
            raise ValueError("Reserved object name")
        fr = obj["anchors"]
        if (not isinstance(fr, list) or not fr or len(set(fr)) != len(fr)
                or any(type(f) is not int or not 0 <= f < n for f in fr)):
            raise ValueError("Invalid SAM anchors")
        names.append(obj["name"])
    if len(names) != len(set(names)):
        raise ValueError("Duplicate object names")
    r = plan["reference"]
    if not isinstance(r, dict) or set(r) != {"kind", "frame", "object"} or r["kind"] not in ("camera", "object"):
        raise ValueError("Invalid reference")
    if type(r["frame"]) is not int or not 0 <= r["frame"] < n:
        raise ValueError("Invalid reference frame")
    if r["kind"] == "object" and r["object"] not in names:
        raise ValueError("Reference object was not proposed")
    if r["kind"] == "camera" and r["object"] is not None:
        raise ValueError("Camera reference must have object=null")
    return plan


def _balanced(text, i):
    """text[i] is "{": return the index just past its matching "}" (strings respected), or -1 if it never closes."""
    depth, in_str, esc = 0, False, False
    for j in range(i, len(text)):
        c = text[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return j + 1
    return -1


def repair_plan_json(text):
    """Rule-based recovery of the planner's two fields when the braces are wrong, e.g. the small models often write
        {"objects":{"water bottle":[0,1],"red ball":[0,1]},{"view":"camera"}
    (objects closed, then "view" opened as a second object) or leave the outer brace open. The value of "objects" is
    the first balanced {...} after the key; "view" is the first string after its key. Nothing is invented: if
    "objects" cannot be read as a JSON object, return None (the caller sends the JSON feedback)."""
    m = re.search(r'"objects"\s*:\s*\{', text)
    if not m:
        return None
    start = m.end() - 1
    end = _balanced(text, start)
    if end < 0:
        return None
    try:
        objects = json.loads(text[start:end])
    except json.JSONDecodeError:
        return None
    if not isinstance(objects, dict):
        return None
    v = re.search(r'"view"\s*:\s*"([^"]*)"', text)
    return {"objects": objects, "view": v.group(1) if v else None}


def parse_plan_response(text, n, strict=True):
    """Flat planner JSON {"objects":{name:[frames]},"view":str} -> plan schema used downstream."""
    try:
        raw, mode = json.loads(text.strip()), "strict_json"
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        try:
            raw, mode = json.loads(text[start:end + 1]), "outer_json"
        except json.JSONDecodeError:
            raw, mode = repair_plan_json(text), "repaired_json"
            if raw is None:
                raise PlanError(fb_json())
    if not isinstance(raw, dict) or not isinstance(raw.get("objects"), dict):
        raise PlanError(fb_json())

    problems, anchors = [], {}
    for name, fr in raw["objects"].items():
        name = " ".join(name.lower().split())
        if not name or name == "camera" or name in anchors or len(anchors) >= 4:
            continue
        if "#" in name or "@v" in name:                 # reserved by the TextGraph; last attempt: the object is dropped
            problems.append(fb_name(name))
            continue
        wrote = [fr] if type(fr) is int else fr if isinstance(fr, list) else []
        good = list(dict.fromkeys(f for f in wrote if type(f) is int and 0 <= f < n))
        if len(good) != len(set(map(str, wrote))) or not good:
            problems.append(fb_frames(name, wrote, n))
        anchors[name] = good or list(range(n))          # last attempt: every frame

    view = raw.get("view")
    view = " ".join(view.lower().split()) if isinstance(view, str) else ""
    if view != "camera" and view not in anchors:
        problems.append(fb_view(view, list(anchors)))
    if problems and strict:
        raise PlanError(" ".join(problems))

    is_obj = view in anchors                            # last attempt: anything else is the camera
    ref_frame = anchors[view][0] if is_obj else next(iter(anchors.values()))[0] if anchors else 0
    plan = {"objects": [{"name": x, "sam_prompt": x, "noun": x, "anchors": fr} for x, fr in anchors.items()],
            "reference": {"kind": "object" if is_obj else "camera", "frame": ref_frame,
                          "object": view if is_obj else None}}
    return validate_plan(plan, n), {"parse_mode": mode, "raw": raw}


def plan_and_track(d, media, images, track_fn):
    """track_fn(plan) -> (objects: {name: masks}, statuses: {name: status}, audits: {name: audit}).
    -> (plan, objects, statuses, audits) of the final plan. track_fn must not save anything: the caller saves the
    masks once, for the returned plan. An exception of track_fn that is not a PlanError (e.g. the tool server is
    down) is not caught here."""
    n, path = len(images), cache.plan(d)
    if path.exists():
        plan = read(path)["plan"]
        return (plan, *track_fn(plan))
    messages, attempts = planner_messages(media, images), []
    for a in range(PLANNER_ATTEMPTS):
        last = a == PLANNER_ATTEMPTS - 1
        result = call(messages)
        choice = result["response"]["choices"][0]
        text = choice["message"].get("content") or ""
        rec = {"attempt": a, "finish_reason": choice.get("finish_reason"), "content": text,
               "latency_s": result["latency_s"], "endpoint": result["endpoint"],
               "usage": result["response"].get("usage")}
        try:
            if choice.get("finish_reason") != "stop":   # cut off (e.g. "length"): same feedback as invalid JSON
                raise PlanError(fb_json())
            plan, audit = parse_plan_response(text, n, strict=not last)
            objects, statuses, audits = track_fn(plan)
            missing = [o["name"] for o in plan["objects"] if o["name"] not in objects]
            if missing and not last:
                raise PlanError(fb_sam(missing))
        except PlanError as exc:
            attempts.append({**rec, "ok": False, "feedback": str(exc)})
            save(cache.plan_attempts(d), attempts)
            if last:
                raise RuntimeError(f"planner failed {PLANNER_ATTEMPTS} times; last: {exc}")
            messages = messages + [{"role": "assistant", "content": text},
                                   {"role": "user", "content": f"{exc} Return the corrected JSON object on one line."}]
            continue
        attempts.append({**rec, "ok": True})
        save(path, {"plan": plan, **audit, "attempts": attempts, "prompt": plan_prompt(n),
                    "sampling": sampling_record()})
        return plan, objects, statuses, audits


def planner_messages(media, images):
    info = {"question": media["question"], "choices": media["choices"],
            "temporal": media.get("planner_labels", "t") == "t"}
    if media.get("video_label"):   # MMSI: one planner session per video
        info["video"] = media["video_label"]
    content = [{"type": "text", "text": json.dumps(info, ensure_ascii=False)}]
    for k, img in enumerate(images):
        label = f"Frame {k}" if media.get("planner_labels") == "plain" else f"Frame {k} (t={media['timestamps_s'][k]:.4f}s)"
        content.append({"type": "text", "text": label})
        content.append({"type": "image_url", "image_url": {"url": image_url(img)}})
    return [{"role": "system", "content": plan_prompt(len(images))}, {"role": "user", "content": content}]
