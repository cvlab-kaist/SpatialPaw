"""End-to-end entry: each QA from the question to the voted answer, in one process.

  prepare_media -> answer-prefix warm-up -> geometry_qa (planner + SAM 3.1 next to DA3, TextGraph)
  -> answer request (answer.answer_messages, TextGraph = tg.json["text"], empty -> no TextGraph)
  -> answer.answer_vote (n drafts in one request, majority early stop) -> <out>/<key>.json

  SPATIALPAW_ENDPOINTS=http://127.0.0.1:<port>/v1 python e2e.py --bench dsibench --limit 3 --n 5 --out results/run1
QAs run one at a time, in scene order, on the first tool server of the registry. A finished QA (status "complete" in
its result file) is skipped; geometry that is already cached (tg.json) is reused and marked `geometry_cached`.
"""
import argparse
import os
import time
import traceback
from pathlib import Path

import answer
import cache
from common import BENCHMARKS, ROOT, key, load_benchmarks, load_cot_images, lock, read, save, setup_spatial
from media import prepare_media
from planning import by_scene, geometry_qa
from servers import _tl, pin_registry


def geometry_record(media, d, tg):
    """Plans, planner attempts and stage times of the QA's geometry, from the files geometry_qa wrote
    (one entry per video for MMSI-Video, one otherwise). Times of several videos are added up."""
    groups = media.get("groups")
    multi = bool(groups) and media.get("kind") != "images"
    dirs = [cache.video_dir(d, i) for i in range(len(groups))] if multi else [d]
    timings = [v["timing_s"] for v in tg["per_video"]] if multi else [tg["timing_s"]]
    plans, t = [], {"planner_llm": 0.0, "planning_other": 0.0, "sam_detect": 0.0, "sam_track": 0.0, "sam3": 0.0,
                    "da3": 0.0, "textgraph": 0.0, "branches_wall": 0.0}
    for x, tm in zip(dirs, timings):
        p = read(cache.plan(x))
        failed = read(cache.plan_attempts(x)) if cache.plan_attempts(x).exists() else []
        plans.append({"plan": p["plan"], "attempts": p.get("attempts", []), "failed_attempts": failed,
                      "sam3_calls": tm.get("sam3_calls"), "reconstruct_cached": tm.get("reconstruct_cached")})
        llm = sum(a.get("latency_s") or 0.0 for a in p.get("attempts", []))
        calls = tm.get("sam3_calls") or {}
        t["planner_llm"] += llm
        t["planning_other"] += tm["plan"] - llm        # frame loading, seq.mp4, parsing
        t["sam_detect"] += calls.get("detect_s", 0.0)
        t["sam_track"] += calls.get("track_s", 0.0)
        t["sam3"] += tm["sam3"]
        t["da3"] += tm["reconstruct"]
        t["textgraph"] += tm.get("textgraph", 0.0)
        t["branches_wall"] += tm.get("branches_wall", 0.0)
    return plans, t


def run_one(name, bench, sample, out, n=5, seed=1):
    """Process one QA and write <out>/<key>.json. Returns the result dict. An exception of any stage is recorded
    with its traceback (status "error") and not raised, so a list of QAs keeps going."""
    k = key(name, sample.sample_id)
    path = Path(out) / f"{k}.json"
    if path.exists() and read(path).get("status") == "complete":
        return read(path)
    t0 = time.monotonic()
    res = {"status": "error", "benchmark": name, "id": str(sample.sample_id), "key": k, "n": n, "seed": seed,
           "ground_truth": str(sample.answer), "tool_server": getattr(_tl, "server", None), "timing_s": {}}
    try:
        media = prepare_media(name, bench, sample)
        images = load_cot_images(media["frames"])
        if len(images) != len(media["frames"]):
            raise RuntimeError("missing frame files")
        warm = answer.warm_async(k, bench, sample, media, images)       # runs while the geometry is computed
        d = cache.qa_dir(name, sample.sample_id)
        t_geo = time.monotonic()
        with lock(cache.geometry_lock(d)):
            res["geometry_cached"] = cache.tg(d).exists()
            tg = geometry_qa(media, d)
        geo_wall = time.monotonic() - t_geo
        warm.join()                                                     # never raises; at most one LLM call
        t_answer = time.monotonic()
        text = answer.build_text(bench, sample, tg["text"], len(images), media.get("kind", "video"))
        vote = answer.answer_vote(k, name, bench, sample, answer.answer_messages(text, images), n=n, seed=seed,
                                  early_stop=os.environ.get("SPATIALPAW_EARLY_STOP", "1") != "0")
        plans, stages = geometry_record(media, d, tg)
        res.update(
            status="complete", plans=plans, object_status=tg["object_status"], objects_in_tg=tg["objects_in_tg"],
            ref_fallback=tg.get("ref_fallback"), tg_text=tg["text"], tg_chars=len(tg["text"]),
            answer=vote["answer"], score=vote["score"], vote=vote, drafts=vote["drafts"],
            stopped_early=vote["stopped_early"], warm=warm.result, user_text=text,
            timing_s={**stages, "geometry_wall": geo_wall, "warm": (warm.result or {}).get("latency_s"),
                      "answer_first_token": vote["t_first_s"], "answer_wall": vote["wall_s"],
                      "answer_stage": time.monotonic() - t_answer, "total": time.monotonic() - t0})
        # With cached geometry the stage times above are those of the run that built it, not of this run.
    except Exception as exc:
        res.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        res["timing_s"]["total"] = time.monotonic() - t0
    save(path, res)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--bench", required=True, choices=BENCHMARKS)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--ids", nargs="+", help="sample ids of the benchmark's QA list")
    g.add_argument("--limit", type=int, help="first N QAs of the benchmark's QA list (default: all 400)")
    p.add_argument("--n", type=int, default=5, help="answer drafts per QA (one request)")
    p.add_argument("--out", default=str(ROOT / "results"), help="result directory")
    a = p.parse_args()
    setup_spatial()
    bench, samples = load_benchmarks([a.bench])[a.bench]
    if a.ids:
        by_id = {str(s.sample_id): s for s in samples}
        missing = [i for i in a.ids if i not in by_id]
        if missing:
            raise SystemExit(f"ids not in the {a.bench} QA list: {missing}")
        samples = [by_id[i] for i in a.ids]
    elif a.limit:
        samples = samples[:a.limit]
    rows = [(a.bench, bench, s) for s in samples]
    for r in rows:                                   # media first, so the QAs can be put in scene order
        prepare_media(*r)
    registry = pin_registry()
    if not registry:
        raise SystemExit("no tool server in the registry (start tool_server.py; see SPATIALPAW_TOOL_REGISTRY)")
    _tl.server = sorted(registry)[0]
    print(f"e2e: {len(rows)} QAs of {a.bench}, n={a.n}, tool server {_tl.server}, out={a.out}", flush=True)
    for name, b, s in by_scene(rows):
        r = run_one(name, b, s, a.out, n=a.n)
        tm = r["timing_s"]
        if r["status"] == "complete":
            print(f"[ok] {r['key']} answer={r['answer']!r} gt={r['ground_truth']!r} score={r['score']} "
                  f"drafts={r['vote']['n_finished']}/{a.n} early={r['stopped_early']} total={tm['total']:.1f}s "
                  f"(geometry {tm['geometry_wall']:.1f}s, answer {tm['answer_wall']:.1f}s)", flush=True)
        else:
            print(f"[error] {r['key']} {r['error'][:300]}", flush=True)


if __name__ == "__main__":
    main()
