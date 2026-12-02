"""Shared settings, file IO and LLM calls."""
import contextlib
import hashlib
import json
import os
import random
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SC = ROOT / "core"
# Locations: each has a default inside this folder and an environment variable to point elsewhere (docs/running.md).
DATA_ROOT = Path(os.environ.get("SPATIALPAW_DATA_ROOT") or SC / "data")          # benchmark data
# SAM 3.1 reads the DSI / OSI videos from their files on the tool server. Set this when the server sees the data
# root under another path than this process does.
SAM_VIDEO_ROOT = os.environ.get("SPATIALPAW_SAM_VIDEO_ROOT") or str(DATA_ROOT)
VLM4D_ROOT = os.environ.get("SPATIALPAW_VLM4D_ROOT") or str(DATA_ROOT / "VLM4D")  # VLM4D videos (same path on the tool server)

SUBSET_SIZE, SUBSET_SEED = 400, 42
BENCHMARKS = ["dsibench", "osibench", "mmsivideo", "mindcube", "omnispatial", "viewspatial", "vlm4d"]
IMAGE_BENCHES = {"mindcube", "omnispatial", "viewspatial"}   # image lists -> 1 fps frame sequence for TG


MAX_FRAMES = 32
IMAGE_MAX_LONG_EDGE = 768
MODEL = os.environ.get("SPATIALPAW_MODEL", "qwen35-4b-fp8")   # served model name of the planner AND answer endpoints
# OpenAI-compatible endpoints serving MODEL, comma separated (several = the same model on several servers)
ENDPOINTS = (os.environ.get("SPATIALPAW_ENDPOINTS") or "http://127.0.0.1:8000/v1").split(",")
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5,
            "max_tokens": 32768, "chat_template_kwargs": {"enable_thinking": False}}
HTTP_TIMEOUT_S = 3600


def setup_spatial():
    if str(SC) not in sys.path:
        sys.path.insert(0, str(SC))
    from spatial_agent.config import SpatialAgentConfig, set_config
    # Frames are extracted at the native fps and size (no video_max_fps); DA3 backend for Reconstruct.
    set_config(SpatialAgentConfig(reconstruct_backend="da3", reconstruct_max_frames=MAX_FRAMES,
                                  sam3_max_video_frames=MAX_FRAMES))


def load_benchmarks(names=None):
    """{name: (bench, [the evaluated samples])} via SpatialClaw BenchmarkFactory: SUBSET_SIZE samples per benchmark,
    drawn by shuffling the loaded list with SUBSET_SEED."""
    setup_spatial()
    from spatial_agent.evals.factory import BenchmarkFactory
    out = {}
    for name in (names or BENCHMARKS):
        bench = BenchmarkFactory.create_benchmark(name, data_root=str(DATA_ROOT))
        samples = list(bench.data)
        random.Random(SUBSET_SEED).shuffle(samples)
        out[name] = (bench, samples[:SUBSET_SIZE])
    return out


def key(bench_name, sid):
    return f"{bench_name}_{hashlib.sha256(str(sid).encode()).hexdigest()[:16]}"


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save(path, value):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, suffix=".partial") as f:
        json.dump(value, f, ensure_ascii=False, indent=1, default=str)
        f.write("\n")
        tmp = f.name
    os.replace(tmp, path)


@contextlib.contextmanager
def lock(path):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


# ---------------------------------------------------------------- images ----
def load_cot_images(paths):
    """Exactly cot_baseline._load_images(paths, 768)."""
    setup_spatial()
    from spatial_agent.entrypoints.cot_baseline import _load_images
    return _load_images(paths, IMAGE_MAX_LONG_EDGE)


def image_url(img):
    """PNG data URL of an image (long edge at most 1024)."""
    setup_spatial()
    from spatial_agent.llm.client import image_to_base64_url
    return image_to_base64_url(img)


# ------------------------------------------------------------------- LLM ----
_rr = {"i": 0}
_rr_lock = threading.Lock()


def next_endpoint():
    with _rr_lock:
        _rr["i"] += 1
        return ENDPOINTS[_rr["i"] % len(ENDPOINTS)]


def endpoint_for(k):
    """Stable endpoint for one QA key, so a warm-up request and the answer requests of that QA share a prefix cache."""
    return ENDPOINTS[int(hashlib.sha256(str(k).encode()).hexdigest()[:8], 16) % len(ENDPOINTS)]


def call(messages, endpoint=None, retries=6, extra=None):
    """One chat completion with SAMPLING; retries only infra errors.
    `extra` overrides payload fields (e.g. {"max_tokens": 1} for a cache warm-up)."""
    payload = {"model": MODEL, "messages": messages, **SAMPLING, **(extra or {})}
    data = json.dumps(payload).encode()
    last = None
    for attempt in range(retries):
        ep = endpoint or next_endpoint()
        start = time.monotonic()
        try:
            req = urllib.request.Request(ep + "/chat/completions", data=data,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as r:
                resp = json.load(r)
            if not resp.get("choices"):
                raise RuntimeError("empty choices")
            return {"response": resp, "latency_s": time.monotonic() - start, "endpoint": ep,
                    "request_sha256": hashlib.sha256(data).hexdigest()}
        except Exception as exc:  # connection/5xx: wait and retry on next endpoint
            last = exc
            endpoint = None
            time.sleep(min(60, 5 * 2 ** attempt))
    raise RuntimeError(f"LLM call failed after {retries} attempts: {last!r}")


def sampling_record():
    return {"model": MODEL, "endpoints": ENDPOINTS, **SAMPLING}
