# Running

Start the tool server (one GPU; DA3, SAM 3.1 and Orient Anything are loaded into it). It writes its address and
access token into the registry file, and removes the entry when it is stopped:

```bash
export SPATIALPAW_TOOL_REGISTRY=$PWD/tool_registry.json
CUDA_VISIBLE_DEVICES=0 python tool_server.py --registry $SPATIALPAW_TOOL_REGISTRY --http_port 18500
# ready when it prints "[GPU Server] READY http://127.0.0.1:18500"
```

Start the LLM endpoint with any OpenAI-compatible server, for example with vLLM:

```bash
python -m vllm.entrypoints.openai.api_server --model <model directory> --served-model-name qwen35-4b-fp8 \
    --port 8000 --enable-prefix-caching
```

Run the pipeline (same `SPATIALPAW_TOOL_REGISTRY` as the server):

```bash
export SPATIALPAW_ENDPOINTS=http://127.0.0.1:8000/v1     # default; several endpoints: comma separated
export SPATIALPAW_MODEL=qwen35-4b-fp8                    # default; the served model name

python e2e.py --bench dsibench --ids std__row_000354 --out results/run1    # one QA
python e2e.py --bench dsibench --limit 10 --out results/run1               # first 10 QAs
python e2e.py --bench dsibench --out results/run1                          # all 400
python score.py results/run1
```

`e2e.py` processes the QAs one at a time on the first tool server of the registry. Running it again skips QAs whose
result file says `complete`, and reuses geometry that is already cached. `--n` sets the number of answer drafts
(default 5); `SPATIALPAW_EARLY_STOP=0` reads all drafts instead of stopping at a majority.

## Setup used in the paper (NVIDIA B200)

The paper's numbers for the Qwen3.5-4B backbone were produced on NVIDIA B200 GPUs (about 180 GB each) with
vLLM 0.32.0, one model for both the planner and the answer.

LLM endpoint: the official `Qwen/Qwen3.5-4B` BF16 weights, quantised to FP8 when loaded, FP8 KV cache, multi-token
prediction with 8 speculative tokens, prefix caching:

```bash
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3.5-4B --served-model-name qwen35-4b-fp8 --host 127.0.0.1 --port 8000 --trust-remote-code \
    --quantization fp8_per_tensor --kv-cache-dtype fp8 \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 8}' \
    --enable-prefix-caching --max-model-len 262144 --max-num-seqs 512 --max-num-batched-tokens 16384 \
    --gpu-memory-utilization 0.22 --kv-cache-memory-bytes 30G
```

Request settings, fixed in `common.SAMPLING` and `e2e.py`: temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5,
max_tokens 32768, thinking off (`chat_template_kwargs: {"enable_thinking": false}`), 5 answer drafts in one request
with seed 1, majority early stop.

Tool server: one process holding Depth Anything 3 (`DA3NESTED-GIANT-LARGE-1.1`), SAM 3.1 (`sam3.1_multiplex.pt`) and
Orient Anything. Inputs: 32 uniformly sampled frames, long edge at most 768 pixels.

## Outputs

- `<out>/<benchmark>_<hash of the sample id>.json`, one per QA: `answer`, `score`, `ground_truth`, the vote and every
  finished draft, the plan(s) with the planner attempts, `tg_text` (the TextGraph in the prompt), `user_text` (the
  whole text part of the answer request), per-stage `timing_s`, or `status: "error"` with the traceback.
- Cache (`cache/` or `SPATIALPAW_CACHE_DIR`), one directory per QA: `media.json` (frames), `plan.json` (plan, planner
  prompt, attempts, sampling), `plan_attempts.json` (failed attempts), `mask_<object>.npz` and
  `mask_<object>_audit.json` (SAM 3.1 masks and how they were obtained), `seq.mp4` (the frame sequence given to
  SAM 3.1 for image inputs), `tg.json` (TextGraph: `text`, `text_full`, `data`, viewpoint used, fallback, timings).
  MMSI-Video keeps these per video in `v1/`, `v2/`, ... . `cache/scenes/<key>/` holds what QAs with the same frames
  share: SAM 3.1 masks and, with `SCENE_DISK=1`, the reconstruction (`recon.npz`, about 250 MB for 32 frames).

## Environment variables

| variable | meaning | default |
|---|---|---|
| `SPATIALPAW_ENDPOINTS` | OpenAI-compatible endpoints, comma separated | `http://127.0.0.1:8000/v1` |
| `SPATIALPAW_MODEL` | served model name (planner and answer) | `qwen35-4b-fp8` |
| `SPATIALPAW_TOOL_REGISTRY` | registry file of the tool server (server and pipeline) | `core/spatial_agent/logs/gpu_server.json` |
| `SPATIALPAW_DATA_ROOT` | benchmark data root | `core/data` |
| `SPATIALPAW_CACHE_DIR` | cache directory | `cache` |
| `SPATIALPAW_SAM_VIDEO_ROOT` | the data root as the tool server sees it (DSI / OSI videos are read by the server from their files) | the data root |
| `SPATIALPAW_VLM4D_ROOT`, `SPATIALPAW_VLM4D_QA_DIR` | VLM4D videos / QA files | `<data root>/VLM4D`, `<data root>/VLM4D/data` |
| `SPATIALPAW_EARLY_STOP` | `0` = read all drafts | `1` |
| `SCENE_DISK` | `1` = keep reconstructions on disk | off |
| `SCENE_STORE_SIZE` | reconstructions kept in memory | `4` |
| `SPATIALPAW_SAM3_DIR`, `SPATIALPAW_SAM3_WEIGHTS`, `SPATIALPAW_DA3_SRC`, `SPATIAL_AGENT_DA3_MODEL_ID`, `SPATIAL_AGENT_DA3_LOCAL_FILES_ONLY`, `SPATIAL_AGENT_OA_CHECKPOINT_DIR` | tool server: code and weights (see Requirements) | |
| `SPATIAL_AGENT_DA3_DEVICE`, `SPATIAL_AGENT_OA_DEVICE` | tool server: devices | `cuda` |
