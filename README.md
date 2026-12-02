<div align="center">

# SpatialPaw

### Delegating Spatial Reasoning for Fast, Lightweight Training-Free Agents

<a href="https://sites.google.com/view/minjeon/home">Minkyeong Jeon</a><sup>1</sup> &nbsp;·&nbsp;
<a href="https://seokju-cho.github.io/">Seokju Cho</a><sup>1</sup> &nbsp;·&nbsp;
Eunju Yang<sup>1</sup> &nbsp;·&nbsp;
Donghwan Shin<sup>1</sup> &nbsp;·&nbsp;
<a href="https://hg010303.github.io/">Honggyu An</a><sup>1</sup> &nbsp;·&nbsp;
<a href="https://sjpark5800.github.io/">Seojeong Park</a><sup>1</sup><br>
<a href="https://woo1726.github.io/">Wooseok Jang</a><sup>1</sup> &nbsp;·&nbsp;
<a href="https://crepejung00.github.io/">Jaewoo Jung</a><sup>1</sup> &nbsp;·&nbsp;
Mungyeom Kim<sup>1</sup> &nbsp;·&nbsp;
<a href="https://minhungchen.netlify.app/">Min-Hung Chen</a><sup>2</sup> &nbsp;·&nbsp;
<a href="https://scholar.google.com/citations?user=KB5XZGIAAAAJ&hl=en">Hyunjung Shim</a><sup>1,&dagger;</sup> &nbsp;·&nbsp;
<a href="https://cvlab.kaist.ac.kr/members/faculty">Seungryong Kim</a><sup>1,&dagger;</sup>

<sup>1</sup>KAIST &nbsp;&nbsp; <sup>2</sup>NVIDIA &nbsp;&nbsp; <sup>&dagger;</sup>Co-corresponding author

<a href="https://cvlab-kaist.github.io/SpatialPaw/"><img src="https://img.shields.io/badge/Project_Page-SpatialPaw-3F6FA6?style=for-the-badge" alt="Project page"></a>
<a href="https://arxiv.org/abs/2612.02447"><img src="https://img.shields.io/badge/Paper-arXiv-3F6FA6?style=for-the-badge&logo=arxiv&logoColor=white" alt="Paper on arXiv"></a>
<a href="https://huggingface.co/datasets/minkyeongjeon/SpatialPaw-PawPrints"><img src="https://img.shields.io/badge/Benchmark-PawPrints-3F6FA6?style=for-the-badge&logo=huggingface&logoColor=white" alt="PawPrints benchmark on Hugging Face"></a>

</div>

---

> **TL;DR.** SpatialPaw is a **training-free** framework for 3D/4D spatial reasoning. Existing multi-step spatial
> agents repeatedly decode tool-calling code and revise it from execution feedback across turns. SpatialPaw restricts
> the VLM to **a short selection**, while external modules build a compact **text graph** in one pass, which the VLM
> reads in a **shared prefill** to answer by parallel majority voting.

<p align="center">
  <img src="assets/comparison.png" width="92%" alt="Left: a multi-step agent, where the VLM repeatedly decodes tool-calling code, runs tools, and reads errors and logs across many turns. Right: SpatialPaw, where the VLM decodes a short selection, modules build a text graph that is read only in the prefill, and the VLM decodes a short answer.">
</p>

<p align="center">
  <img src="assets/trace_comparison_hd.gif" width="100%" alt="Replay of the traces of SpatialClaw and SpatialPaw on the same question about which direction an ambulance is moving. SpatialClaw takes 17 VLM turns, 20 tool calls and 53.1 seconds and answers wrong. SpatialPaw takes 2 VLM calls, 4 tool calls and 19.2 seconds and answers correctly.">
</p>

<p align="center"><b>A Multi-Step Agent vs. SpatialPaw.</b> Both run on the same question with Qwen3.5-4B as the backbone.</p>

---

## Method

<p align="center">
  <img src="assets/method.png" width="92%" alt="SpatialPaw overview. The VLM selects objects, keyframes and view. SAM 3 and Depth Anything 3 build a text graph. The answering VLM prefills it once into the KV cache and decodes five answers in parallel for a majority vote.">
</p>

Given a video (or an image set) and a question, SpatialPaw samples 32 frames uniformly and proceeds in three stages.
The VLM is called only twice, once for the selection and once for the answer.

1. **Question-conditioned selection.** Given the frames and the question, the VLM selects the objects, keyframes and
   view needed to answer it.
   - `objects`: the objects the question asks about (up to four).
   - `keyframes`: the keyframes in which each object is clearly visible.
   - `view`: the reference viewpoint in 3D space, either the camera or one of the objects.
2. **Text graph construction.** Given the frames and the selection, a deterministic perception pipeline synthesizes
   the text graph. No code is generated, so there are no code-execution errors.
   - *Depth Anything 3* estimates metric depth and camera parameters.
   - *SAM 3.1* detects the queried objects in their keyframes and tracks them across the frames.
   - *Text graph*: the masks are lifted into 3D with the reconstruction, and the position, distance, bearing and
     velocity of each object are computed relative to the selected `view` and written frame by frame as compact text.
3. **Parallel answering with majority vote.** The same VLM answers directly from the frames, the question and the
   text graph. The context is prefilled only once and the resulting KV cache is reused, so `n` short answers (5 by
   default) are decoded in parallel in one request. They are aggregated by majority voting for multiple-choice
   questions and by the median for numerical questions.

In this implementation the selection and the reconstruction run in parallel, since Depth Anything 3 does not depend
on the selection.

Two services run next to the pipeline: an OpenAI-compatible **LLM endpoint** (selection and answering) and a **GPU
tool server** (SAM 3.1, Depth Anything 3, Orient Anything).

---

## Quickstart

```bash
git clone https://github.com/cvlab-kaist/SpatialPaw.git && cd SpatialPaw
pip install -r requirements.txt            # then add SAM 3, Depth Anything 3 and the weights: docs/installation.md

# 1. GPU tool server
export SPATIALPAW_TOOL_REGISTRY=$PWD/tool_registry.json
CUDA_VISIBLE_DEVICES=0 python tool_server.py --registry $SPATIALPAW_TOOL_REGISTRY --http_port 18500

# 2. LLM endpoint (any OpenAI-compatible server; the paper's vLLM command is in docs/running.md)
export SPATIALPAW_ENDPOINTS=http://127.0.0.1:8000/v1 SPATIALPAW_MODEL=qwen35-4b-fp8

# 3. Run a benchmark and score it
python e2e.py --bench dsibench --out results/run1
python score.py results/run1
```

---

## Documentation

| Guide | Contents |
|-------|----------|
| [Installation](docs/installation.md) | Python packages, third-party code and weights, benchmark data layout |
| [Running](docs/running.md) | Tool server, LLM endpoint, the setup used in the paper, outputs, environment variables |

---

## Repository Layout

| Path | Contents |
|------|----------|
| `e2e.py` | Entry point: one benchmark from the question to the majority-voted answer |
| `planner.py` | Selection call: prompt, parsing, validation, feedback |
| `segment.py` | SAM 3.1 detection and tracking of the selected objects |
| `reconstruct.py` | Depth Anything 3 reconstruction with a per-scene cache |
| `textgraph.py` | Text graph construction and its compact text form |
| `answer.py` | Answer prompt, parallel answers and majority vote |
| `planning.py` | Runs selection and reconstruction in parallel for one question |
| `media.py`, `cache.py`, `servers.py`, `common.py` | Frame sampling, cache layout, tool-server selection, settings |
| `score.py` | Mean score per benchmark |
| `tool_server.py` | Starts the GPU tool server |
| `core/spatial_agent/` | Benchmark loaders and scorers, tool clients, the TextGraph tool, reconstruction types and the GPU tool server (adapted from SpatialClaw) |

---

## Benchmarks

| Category | Benchmarks |
|----------|------------|
| Spatio-temporal reasoning (video) | DSI-Bench, OSI-Bench, MMSI-Video-Bench, VLM4D |
| Spatial reasoning (image) | MindCube, OmniSpatial, ViewSpatial-Bench |

---

## Citation

```bibtex
@misc{jeon2026spatialpawdelegatingspatialreasoning,
      title={SpatialPaw: Delegating Spatial Reasoning for Fast, Lightweight Training-Free Agents}, 
      author={Minkyeong Jeon and Seokju Cho and Eunju Yang and Donghwan Shin and Honggyu An and Seojeong Park and Wooseok Jang and Jaewoo Jung and Mungyeom Kim and Min-Hung Chen and Hyunjung Shim and Seungryong Kim},
      year={2026},
      eprint={2612.02447},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.02447}, 
}
```

## License

Released for **non-commercial scientific research** under the terms in [LICENSE](LICENSE). The files under
`core/spatial_agent/` derived from [SpatialClaw](https://github.com/NVlabs/SpatialClaw) are Copyright © NVIDIA
Corporation and covered by [core/LICENSE](core/LICENSE).
