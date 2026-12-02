# Installation

- Python 3.12 and `ffmpeg` on the `PATH` (frames of the video benchmarks are extracted with it).
- Python packages: `pip install -r requirements.txt`. The pipeline process needs only the first block of that
  file; the tool server also needs PyTorch and the packages of SAM 3 and Depth Anything 3.
- Third-party code and weights for the tool server (not included):

  | what | where it is expected | variable to point elsewhere |
  |---|---|---|
  | SAM 3 code, `facebookresearch/sam3` (used at commit `44ef224`) | `core/tools/third_party/sam3` | `SPATIALPAW_SAM3_DIR` |
  | SAM 3.1 checkpoint `sam3.1_multiplex.pt` | `<SAM 3 code>/weights/` | `SPATIALPAW_SAM3_WEIGHTS` (directory) |
  | Depth Anything 3 code, `ByteDance-Seed/depth-anything-3` (used at commit `4173623`) | `core/tools/third_party/Depth-Anything-3/src` | `SPATIALPAW_DA3_SRC` |
  | DA3 model `depth-anything/DA3NESTED-GIANT-LARGE-1.1` | Hugging Face cache (loaded offline) | `SPATIAL_AGENT_DA3_MODEL_ID` (model id or local directory), `SPATIAL_AGENT_DA3_LOCAL_FILES_ONLY=0` to allow a download |
  | Orient Anything `Viglong/Orient-Anything` (`croplargeEX2/dino_weight.pt`) and `facebook/dinov2-large` | Hugging Face cache (loaded offline) | `SPATIAL_AGENT_OA_CHECKPOINT_DIR` (cache directory) |

- An OpenAI-compatible chat endpoint for a vision-language model that accepts up to 32 images per request, the
  `n` and `stream` parameters, and the sampling fields in `common.SAMPLING` (`top_k`, `chat_template_kwargs`).
- Benchmark data under one data root (`core/data` or `SPATIALPAW_DATA_ROOT`), in the layout of the loaders in
  `core/spatial_agent/evals/` (each loader's docstring shows it):
  `DSI-Bench/`, `OSI-Bench/`, `MMSI-Video-Bench/`, `MindCube/`, `OmniSpatial/`, `ViewSpatial-Bench/`, `VLM4D/`
  (`VLM4D/data/{real_mc,synthetic_mc}.json`, `VLM4D/videos_real/`, `VLM4D/videos_synthetic/`; see
  `SPATIALPAW_VLM4D_QA_DIR`, `SPATIALPAW_VLM4D_ROOT`). Extracted frames are cached next to each video in
  `.frame_cache/`.
