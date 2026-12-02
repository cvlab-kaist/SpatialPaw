"""Start the GPU tool server (DA3 + SAM 3.1 + Orient Anything) from this tree's spatial_agent code.

  CUDA_VISIBLE_DEVICES=0 python tool_server.py --registry <file.json> --http_port <port>

The server registers itself (address, port, auth token) in the registry file; the pipeline reads the same file
(--registry here, SPATIALPAW_TOOL_REGISTRY for the pipeline; default core/spatial_agent/logs/gpu_server.json).
Other arguments are passed to spatial_agent.entrypoints.launch_gpu_server (--http_port, --host).
Model locations: SPATIALPAW_SAM3_DIR, SPATIALPAW_SAM3_WEIGHTS, SPATIALPAW_DA3_SRC, SPATIAL_AGENT_DA3_MODEL_ID,
SPATIAL_AGENT_OA_CHECKPOINT_DIR (docs/installation.md)."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "core"))
os.environ.setdefault("OMP_NUM_THREADS", "8")

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--registry", help="registry file this server registers in")
a, rest = p.parse_known_args()
if a.registry:
    os.environ["SPATIALPAW_TOOL_REGISTRY"] = a.registry      # read when the launcher is imported
sys.argv = [sys.argv[0], "--num_gpus", "1", "--reconstruct_backend", "da3", "--host", "127.0.0.1", *rest]

# Imported before the launcher on purpose: it puts the SAM 3 checkout on sys.path before the launcher's model
# loading adds the DA3 one, which fixes the import order between the two third-party trees.
import spatial_agent.gpu_models.sam3_model  # noqa: E402,F401
import spatial_agent.entrypoints.launch_gpu_server as launcher  # noqa: E402

launcher.main()
