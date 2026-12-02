# Derived from SpatialClaw. Copyright (c) 2026-Present, NVIDIA Corporation & affiliates.
# Modifications Copyright (c) 2026, the SpatialPaw authors.
# For non-commercial scientific research use only; license terms in core/LICENSE.
"""Benchmark factory and registry."""

import os
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any, Dict, List, Optional

from spatial_agent.evals.base import BaseBenchmark


@dataclass(frozen=True)
class BenchmarkSpec:
    """Single source of truth for a benchmark registry entry."""

    module_path: Optional[str]
    class_name: Optional[str]
    data_dir: Optional[str] = None
    init_kwargs: Dict[str, Any] = field(default_factory=dict)

    def load_class(self):
        if not self.module_path or not self.class_name:
            return None
        module = import_module(self.module_path)
        return getattr(module, self.class_name)


BENCHMARK_REGISTRY: Dict[str, BenchmarkSpec] = {
    "omnispatial": BenchmarkSpec("spatial_agent.evals.omnispatial", "OmniSpatialBench", "OmniSpatial"),
    "mindcube": BenchmarkSpec("spatial_agent.evals.mindcube", "MindCubeBench", "MindCube"),
    "viewspatial": BenchmarkSpec("spatial_agent.evals.viewspatial", "ViewSpatialBench", "ViewSpatial-Bench"),
    "vlm4d": BenchmarkSpec("spatial_agent.evals.vlm4d", "VLM4DBench", "VLM4D"),
    "mmsivideo": BenchmarkSpec("spatial_agent.evals.mmsivideo", "MMSIVideoBench", "MMSI-Video-Bench"),
    "osibench": BenchmarkSpec("spatial_agent.evals.osibench", "OSIBench", "OSI-Bench"),
    "dsibench": BenchmarkSpec("spatial_agent.evals.dsibench", "DSIBench", "DSI-Bench"),
}


class BenchmarkFactory:
    """Create benchmark instances by name."""

    @staticmethod
    def create_benchmark(
        benchmark_name: str,
        data_root: str = "data",
        question_type: Optional[List[str]] = None,
        **kwargs,
    ) -> Optional[BaseBenchmark]:
        if benchmark_name not in BENCHMARK_REGISTRY:
            raise ValueError(
                f"Unknown benchmark '{benchmark_name}'. "
                f"Available: {list(BENCHMARK_REGISTRY.keys())}"
            )

        spec = BENCHMARK_REGISTRY[benchmark_name]
        bench_class = spec.load_class()
        if bench_class is None:
            return None

        data_dir = spec.data_dir or benchmark_name
        data_path = os.path.join(data_root, data_dir)
        init_kwargs = {**spec.init_kwargs, **kwargs}
        return bench_class(
            data_path=data_path,
            question_type=question_type,
            **init_kwargs,
        )
