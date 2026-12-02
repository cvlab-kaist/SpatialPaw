# Derived from SpatialClaw. Copyright (c) 2026-Present, NVIDIA Corporation & affiliates.
# Modifications Copyright (c) 2026, the SpatialPaw authors.
# For non-commercial scientific research use only; license terms in core/LICENSE.
"""ToolsModule: the tool namespace of one QA.

    recon = tools.Reconstruct.reconstruct(InputImages[:32])
    det = tools.SAM3.detect_batch(video, frame_indices, pairs)
    tg = tools.TextGraph.build(recon, objects, ref=("camera", 0))
"""

from spatial_agent.tools.text_graph_tool import TextGraphTool


class ToolsModule:
    """Assembled tool namespace."""

    TOOL_NAMES = ("Reconstruct", "SAM3", "TextGraph")

    def __init__(
        self,
        config,
        metadata,
        input_images=None,
        input_images_list=None,
        video_sources_list=None,
    ):
        from spatial_agent.tools.reconstruct_tool import ReconstructTool
        from spatial_agent.tools.sam3_tool import SAM3Tool

        gpu_retries = getattr(config, "gpu_tool_max_retries", 3)
        # SAM3 must be created before Reconstruct so the instance is available
        self.SAM3 = SAM3Tool(
            video_source=getattr(metadata, "video_source", None),
            input_images=input_images,
            gpu_tool_max_retries=gpu_retries,
            sam3_max_video_frames=getattr(config, "sam3_max_video_frames", 200),
            total_video_frames=metadata.total_frames or 0,
            num_videos=getattr(metadata, "num_videos", 1),
            input_images_list=input_images_list,
            video_sources_list=video_sources_list,
        )
        self.Reconstruct = ReconstructTool(
            self.SAM3, config,
            gpu_tool_max_retries=gpu_retries,
            metadata=metadata,
        )

        self.TextGraph = TextGraphTool(
            metadata=metadata, gpu_tool_max_retries=gpu_retries,
        )

    def __repr__(self) -> str:
        tools = self.TOOL_NAMES
        return f"ToolsModule(available={tools})"
