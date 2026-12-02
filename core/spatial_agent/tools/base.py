# Derived from SpatialClaw. Copyright (c) 2026-Present, NVIDIA Corporation & affiliates.
# Modifications Copyright (c) 2026, the SpatialPaw authors.
# For non-commercial scientific research use only; license terms in core/LICENSE.
"""Base classes for GPU and CPU tools."""

import json
import logging
import os
import random
import socket
import time
from pathlib import Path
from typing import Any, Optional

import requests

from spatial_agent.gpu_rpc import (
    PROTOCOL_VERSION,
    RPCProtocolError,
    decode_response,
    encode_request,
)

logger = logging.getLogger(__name__)


def ensure_image_list(images) -> list:
    """Accept a single image or a list of images, always return a list."""
    if isinstance(images, (list, tuple)):
        return images
    from PIL import Image
    from spatial_agent.kernel_types.frame_image import FrameImage
    if isinstance(images, (Image.Image, FrameImage)):
        return [images]
    raise TypeError(
        f"Expected an image or list of images, got {type(images).__name__}."
    )


def uniform_subsample(items: list, max_n: int) -> list:
    """Return at most ``max_n`` items, evenly spaced and including the first
    and last item; unchanged when ``len(items) <= max_n``. Deterministic, so
    the same input always yields the same selection (SAM3 and Reconstruct use
    this with the same limit, so the same ``frames`` give the same frames)."""
    items = list(items)
    if max_n <= 0 or len(items) <= max_n:
        return items
    import numpy as np
    idx = np.unique(np.linspace(0, len(items) - 1, max_n).round().astype(int))
    return [items[i] for i in idx]


# ---------------------------------------------------------------------------
# GPU server registry (gpu_server.json)
# ---------------------------------------------------------------------------

_REGISTRY_PATH = Path(os.environ.get("SPATIALPAW_TOOL_REGISTRY")
                      or Path(__file__).parent.parent / "logs" / "gpu_server.json")


def _read_registry() -> dict:
    """Read gpu_server.json and return the full dict."""
    if not _REGISTRY_PATH.exists():
        return {}
    try:
        with open(_REGISTRY_PATH, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _is_port_open(host: str, port: int, timeout: float = 5.0) -> bool:
    """Check if a TCP port is accepting connections."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except (OSError, socket.timeout):
        return False


def _deployment_to_tool(deployment_name: str) -> Optional[str]:
    """Map a client deployment name (e.g. ``spatial_Reconstruct``) to the short
    tool name stored in the registry (``Reconstruct``). Returns None if the
    deployment name is empty or does not follow the ``spatial_*`` convention."""
    if not deployment_name:
        return None
    prefix = "spatial_"
    return deployment_name[len(prefix):] if deployment_name.startswith(prefix) else deployment_name


def _find_alive_server_connection(
    registry: dict, tool_name: Optional[str] = None,
) -> Optional[tuple[str, str]]:
    """Pick an authenticated server URL/token pair hosting ``tool_name``.

    ``tool_name`` is the short name stored in each registry entry's ``tools``
    list (e.g. ``"Reconstruct"`` or ``"SAM3"``). When None, any alive server
    is acceptable.
    """
    entries = list(registry.values())
    random.shuffle(entries)
    for info in entries:
        if tool_name is not None and tool_name not in info.get("tools", []):
            continue
        ip = info.get("ip")
        port = info.get("http_port")
        auth_token = info.get("auth_token")
        if (
            not ip
            or not port
            or info.get("protocol_version") != PROTOCOL_VERSION
            or not isinstance(auth_token, str)
            or not auth_token
        ):
            continue
        if _is_port_open(ip, port):
            url_host = f"[{ip}]" if ":" in ip and not ip.startswith("[") else ip
            return f"http://{url_host}:{port}", auth_token
        else:
            logger.debug("[GPUTool] Server %s:%s unreachable, skipping.", ip, port)
    return None


def _get_server_connection(tool_name: Optional[str] = None) -> tuple[str, str]:
    """Get an alive authenticated GPU server connection for ``tool_name``.

    Non-sticky: selection runs per call so load spreads across all eligible
    servers. Waits up to 4 hours if none are available, polling every 10s.
    """
    registry = _read_registry()
    connection = _find_alive_server_connection(registry, tool_name)

    if connection is None:
        logger.debug("[GPUTool] No alive GPU server found for tool=%s. Waiting...", tool_name)
        for attempt in range(1440):  # 1440 x 10s = 4 hours
            time.sleep(10)
            registry = _read_registry()
            connection = _find_alive_server_connection(registry, tool_name)
            if connection is not None:
                break
            if (attempt + 1) % 6 == 0:
                elapsed_min = (attempt + 1) * 10 // 60
                logger.debug("[GPUTool] Still waiting for GPU server... (%dm)", elapsed_min)
        else:
            raise RuntimeError(
                "No alive GPU server found in gpu_server.json after 4 hours. "
                "Start a GPU server via the agent manager."
            )

    url, auth_token = connection
    logger.debug("[GPUTool] Using GPU server at %s (tool=%s)", url, tool_name)
    return url, auth_token


# ---------------------------------------------------------------------------
# HTTP request timeout (per-request, not connection). A stalled GPU request
# fails with an HTTP timeout and ``_call_remote`` retries.
# ---------------------------------------------------------------------------

_HTTP_TIMEOUT = 450  # seconds


class GPUTool:
    """Base class for tools that communicate with the GPU server over HTTP.

    Subclasses provide synchronous methods.
    Each remote call is an authenticated HTTP POST with safely encoded JSON data.
    """

    def __init__(self, deployment_name: str = "", gpu_tool_max_retries: int = 3):
        self._deployment_name = deployment_name
        self._max_retries = max(gpu_tool_max_retries, 1)

    def _call_remote(self, method_name: str, **kwargs) -> Any:
        """Call a remote method on the GPU server via HTTP POST.

        The request body is JSON: {version, deployment, method, kwargs}.
        Images, arrays, and known result dataclasses use explicit tagged values.

        Retries up to ``self._max_retries`` times with exponential backoff.
        Each attempt re-runs server selection, so a retry naturally lands on
        a different server when multiple are alive.
        """
        payload = encode_request(self._deployment_name, method_name, kwargs)
        tool_name = _deployment_to_tool(self._deployment_name)

        for attempt in range(self._max_retries):
            try:
                url, auth_token = _get_server_connection(tool_name)
                resp = requests.post(
                    f"{url}/call",
                    data=payload,
                    headers={
                        "Authorization": f"Bearer {auth_token}",
                        "Content-Type": "application/json",
                    },
                    timeout=_HTTP_TIMEOUT,
                )

                result = decode_response(resp.content)
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"GPU server returned HTTP {resp.status_code} without an error"
                    )
                return result

            except Exception as exc:
                if _is_application_error(exc):
                    raise

                if attempt < self._max_retries - 1:
                    backoff = 5 * (2 ** attempt)
                    logger.warning(
                        "[GPUTool] %s.%s attempt %d/%d failed: %s. "
                        "Retrying in %ds...",
                        self.__class__.__name__, method_name,
                        attempt + 1, self._max_retries, exc, backoff,
                    )
                    time.sleep(backoff)

        raise RuntimeError(
            f"{self.__class__.__name__}.{method_name} is temporarily unavailable. "
            f"The GPU server may be restarting. Please try again."
        )


def _is_application_error(exc: Exception) -> bool:
    """True if the exception is an application-level error (not infra).

    Application errors (bad inputs, assertion failures) should not be retried.
    """
    if isinstance(exc, RPCProtocolError):
        return False
    if isinstance(exc, (AssertionError, ValueError, TypeError)):
        return True
    return False


class CPUTool:
    """Base class for CPU-only tools that run directly in-process."""
