"""Tool-server pinning."""
import threading


_tl = threading.local()      # _tl.server = registry id of the tool server this thread uses


def pin_registry():
    """Make the tool clients of this process use only the server named in _tl.server of the calling thread (any
    registered server while it names none). Returns the whole registry."""
    import spatial_agent.tools.base as tb
    original = tb._read_registry

    def pinned():
        reg = original()
        server = getattr(_tl, "server", None)
        return {server: reg[server]} if server in reg else reg
    tb._read_registry = pinned
    return original()
