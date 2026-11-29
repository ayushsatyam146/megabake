from .utils import dump_graph

__all__ = [
    "ExportedCapture",
    "capture_exported_program",
    "dump_graph",
]


def __getattr__(name: str):
    if name in {"ExportedCapture", "capture_exported_program"}:
        from . import export

        return getattr(export, name)
    raise AttributeError(name)
