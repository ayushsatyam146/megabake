"""megabake.platform
=================
Optional-backend helpers shared by every target. A backend's own driver and
compiler modules are imported by its body package (``bodies/cuda/platform.py``
for CUDA and CUTLASS), which falls back to ``_UnavailableBackendProxy`` when
they are not installed. Follows PyTorch Inductor and vLLM conventions for
optional backend handling.
"""

from __future__ import annotations

from typing import Any


class _UnavailableBackend(type):
    """Metaclass that allows safe class definitions and type annotations."""

    def __getattr__(cls, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _UnavailableBackendProxy(f"{cls.__name__}.{name}")


class _UnavailableBackendProxy(metaclass=_UnavailableBackend):
    """Proxy object that safely ignores decorators and type lookups on CPU."""

    def __init__(self, name: str = "backend", *args: Any, **kwargs: Any) -> None:
        self._name = name

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _UnavailableBackendProxy(f"{self._name}.{name}")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        # If used as a decorator (e.g. @cute.jit), return the original function unchanged
        if args and callable(args[0]):
            return args[0]
        return _UnavailableBackendProxy(f"{self._name}()")


__all__ = ["_UnavailableBackendProxy"]
