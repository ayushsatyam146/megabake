"""Target-agnostic body contracts and backend registry exports."""

from .backend import KernelResources, RuntimeSession, TargetBackend, UnsupportedTarget
from .catalog import get_candidates, register_backend, registered_backends, unregister_backend
from .interface import (
    BodyConfig,
    CandidateSet,
    InvalidBodyConfig,
    MemorySpace,
    SelectionPolicy,
    SyncEdge,
    TargetDescriptor,
    TargetFacts,
    TargetSpec,
    validate_body_config,
)

__all__ = [
    "BodyConfig",
    "CandidateSet",
    "InvalidBodyConfig",
    "KernelResources",
    "MemorySpace",
    "RuntimeSession",
    "SelectionPolicy",
    "SyncEdge",
    "TargetBackend",
    "TargetDescriptor",
    "TargetFacts",
    "TargetSpec",
    "UnsupportedTarget",
    "get_candidates",
    "register_backend",
    "registered_backends",
    "unregister_backend",
    "validate_body_config",
]
