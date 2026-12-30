"""MegaBake clean-room target-agnostic megakernel compiler."""

from .backends import BodyConfig, SelectionPolicy, TargetDescriptor, get_candidates
from .cache import PlanCache, PlanCacheEntry, PlanCacheResult, make_plan_key
from .canonicalize import canonicalize_graph
from .codegen import GeneratedKernelModule, emit_kernel
from .compiler import (
    CallableTrace,
    CompiledKernel,
    CompiledResources,
    bind_callable,
    compile_plan,
    compile_post_grad,
)
from .diagnostics import CompilerDiagnostic, CompilerError
from .frontend import (
    CaptureCache,
    CaptureContext,
    PreparedFX,
    default_backend,
    make_backend,
    prepare_fx_graph,
    register_dynamo_backend,
)
from .graph import ComputeGraph, import_fx
from .lowering import dump_lowering_graph, lower_semantics
from .memory import assign_storage, verify_plan
from .plan import (
    BodySelectionPlan,
    KernelPlan,
    PlanCandidate,
    PlanMeasurement,
    PlanSearchResult,
    SearchBudget,
    search_plans,
)
from .planner import select_bodies
from .regions import dump_region_graph, form_regions
from .runtime import admit_runtime, execute_phase_plan
from .safety import BarrierElisionSpec, verify_barrier_elisions
from .schedule import DependencyPlan, derive_dependencies, make_phase_schedule

__all__ = [
    "BarrierElisionSpec",
    "BodyConfig",
    "BodySelectionPlan",
    "CallableTrace",
    "CaptureCache",
    "CaptureContext",
    "CompiledKernel",
    "CompiledResources",
    "CompilerDiagnostic",
    "CompilerError",
    "ComputeGraph",
    "DependencyPlan",
    "GeneratedKernelModule",
    "KernelPlan",
    "PlanCache",
    "PlanCacheEntry",
    "PlanCacheResult",
    "PlanCandidate",
    "PlanMeasurement",
    "PlanSearchResult",
    "PreparedFX",
    "SearchBudget",
    "SelectionPolicy",
    "TargetDescriptor",
    "admit_runtime",
    "assign_storage",
    "bind_callable",
    "canonicalize_graph",
    "compile_plan",
    "compile_post_grad",
    "default_backend",
    "derive_dependencies",
    "dump_lowering_graph",
    "dump_region_graph",
    "emit_kernel",
    "execute_phase_plan",
    "form_regions",
    "get_candidates",
    "import_fx",
    "lower_semantics",
    "make_backend",
    "make_phase_schedule",
    "make_plan_key",
    "prepare_fx_graph",
    "register_dynamo_backend",
    "search_plans",
    "select_bodies",
    "verify_barrier_elisions",
    "verify_plan",
]

register_dynamo_backend("megabake")
