"""CUDA exploratory interval shape-class autotuner (cache, micro-probes, runner)."""

from .cache import (
    AUTOTUNE_CACHE_SCHEMA,
    cache_path,
    implementation_digest,
    load_cache,
    save_cache,
)
from .probes import (
    PROBE_BUILDERS,
    IntervalClassSpec,
    ProbeSpec,
    build_probe,
    measure_probe,
    probe_matches_choice,
)
from .runner import (
    MEASURED_MARGIN,
    SOL_GAP_EXPAND,
    SOL_HIGH_STOP,
    autotune_hopper_options,
    extract_interval_classes,
)

__all__ = [
    "AUTOTUNE_CACHE_SCHEMA",
    "MEASURED_MARGIN",
    "PROBE_BUILDERS",
    "SOL_GAP_EXPAND",
    "SOL_HIGH_STOP",
    "IntervalClassSpec",
    "ProbeSpec",
    "autotune_hopper_options",
    "build_probe",
    "cache_path",
    "extract_interval_classes",
    "implementation_digest",
    "load_cache",
    "measure_probe",
    "probe_matches_choice",
    "save_cache",
]
