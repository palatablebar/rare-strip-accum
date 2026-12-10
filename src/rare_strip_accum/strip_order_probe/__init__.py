"""Five-way numeric parity probe and tracemalloc O(N) benchmark subpackage."""

from .contracts import (
    BenchMetricsReport,
    ParityProbeReport,
    SyntheticCascadeConfig,
)
from .service import StripOrderProbeService

__all__ = [
    "BenchMetricsReport",
    "ParityProbeReport",
    "StripOrderProbeService",
    "SyntheticCascadeConfig",
]
