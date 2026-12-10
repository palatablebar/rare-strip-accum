"""Public contracts for five-way parity verification and streaming benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SyntheticCascadeConfig:
    """Parameters controlling synthetic rare-earth mixer-settler cascade datasets."""

    stage_count: int = 8
    samples_per_stage: int = 12
    seed: int = 9916
    base_ts_ms: int = 1_730_000_000_000
    acidity_offset: float = 2.5
    include_masked_slots: bool = True
    emulsion_spike_stage: int | None = None
    include_future_outliers: bool = False


@dataclass(frozen=True)
class ParityProbeReport:
    """Diagnostic summary proving single/micro/full/shuffled/sharded/padded parity."""

    rule_version: str
    total_input_samples: int
    active_samples: int
    max_fixed_point_delta: int
    max_float_param_delta: float
    digests_by_mode: dict[str, str]
    padding_invariant: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "total_input_samples": self.total_input_samples,
            "active_samples": self.active_samples,
            "max_fixed_point_delta": self.max_fixed_point_delta,
            "max_float_param_delta": self.max_float_param_delta,
            "digests_by_mode": dict(self.digests_by_mode),
            "padding_invariant": self.padding_invariant,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class BenchMetricsReport:
    """Throughput, P95 latency, and tracemalloc peak memory metrics for streaming batches."""

    total_items: int
    batch_count: int
    batch_size: int
    elapsed_sec: float
    throughput_items_per_sec: float
    p95_batch_latency_ms: float
    peak_memory_kb: float
    retained_delta_count: int
    memory_bounded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_items": self.total_items,
            "batch_count": self.batch_count,
            "batch_size": self.batch_size,
            "elapsed_sec": round(self.elapsed_sec, 6),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_latency_ms": round(self.p95_batch_latency_ms, 4),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "retained_delta_count": self.retained_delta_count,
            "memory_bounded": self.memory_bounded,
        }
