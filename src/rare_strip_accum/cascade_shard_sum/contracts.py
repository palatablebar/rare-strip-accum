"""Public contracts for exact scaled-integer (10**9) stage shard reduction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Any

FIXED_SCALE: int = 10**9
_DECIMAL_SCALE = Decimal(FIXED_SCALE)
_FP_FIELDS = (
    "active_count", "acidity_centered_fp", "acidity_sq_fp", "strip_residual_fp",
    "partition_centered_fp", "gradient_sum_fp", "oa_ratio_sum_fp",
    "phase_sep_sum_fp", "turbidity_sum_fp",
)


def to_fixed_point(value: float) -> int:
    """Convert a finite float into a deterministic 10**9 scaled integer."""
    return int((Decimal(repr(float(value))) * _DECIMAL_SCALE).to_integral_value(rounding=ROUND_HALF_EVEN))


def from_fixed_point(value_fp: int) -> float:
    """Project a 10**9 scaled integer back into standard IEEE-754 float."""
    return float(Decimal(value_fp) / _DECIMAL_SCALE)


@dataclass(frozen=True)
class StageFixedAccumulator:
    """Exact commutative & associative 10**9 fixed-point stage accumulator."""

    stage_id: int
    active_count: int = 0
    acidity_centered_fp: int = 0
    acidity_sq_fp: int = 0
    strip_residual_fp: int = 0
    partition_centered_fp: int = 0
    gradient_sum_fp: int = 0
    oa_ratio_sum_fp: int = 0
    phase_sep_sum_fp: int = 0
    turbidity_sum_fp: int = 0

    def _combine(self, other: "StageFixedAccumulator", sign: int) -> "StageFixedAccumulator":
        if self.stage_id != other.stage_id:
            raise ValueError(f"Stage mismatch: {self.stage_id} != {other.stage_id}")
        vals = {f: getattr(self, f) + sign * getattr(other, f) for f in _FP_FIELDS}
        return StageFixedAccumulator(stage_id=self.stage_id, **vals)

    def add(self, other: "StageFixedAccumulator") -> "StageFixedAccumulator":
        return self._combine(other, 1)

    def subtract(self, other: "StageFixedAccumulator") -> "StageFixedAccumulator":
        return self._combine(other, -1)

    def _mean(self, field_fp: int) -> float:
        return 0.0 if self.active_count <= 0 else from_fixed_point(field_fp) / self.active_count

    def mean_gradient(self) -> float:
        return self._mean(self.gradient_sum_fp)

    def mean_acidity_centered(self) -> float:
        return self._mean(self.acidity_centered_fp)

    def mean_strip_residual(self) -> float:
        return self._mean(self.strip_residual_fp)

    def mean_oa_ratio(self) -> float:
        return self._mean(self.oa_ratio_sum_fp)

    def mean_phase_sep_sec(self) -> float:
        return self._mean(self.phase_sep_sum_fp)

    def mean_turbidity_ntu(self) -> float:
        return self._mean(self.turbidity_sum_fp)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "StageFixedAccumulator":
        return cls(stage_id=int(raw["stage_id"]), **{f: int(raw[f]) for f in _FP_FIELDS})


@dataclass(frozen=True)
class BatchFixedDelta:
    """Compact per-batch fixed-point delta used for exact late-shard retraction."""

    batch_id: str
    rule_version: str
    stage_deltas: dict[int, StageFixedAccumulator]
    active_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "rule_version": self.rule_version,
            "active_count": self.active_count,
            "stage_deltas": {str(sid): acc.to_dict() for sid, acc in sorted(self.stage_deltas.items())},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BatchFixedDelta":
        deltas = {int(sid): StageFixedAccumulator.from_dict(d) for sid, d in raw.get("stage_deltas", {}).items()}
        return cls(str(raw["batch_id"]), str(raw["rule_version"]), deltas, int(raw["active_count"]))


@dataclass(frozen=True)
class CascadeReduceSnapshot:
    """Immutable snapshot of fixed-point reduced accumulators across all stages."""

    rule_version: str
    total_active_count: int
    stage_accumulators: dict[int, StageFixedAccumulator]
    state_digest: str
    retained_delta_count: int

    def summary(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "total_active_count": self.total_active_count,
            "stage_count": len(self.stage_accumulators),
            "state_digest": self.state_digest,
            "retained_delta_count": self.retained_delta_count,
        }


@dataclass(frozen=True)
class RetractionOutcome:
    """Result returned when a previously applied late shard batch is retracted."""

    batch_id: str
    retracted: bool
    reason: str
    affected_stages: tuple[int, ...]
    snapshot: CascadeReduceSnapshot
